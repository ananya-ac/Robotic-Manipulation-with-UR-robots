"""EEExecutor: absolute end-effector targets -> arm + gripper commands.

The ONE path by which both the scripted oracle and the learned policy move the robot, so the
logged action space is exactly what gets executed at eval time. Mirrors the Diffusion Policy
paper's UR5 station (App. D.0.1): desired EE poses at 10 Hz, linearly interpolated by the
low-level controller, with a speed cap.

Arm: IK (EAIK, seeded along the plan from the previous commanded configuration so the branch
stays continuous) -> JointTrajectory on scaled_joint_trajectory_controller's topic interface.
Each tick sends this tick's target plus a lookahead of future targets (the oracle's remaining
segment, or the policy's predicted action chunk) with joint velocities, so JTC tracks one smooth
spline; see send_plan.

Gripper: desired width -> knuckle target on gripper_controller's GripperCommand action,
force-limited (max_effort) so "closed" (width 0) stalls on the object with a real squeeze.
"""

import numpy as np
from builtin_interfaces.msg import Duration
from control_msgs.action import GripperCommand
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from stack_bc.gripper import width_to_knuckle
from stack_bc.kinematics import ARM_JOINTS

TRAJ_TOPIC = "/scaled_joint_trajectory_controller/joint_trajectory"
GRIPPER_ACTION = "/gripper_controller/gripper_cmd"

MAX_JOINT_STEP = 0.35         # rad per 0.1 s tick (~200 deg/s) - larger means an IK branch flip
LOOKAHEAD = 10                # plan points sent per tick (1 s at 10 Hz)
MAX_EE_SPEED = 0.43           # m/s, as the paper's UR5 interpolation controller (App. D.0.1)
GRIPPER_MAX_EFFORT = 50.0
GRIPPER_RESEND_TOL = 0.002    # m; only send a new gripper goal when the target moves this much


class IKFailure(RuntimeError):
    pass


def _duration(t):
    return Duration(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


class EEExecutor:
    def __init__(self, node, kin, dt=0.1):
        self.node = node
        self.kin = kin
        self.dt = dt
        self._traj_pub = node.create_publisher(JointTrajectory, TRAJ_TOPIC, 10)
        self._gripper = ActionClient(node, GripperCommand, GRIPPER_ACTION)
        self.q_cmd = None             # last commanded arm configuration (IK seed)
        self.ee_cmd = None            # last commanded EE pose (4x4 world)
        self.width_cmd = None
        self._sched = None            # last timed chunk: (abs sim times, joint configs, joint velocities
                                      # or None), see send_chunk

    def sync(self, q_arm, ee):
        """Re-seed from the measured state (call after reset or any externally driven motion)."""
        self.q_cmd = np.asarray(q_arm, dtype=float).copy()
        self.ee_cmd = ee.copy()
        self._sched = None

    def commanded_at(self, t):
        """(q, T) the last timed chunk commands at sim time t."""
        q, _ = self._sched_state(t)
        return q, self.kin.fk_world(q)

    def _sched_state(self, t):
        """(q, qd) the last timed chunk commands at sim time t, interpolated as JTC does: linearly in
        joint space between positions-only points, cubic Hermite between points with velocities.
        Before the first point: the chunk's start state; after the last: its end, at rest."""
        times, qs, vs = self._sched
        zero = np.zeros_like(qs[0])
        if t <= times[0]:
            return qs[0], (zero if vs is None else vs[0])
        if t >= times[-1]:
            return qs[-1], zero
        k = int(np.searchsorted(times, t)) - 1
        h = times[k + 1] - times[k]
        s = (t - times[k]) / h
        q0, q1 = qs[k], qs[k + 1]
        if vs is None:
            return (1 - s) * q0 + s * q1, (q1 - q0) / h
        v0, v1 = vs[k] * h, vs[k + 1] * h
        q = ((2 * s**3 - 3 * s**2 + 1) * q0 + (s**3 - 2 * s**2 + s) * v0
             + (-2 * s**3 + 3 * s**2) * q1 + (s**3 - s**2) * v1)
        qd = ((6 * s**2 - 6 * s) * q0 + (3 * s**2 - 4 * s + 1) * v0
              + (-6 * s**2 + 6 * s) * q1 + (3 * s**2 - 2 * s) * v1) / h
        return q, qd

    def solve(self, T_world, seed):
        q = self.kin.ik_world(T_world, seed)
        if q is None:
            raise IKFailure(f"no IK for target at {np.round(T_world[:3, 3], 3)}")
        if np.max(np.abs(q - seed)) > MAX_JOINT_STEP:
            raise IKFailure(f"IK branch jump {np.round(q - seed, 2)} at {np.round(T_world[:3, 3], 3)}")
        return q

    def send_plan(self, targets, width, stops=True, horizon=LOOKAHEAD):
        """Command this tick's target (targets[0], reached dt from now) plus up to horizon-1 future
        targets as lookahead, all dt apart, as ONE trajectory with positions AND joint velocities.

        JTC then follows a continuous spline through the plan instead of easing to a stop at every
        10 Hz point (which is what a positions-only, one-point-per-tick stream does - visibly
        jerky). The plan is re-sent every tick, so only targets[0] is committed (it is this tick's
        logged action); the rest is replaced before it is reached. stops=True means the motion
        genuinely ends at targets[-1] (zero velocity there); False for a truncated/receding plan.
        Returns the (speed-clamped) target actually commanded for this tick."""
        plan = list(targets[:horizon])
        ends_here = stops and len(targets) <= horizon
        Ts, qs = [], [self.q_cmd]
        prev_T = self.ee_cmd
        for T in plan:
            T = self._speed_clamp(T, prev_T)
            qs.append(self.solve(T, qs[-1]))
            Ts.append(T)
            prev_T = T
        points = []
        for k in range(1, len(qs)):
            if k < len(qs) - 1:
                v = (qs[k + 1] - qs[k - 1]) / (2 * self.dt)
            elif ends_here:
                v = np.zeros(len(ARM_JOINTS))
            else:
                v = (qs[k] - qs[k - 1]) / self.dt
            points.append(JointTrajectoryPoint(positions=qs[k].tolist(), velocities=v.tolist(),
                                               time_from_start=_duration(k * self.dt)))
        self._traj_pub.publish(JointTrajectory(joint_names=ARM_JOINTS, points=points))  # zero stamp = now
        self.q_cmd, self.ee_cmd = qs[1], Ts[0]
        self.set_width(width)
        return Ts[0]

    def send(self, T_world, width):
        """Single target that the motion stops at (e.g. holding still)."""
        return self.send_plan([T_world], width, stops=True)

    def send_chunk(self, targets, times=None, now=None, spline=False, commit=None):
        """Execute a policy action chunk: targets[k] (4x4 world EE pose) is reached (k+1)*dt from
        now. Sent as ONE positions-only trajectory, so JTC interpolates linearly between the 10 Hz
        setpoints - the paper's execution scheme (App. D.0.1) - and the whole chunk is committed
        (the next chunk is IK-seeded from its last point). Gripper width is the caller's job, per
        tick. Returns the (speed-clamped) targets actually commanded.

        Timed mode (latency compensation, evaluate --latency-comp): times[k] = seconds from now at
        which targets[k] is reached (increasing), now = the current sim time. The chunk then starts
        from where the PREVIOUSLY sent timed chunk is commanding the arm at `now` (commanded_at), not
        from that chunk's end - a new chunk replaces the old one mid-way - and the speed clamp uses
        each segment's real duration.

        spline=True (evaluate --exec spline): send joint velocities with the positions, central
        differences over the points' real times as in send_plan, so JTC follows a
        velocity-continuous cubic spline instead of linear segments. The LAST point gets zero
        velocity: JTC rejects a trajectory ending in motion (allow_nonzero_velocity_at_trajectory_end
        defaults to false), and with the predicted horizon as lookahead that point is replaced by
        the next chunk long before it is reached. commit: how many leading targets are the chunk's
        executed actions (default all);
        the rest is lookahead that the next chunk replaces, and an untimed next chunk is IK-seeded
        from targets[commit - 1]."""
        if times is None:
            times = [(k + 1) * self.dt for k in range(len(targets))]
        q, prev_T, v_start = self.q_cmd, self.ee_cmd, None
        if now is not None and self._sched is not None:
            q, v_start = self._sched_state(now)
            prev_T = self.kin.fk_world(q)
        q_start = q
        Ts, qs, t_prev = [], [], 0.0
        for T, t in zip(targets, times):
            T = self._speed_clamp(T, prev_T, t - t_prev)
            q = self.solve(T, q)
            Ts.append(T)
            qs.append(q)
            prev_T, t_prev = T, t
        vs = None
        if spline:
            qa, ta = [q_start] + qs, np.concatenate([[0.0], times])
            vs = [(qa[k + 1] - qa[k - 1]) / (ta[k + 1] - ta[k - 1]) if k < len(qa) - 1
                  else np.zeros_like(qa[k]) for k in range(1, len(qa))]
        points = [JointTrajectoryPoint(positions=q.tolist(), velocities=(vs[k].tolist() if spline else []),
                                       time_from_start=_duration(t))
                  for k, (q, t) in enumerate(zip(qs, times))]
        self._traj_pub.publish(JointTrajectory(joint_names=ARM_JOINTS, points=points))  # zero stamp = now
        c = len(targets) if commit is None else commit
        self.q_cmd, self.ee_cmd = qs[c - 1], Ts[c - 1]
        if now is not None:
            if spline and v_start is None:
                v_start = np.zeros_like(q_start)
            self._sched = (now + np.concatenate([[0.0], times]), [q_start] + qs,
                           [v_start] + vs if spline else None)
        return Ts

    def move_joints(self, q_target, duration):
        """Plain joint-space move (resets/homing only - not a logged action)."""
        msg = JointTrajectory(joint_names=ARM_JOINTS, points=[JointTrajectoryPoint(
            positions=list(map(float, q_target)), time_from_start=_duration(duration))])
        self._traj_pub.publish(msg)
        self.q_cmd = np.asarray(q_target, dtype=float).copy()
        self.ee_cmd = self.kin.fk_world(self.q_cmd)
        self._sched = None

    def set_width(self, width, force=False):
        width = float(width)
        if not force and self.width_cmd is not None and abs(width - self.width_cmd) < GRIPPER_RESEND_TOL:
            return
        goal = GripperCommand.Goal()
        goal.command.position = width_to_knuckle(width)
        goal.command.max_effort = GRIPPER_MAX_EFFORT
        self._gripper.send_goal_async(goal)  # fire-and-forget: progress is observed via joint_states
        self.width_cmd = width

    def wait_for_servers(self, timeout=10.0):
        if not self._gripper.wait_for_server(timeout_sec=timeout):
            raise RuntimeError(f"{GRIPPER_ACTION} unavailable")

    def _speed_clamp(self, T, prev_T, dt=None):
        """Limit the step from prev_T to MAX_EE_SPEED * dt (default: the 10 Hz tick; a safety net
        for policy outputs; the oracle's plans never hit it)."""
        if prev_T is None:
            return T
        step = T[:3, 3] - prev_T[:3, 3]
        max_step = MAX_EE_SPEED * (self.dt if dt is None else dt)
        n = np.linalg.norm(step)
        if n <= max_step:
            return T
        T = T.copy()
        T[:3, 3] = prev_T[:3, 3] + step * (max_step / n)
        return T
