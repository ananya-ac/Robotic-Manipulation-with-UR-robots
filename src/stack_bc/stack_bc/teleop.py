"""Virtual teleoperator for collect --exec interp: the oracle's moves as a 10 Hz waypoint stream.

The paper's demos (diffusion_policy demo_real_robot.py) come from a human with a SpaceMouse:
every 0.1 s the operator's current target pose is scheduled on the robot's interpolation
controller as a waypoint one step ahead, and that commanded target is the recorded action. Here
the operator is the scripted oracle. Each move is still planned by MoveIt (Pilz LIN / OMPL, from
the commanded configuration) but not executed by MoveIt: StreamedMotion samples the plan's tip
pose every 0.1 s and queues the samples, and the recorder thread schedules one per tick on the
InterpolationController (interpolation.py) - the same controller that executes the policy at eval
time (evaluate --exec interp). With no move queued the operator holds still: the last target is
scheduled again, as a SpaceMouse at rest keeps re-sending the same target.

A plan is slowed down uniformly when its 10 Hz samples would exceed SPEED_MARGIN of the
interpolator's speed caps - the SpaceMouse mapping likewise never asks for more than the caps
(demo_real_robot.py: dpos = input * max_pos_speed / frequency) - so the controller never has to
stretch a segment and every recorded action is exactly an executed waypoint.

StreamedMotion has MoveItMotion's lin / ompl interface, so ScriptedStackOracle runs unchanged:
each call blocks until the stream has been consumed and the arm has settled on the last
waypoint (JTC's goal tolerance / goal time, as the MoveIt execution it replaces waited for).
"""

import threading
from collections import deque

import numpy as np

from stack_bc import rotations as rot
from stack_bc.executor import IKFailure
from stack_bc.interpolation import MAX_POS_SPEED, MAX_ROT_SPEED
from stack_bc.motion import PlanningFailure

SPEED_MARGIN = 0.9    # fraction of the interpolator's speed caps the stream may use
GOAL_TOL = 0.01       # rad, per joint: settled on the last waypoint (JTC goal constraint)
GOAL_TIME = 1.0       # s allowed past the stream's end to settle (JTC goal_time)


class StreamedMotion:
    def __init__(self, sim, env, motion, ctrl, dt=0.1):
        """motion: MoveItMotion (planning only). ctrl: interpolation.InterpolationController."""
        self.sim, self.env, self.motion, self.ctrl, self.dt = sim, env, motion, ctrl, dt
        self.scene_monitor = motion.scene_monitor
        self._lock = threading.Lock()
        self._queue = deque()
        self._hold = None
        self.error = None
        self.last_status = None

    # ---- recorder side -----------------------------------------------------------------------

    def reset(self, T):
        """Episode start: nothing queued, hold T (the pose the controller was reset to)."""
        with self._lock:
            self._queue.clear()
            self._hold = T.copy()
        self.error = None

    def tick(self, target_time):
        """One operator command: schedule the next queued target (or the held one) for
        target_time and send the updated trajectory. Returns that target (the recorded action)."""
        with self._lock:
            if self._queue:
                self._hold = self._queue.popleft()
            T = self._hold
        now = self.sim.now()
        self.ctrl.schedule_waypoint(T, target_time, now)
        try:
            self.ctrl.publish(now)
        except IKFailure as exc:
            self.error = exc
            raise
        return T

    # ---- oracle side (MoveItMotion's interface) ----------------------------------------------

    def lin(self, T_world, speed, acc_scale=0.3, label="lin"):
        self._stream(self.motion.plan_lin(T_world, speed, self.ctrl.ex.q_cmd, acc_scale, label), label)

    def ompl(self, T_world, vel_scale=0.2, acc_scale=0.3, label="ompl"):
        self._stream(self.motion.plan_ompl(T_world, self.ctrl.ex.q_cmd, vel_scale, acc_scale, label), label)

    def waypoints(self, times, positions):
        """Tip poses (world 4x4) every dt along a joint plan (linear between its points, as
        motion.desired_q labelled the MoveIt-executed demos), retimed to the speed caps; the
        last one is the plan's end."""
        def T_at(tau):
            q = np.array([np.interp(tau, times, positions[:, j]) for j in range(positions.shape[1])])
            return self.env.kin.fk_world(q)
        duration = float(times[-1])
        n = max(1, int(np.ceil(duration / self.dt - 1e-9)))
        Ts = [T_at(min(k * self.dt, duration)) for k in range(n + 1)]
        v = max(np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(Ts, Ts[1:])) / self.dt
        w = max(rot.angle_between(a[:3, :3], b[:3, :3]) for a, b in zip(Ts, Ts[1:])) / self.dt
        scale = max(1.0, v / (SPEED_MARGIN * MAX_POS_SPEED), w / (SPEED_MARGIN * MAX_ROT_SPEED))
        if scale > 1.0:
            n = int(np.ceil(duration * scale / self.dt - 1e-9))
            Ts = [T_at(min(k * self.dt / scale, duration)) for k in range(n + 1)]
        return Ts[1:]

    def _stream(self, plan, label):
        if self.error is not None:
            raise PlanningFailure(f"{label}: streaming stopped earlier: {self.error}")
        with self._lock:
            self._queue.extend(self.waypoints(*plan))
        if not self.sim.wait_for(lambda: not self._queue or self.error is not None, 1e9):
            raise PlanningFailure(f"{label}: stream not consumed")
        if self.error is not None:
            raise PlanningFailure(f"{label}: {self.error}")
        self.sim.sleep(self.dt)            # the last waypoint was scheduled one tick ahead
        q_goal = self.ctrl.ex.q_cmd
        ok = self.sim.wait_for(lambda: np.max(np.abs(self.env.snapshot().q_arm - q_goal)) < GOAL_TOL, GOAL_TIME)
        self.last_status = (label, "SUCCEEDED" if ok else "ABORTED")
        if not ok:
            print(f"[teleop] {label}: not settled within {GOAL_TIME} s of the stream's end", flush=True)
