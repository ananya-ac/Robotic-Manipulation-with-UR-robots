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

Noise injection (collect --noise; DART-style, Laskey et al. 2017): the scripted expert never errs,
so its demos never show the off-nominal states a policy drifts into, nor how to come back. With
noise on, a perturbation is added to the waypoints actually EXECUTED, while the recorded action
stays the clean waypoint - so every perturbed tick pairs an off-path observation with the
expert's on-path target: a correction. Per move (NOISE_PROB of them), one random offset (xy in a
disc, z, yaw) is shaped by a half-sine bump over a window of the move (NOISE_WINDOW: zero at its
edges), so the move still starts and ends exactly on the expert's path - hover, grasp and place
poses are reached clean, and contact phases (the last part of a descent, the first part of a
retreat, the test lift, back-offs) are never perturbed. The bump's own speed is capped (NOISE_SPEED
/ NOISE_ROT_SPEED, and the interpolator caps minus the move's speed) so the controller never has
to stretch a segment. Plans start from the CLEAN configuration the previous plan ended at, never
from the perturbed command, so the recorded actions are exactly the noise-free demo.
"""

import threading
from collections import deque

import numpy as np

from stack_bc import rotations as rot
from scipy.spatial.transform import Rotation, Slerp

from stack_bc.executor import MAX_JOINT_STEP, IKFailure
from stack_bc.interpolation import FREQUENCY, MAX_POS_SPEED, MAX_ROT_SPEED
from stack_bc.motion import DEFAULT_TRANSIT, PlanningFailure

SPEED_MARGIN = 0.9    # fraction of the interpolator's speed caps the stream may use
GOAL_TOL = 0.01       # rad, per joint: settled on the last waypoint (JTC goal constraint)
GOAL_TIME = 1.0       # s allowed past the stream's end to settle (JTC goal_time)
# Transit trackability (cluttered station, 2026-11-19): a valid joint plan can still be untrackable
# once streamed as tip poses - the controller's nearest-solution IK (executor.solve) loses the
# plan's branch ("IK branch jump" / "no IK for target") on paths that swing the hand high. Before
# streaming, the IK chain is run over the waypoints at about the controller's sample spacing, and
# must end at the plan's own final configuration; otherwise the transit is re-planned.
TRACK_END_TOL = 0.05  # rad, per joint
TRACK_FAST_STEP = 0.02   # rad per 8 ms sample (~2.5 rad/s): faster joint motion is re-checked at full rate

# Noise injection (collect --noise, see the module docstring). Moves are matched by the oracle's
# label suffix ("pick0/descend" -> "descend"); unlisted moves (test_lift, back_off) are never perturbed.
NOISE_PROB = 0.7      # fraction of eligible moves perturbed (the rest stay clean demos)
# label -> (max xy offset m, max |z| offset m, max |yaw| offset rad, window (start, end) as move fractions)
NOISE_MOVES = {
    "transit": (0.03, 0.015, np.radians(8), (0.15, 0.85)),
    "rise": (0.03, 0.015, np.radians(8), (0.15, 0.85)),
    "over": (0.03, 0.015, np.radians(8), (0.15, 0.85)),
    "down": (0.03, 0.015, np.radians(8), (0.15, 0.85)),
    "descend": (0.015, 0.0, np.radians(4), (0.0, 0.7)),     # clean over the last 30% (contact)
    "retreat": (0.015, 0.0, np.radians(4), (0.3, 1.0)),     # clean over the first 30% (fingers at the stack)
}
NOISE_SPEED = 0.05            # m/s cap on the bump's own speed
NOISE_ROT_SPEED = np.radians(15)
MIN_NOISE_TICKS = 6           # moves shorter than this stay clean


def noise_bump(n, window):
    """(n,) half-sine envelope over move fraction (k+1)/n, zero outside window = (start, end)."""
    u = (np.arange(1, n + 1) / n - window[0]) / (window[1] - window[0])
    return np.where((u > 0) & (u < 1), np.sin(np.pi * np.clip(u, 0, 1)), 0.0)


class StreamedMotion:
    def __init__(self, sim, env, motion, ctrl, dt=0.1, noise=False):
        """motion: MoveItMotion (planning only). ctrl: interpolation.InterpolationController.
        noise: inject execution noise (module docstring); each episode's draws come from the rng
        given to reset()."""
        self.sim, self.env, self.motion, self.ctrl, self.dt = sim, env, motion, ctrl, dt
        self.noise = noise
        self.scene_monitor = motion.scene_monitor
        self._lock = threading.Lock()
        self._queue = deque()     # (clean target, executed target) per tick
        self._hold = None
        self._q_clean = None      # arm joints the last clean plan ended at (next plan's start)
        self._rng = None
        self.error = None
        self.last_status = None
        self.perturbed_moves = 0

    # ---- recorder side -----------------------------------------------------------------------

    def reset(self, T, rng=None):
        """Episode start: nothing queued, hold T (the pose the controller was reset to).
        rng: the episode's noise rng (noise=True)."""
        with self._lock:
            self._queue.clear()
            self._hold = T.copy()
        self._q_clean = None
        self._rng = rng
        self.error = None
        self.perturbed_moves = 0

    def tick(self, target_time):
        """One operator command: schedule the next queued target (or the held one) for
        target_time and send the updated trajectory. Returns the CLEAN target (the recorded
        action); with noise, the executed one may be perturbed."""
        with self._lock:
            if self._queue:
                self._hold, T_exec = self._queue.popleft()
            else:
                T_exec = self._hold
            T = self._hold
        now = self.sim.now()
        self.ctrl.schedule_waypoint(T_exec, target_time, now)
        try:
            self.ctrl.publish(now)
        except IKFailure as exc:
            self.error = exc
            raise
        return T

    # ---- oracle side (MoveItMotion's interface) ----------------------------------------------

    def _q_start(self):
        """Plan start: with noise, where the previous clean plan ended (the commanded
        configuration may be perturbed); otherwise - and before an episode's first move - the
        controller's command, as without noise injection."""
        return self.ctrl.ex.q_cmd if not self.noise or self._q_clean is None else self._q_clean

    def lin(self, T_world, speed, acc_scale=0.3, label="lin"):
        q0 = self._q_start()
        plan = self.motion.plan_lin(T_world, speed, q0, acc_scale, label)
        why = self.untrackable(q0, self.waypoints(*plan), plan[1][-1])
        if why is not None:      # deterministic: fail cleanly before streaming instead of mid-stream
            raise PlanningFailure(f"{label}: LIN not trackable ({why})")
        self._stream(plan, label)

    def ompl(self, T_world, vel_scale=0.2, acc_scale=0.3, label="ompl", profile=None):
        """A transit, re-planned (up to the profile's retries) until it is trackable (TRACK_END_TOL)."""
        q0 = self._q_start()
        retries = (profile or DEFAULT_TRANSIT).retries
        for attempt in range(retries + 1):
            plan = self.motion.plan_ompl(T_world, q0, vel_scale, acc_scale, label, profile)
            why = self.untrackable(q0, self.waypoints(*plan), plan[1][-1])
            if why is None:
                break
            print(f"[teleop] {label}: plan {attempt + 1} not trackable ({why})", flush=True)
            if attempt == retries:
                raise PlanningFailure(f"{label}: no trackable plan ({why})")
        self._stream(plan, label)

    def untrackable(self, q0, Ts, q_end):
        """None if the controller's IK chain (executor.solve: nearest solution, MAX_JOINT_STEP)
        follows the tip waypoints Ts from q0 - poses interpolated as the interpolator does - and
        ends within TRACK_END_TOL of q_end; else the reason. Each waypoint segment is checked every
        ~25 ms, and again at the controller's own FREQUENCY where the joints move fast (a branch can
        be lost between coarse samples near a singularity)."""
        kin = self.env.kin
        q = np.asarray(q0, dtype=float)
        prev = kin.fk_world(q)
        coarse = max(1, int(round(self.dt * FREQUENCY / 3)))
        fine = max(1, int(round(self.dt * FREQUENCY)))
        for T in Ts:
            q_seg, why = q, None
            for n_sub in (coarse, fine):
                q, why, fast = self._chain(kin, q_seg, prev, T, n_sub)
                if why is None and not fast:
                    break
            if why is not None:
                return why
            prev = T
        err = float(np.max(np.abs(q - np.asarray(q_end, dtype=float))))
        return None if err <= TRACK_END_TOL else f"ends {err:.2f} rad off the plan (other IK branch)"

    @staticmethod
    def _chain(kin, q, T0, T1, n_sub):
        """IK chain from q over n_sub interpolated poses T0 -> T1: (q, reason or None, fast)."""
        s = np.arange(1, n_sub + 1) / n_sub
        rots = Slerp([0.0, 1.0], Rotation.from_matrix([T0[:3, :3], T1[:3, :3]]))(s).as_matrix()
        fast = False
        for si, R in zip(s, rots):
            Ti = np.eye(4)
            Ti[:3, :3], Ti[:3, 3] = R, (1 - si) * T0[:3, 3] + si * T1[:3, 3]
            qn = kin.ik_world(Ti, q)
            if qn is None:
                return q, f"no IK at {np.round(Ti[:3, 3], 3)}", fast
            step = float(np.max(np.abs(qn - q)))
            if step > MAX_JOINT_STEP:
                return q, f"branch jump at {np.round(Ti[:3, 3], 3)}", fast
            fast = fast or step > TRACK_FAST_STEP * 12 / n_sub
            q = qn
        return q, None, fast

    def perturbed(self, Ts, label):
        """Executed targets for the clean waypoints Ts of the move `label` (Ts itself when the
        move is not perturbed)."""
        spec = NOISE_MOVES.get(label.rsplit("/", 1)[-1])
        if not self.noise or self._rng is None or spec is None or len(Ts) < MIN_NOISE_TICKS:
            return Ts
        if self._rng.random() >= NOISE_PROB:
            return Ts
        a_xy, a_z, a_yaw, window = spec
        r, phi = a_xy * np.sqrt(self._rng.random()), self._rng.uniform(0, 2 * np.pi)
        d = np.array([r * np.cos(phi), r * np.sin(phi), self._rng.uniform(-a_z, a_z)])
        dyaw = self._rng.uniform(-a_yaw, a_yaw)
        # Cap the bump's peak speed (amplitude * pi / its duration) on top of the move's own speed.
        duration = (window[1] - window[0]) * len(Ts) * self.dt
        v = max(np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(Ts, Ts[1:])) / self.dt
        w = max(rot.angle_between(a[:3, :3], b[:3, :3]) for a, b in zip(Ts, Ts[1:])) / self.dt
        v_room = min(NOISE_SPEED, 0.98 * MAX_POS_SPEED - v)
        w_room = min(NOISE_ROT_SPEED, 0.98 * MAX_ROT_SPEED - w)
        peak = np.pi / duration
        d *= min(1.0, max(v_room, 0.0) / max(np.linalg.norm(d) * peak, 1e-9))
        dyaw *= min(1.0, max(w_room, 0.0) / max(abs(dyaw) * peak, 1e-9))
        out = []
        for T, s in zip(Ts, noise_bump(len(Ts), window)):
            Tp = T.copy()
            Tp[:3, 3] += s * d
            Tp[:3, :3] = rot.rot_z(s * dyaw) @ T[:3, :3]
            out.append(Tp)
        self.perturbed_moves += 1
        return out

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
        Ts = self.waypoints(*plan)
        self._q_clean = np.asarray(plan[1][-1], dtype=float)
        with self._lock:
            self._queue.extend(zip(Ts, self.perturbed(Ts, label)))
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
