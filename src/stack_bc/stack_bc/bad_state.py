"""DAgger bad-state gate: decides from privileged sim state when the expert must take over.

Two parts, both pure numpy on env.Snapshot (no ROS / sim, so the same code runs live in
stack_bc.dagger and offline on recorded qpos via states.QposDecoder - data/eval/dagger_gate.py):

analyze(snap) -> TaskState: what the task looks like right now
  * stack     the cube indices already stacked on the marker, base first (env.stack_success's
              tolerances, built up level by level, so ANY order counts - the eval metric is
              any_order_success)
  * grasped   the cube held between the fingers (geometry: tip within HELD_MAX_DIST of its
              centre, AND the measured gap within the oracle's GRASP_WIDTH_RANGE), else None
  * free      cubes neither stacked, grasped nor covered by another cube (pickable)
  * next_src  the free upright cube nearest the marker (the demos' nearest_marker rule)
  * stage     progress counter 2 * len(stack) + (1 if a non-stacked cube is grasped and lifted):
              0 .. 6; it only increases on the nominal path
  * irrecoverable  why the scripted expert cannot fix the state (toppled / off-table /
              unreachable cube), else None
The expert (expert.py) plans from the same TaskState, so the gate and the labeller agree on
what "stacked", "held" and "next" mean.

Gate.update(snap, width_cmd) -> Verdict | None, once per 10 Hz tick while the POLICY drives.
Bad states (the DAgger plan's B1-B8; thresholds in GateConfig, deliberately tighter than the
success tolerances so the expert steps in before a failure, calibrated against the demos with
dagger_gate.py calibrate):
  hard (take over at once)
    B3 bad_approach        descending onto a cube (tip within approach_zone_z of its centre,
                           within approach_zone_xy) off-centre / mis-yawed
    B4 empty_grasp         gripper commanded closed for grasp_settle_ticks with no cube between the fingers
       bad_grasp           ... a cube there but the gap outside GRASP_WIDTH_RANGE (edge / corner grasp)
       offcenter_grasp     ... the cube held off-centre / rotated / tilted in the hand
       dropped             a grasped, lifted cube left the hand while the gripper stayed closed
    B5 bad_place_approach  carrying a cube down onto the place target off-centre
    B6 bad_release         the gripper opened while the carried cube was not over its place target
    B7 disturbed           a resting cube (away from the tip) moved by more than disturb_tol
       stack_broken        the stacked prefix shrank
    B8 tip_low             the tip below the table margin
  soft (only after the condition has held for soft_grace s more)
    B1 stall               no stage progress for stage_timeout[stage] s
       still               the tip (and gripper) not moving for still_timeout s
    B2 dither              approach target switched A -> B -> A within dither_window s
  abort (the expert cannot recover; the episode ends unlabelled from here)
    TaskState.irrecoverable
"""

from collections import deque
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from stack_bc import rotations as rot
from stack_bc import task

HELD_MAX_DIST = 0.03      # m, tip to cube centre (scene_gt.HELD_MAX_DIST; not imported: no ROS here)
GRASP_WIDTH_RANGE = (task.CUBE_SIZE - 0.012, task.CUBE_SIZE + 0.004)   # oracle.GRASP_WIDTH_RANGE
GRIPPER_THRESHOLD = 0.0425   # m, commanded width below this = "close" (evaluate.GRIPPER_THRESHOLD)
WIDTH_OPEN_MIN = 0.07        # m, measured gap above this = fingers open
XY_TOL, Z_TOL, TILT_TOL = 0.01, 0.005, np.deg2rad(10)   # env.stack_success's defaults
LIFTED = 0.005               # m, cube centre above its resting height = lifted
REACH_MARGIN = 0.03          # m beyond the spawn region a free cube still counts as reachable
# Cube centre in the tip frame for a nominal oracle grasp (median over 20 v2 demos, lifted ticks; the
# fingers close off the tip's origin by ~6 mm along tip x and push the tip ~4 mm up the cube).
NOMINAL_TIP_CUBE = np.array([-0.0061, -0.0004, 0.0038])


def cube_tilt(R):
    """Tilt from vertical of whichever body axis is closest to world z (env.stack_success)."""
    return float(np.arccos(np.clip(np.max(np.abs(R[2, :])), -1, 1)))


def quarter_yaw_error(R_a, R_b):
    """|yaw difference| mod a quarter turn (a cube's 4-fold symmetry; tip x vs cube faces)."""
    return abs(float(rot.wrap_to_quarter_turn(rot.yaw_of(R_a) - rot.yaw_of(R_b))))


@dataclass
class TaskState:
    stack: list
    grasped: object           # int | None
    free: list
    next_src: object          # int | None
    stage: int
    lifted: bool              # the grasped cube is off its support
    tilt: np.ndarray          # (N,) rad
    irrecoverable: object     # str | None
    marker_xy: np.ndarray

    def place_target(self, snap):
        """(xy, centre z) the grasped cube should be released at: on the marker (empty stack) or
        on the top of the stack; None when nothing (or a stacked cube) is held."""
        if self.grasped is None or self.grasped in self.stack:
            return None
        level = len(self.stack)
        xy = self.marker_xy if level == 0 else snap.cube_pos[self.stack[-1], :2]
        return np.asarray(xy, dtype=float), task.CUBE_REST_Z + level * task.CUBE_SIZE


def _held_geometry(snap):
    d = np.linalg.norm(snap.cube_pos - snap.ee[:3, 3], axis=1)
    i = int(np.argmin(d))
    return i if d[i] < HELD_MAX_DIST else None


def _stack_prefix(snap, marker_xy, tilt):
    """Cubes stacked on the marker, base first, built level by level with stack_success's
    tolerances (any order)."""
    pos = snap.cube_pos
    cand = [i for i in range(task.N_CUBES)
            if abs(pos[i, 2] - task.CUBE_REST_Z) <= Z_TOL and tilt[i] <= TILT_TOL
            and np.linalg.norm(pos[i, :2] - marker_xy) <= task.MARKER_XY_TOL]
    if not cand:
        return []
    stack = [min(cand, key=lambda i: np.linalg.norm(pos[i, :2] - marker_xy))]
    for level in range(1, task.N_CUBES):
        below = pos[stack[-1]]
        cand = [i for i in range(task.N_CUBES) if i not in stack and tilt[i] <= TILT_TOL
                and np.linalg.norm(pos[i, :2] - below[:2]) <= XY_TOL
                and abs(pos[i, 2] - (task.CUBE_REST_Z + level * task.CUBE_SIZE)) <= Z_TOL]
        if not cand:
            break
        stack.append(min(cand, key=lambda i: np.linalg.norm(pos[i, :2] - below[:2])))
    return stack


def _resting_z(snap, i):
    """Centre height cube i would rest at where it is: on the table or on a cube below it."""
    z = task.CUBE_REST_Z
    for j in range(task.N_CUBES):
        if j != i and np.linalg.norm(snap.cube_pos[j, :2] - snap.cube_pos[i, :2]) < 0.6 * task.CUBE_SIZE \
                and snap.cube_pos[j, 2] < snap.cube_pos[i, 2] - task.CUBE_SIZE / 2:
            z = max(z, snap.cube_pos[j, 2] + task.CUBE_SIZE)
    return z


def analyze(snap, marker_xy=None):
    marker_xy = np.asarray(snap.marker_pos[:2] if marker_xy is None else marker_xy, dtype=float)
    pos = snap.cube_pos
    tilt = np.array([cube_tilt(R) for R in snap.cube_rot])
    held = _held_geometry(snap)
    grasped = held if held is not None and GRASP_WIDTH_RANGE[0] <= snap.width <= GRASP_WIDTH_RANGE[1] else None
    stack = _stack_prefix(snap, marker_xy, tilt)
    covered = {j for j in range(task.N_CUBES) for i in range(task.N_CUBES)
               if i != j and np.linalg.norm(pos[i, :2] - pos[j, :2]) < task.CUBE_SIZE
               and pos[i, 2] > pos[j, 2] + task.CUBE_SIZE / 2}
    free = [i for i in range(task.N_CUBES) if i not in stack and i != grasped and i not in covered]
    upright_free = [i for i in free if tilt[i] <= TILT_TOL]
    next_src = min(upright_free, key=lambda i: np.linalg.norm(pos[i, :2] - marker_xy)) if upright_free else None
    lifted = grasped is not None and pos[grasped, 2] > _resting_z(snap, grasped) + LIFTED
    stage = 2 * len(stack) + (1 if grasped is not None and grasped not in stack and lifted else 0)

    irrecoverable = None
    for i in range(task.N_CUBES):
        if i == grasped:
            continue
        if pos[i, 2] < task.TABLE_TOP_Z - 0.01 or np.any(np.abs(pos[i, :2] - task.TABLE_CENTER_XY) > task.TABLE_HALF_EXTENT):
            irrecoverable = f"cube{i}_off_table"
        elif tilt[i] > TILT_TOL and pos[i, 2] < _resting_z(snap, i) + LIFTED:
            irrecoverable = f"cube{i}_toppled"
        elif i in free and not (task.SPAWN_X[0] - REACH_MARGIN <= pos[i, 0] <= task.SPAWN_X[1] + REACH_MARGIN
                                and task.SPAWN_Y[0] - REACH_MARGIN <= pos[i, 1] <= task.SPAWN_Y[1] + REACH_MARGIN):
            irrecoverable = f"cube{i}_out_of_reach"
    return TaskState(stack=stack, grasped=grasped, free=free, next_src=next_src, stage=stage, lifted=lifted,
                     tilt=tilt, irrecoverable=irrecoverable, marker_xy=marker_xy)


def grasp_quality(snap, i):
    """(offset in the tip's xy plane m, depth offset along the tip z m, yaw error rad, tilt rad)
    of cube i in the hand, relative to a nominal oracle grasp (NOMINAL_TIP_CUBE, faces aligned)."""
    T_tip_cube = np.linalg.inv(snap.ee) @ rot.pose_matrix(snap.cube_pos[i], snap.cube_rot[i])
    p = T_tip_cube[:3, 3] - NOMINAL_TIP_CUBE
    return float(np.linalg.norm(p[:2])), float(abs(p[2])), quarter_yaw_error(snap.ee[:3, :3], snap.cube_rot[i]), \
        cube_tilt(snap.cube_rot[i])


@dataclass
class GateConfig:
    dt: float = 0.1
    # B1 stall: max s per stage (index = TaskState.stage 0..5): stage 0 = scan pose -> first cube lifted
    stage_timeout: list = field(default_factory=lambda: [14.0, 10.0, 12.0, 10.0, 12.0, 10.0])
    still_speed: float = 0.01          # m/s
    still_timeout: float = 3.0         # s
    soft_grace: float = 1.0            # s a soft condition must persist past its threshold
    # B2 dither
    dither_window: float = 6.0         # s
    track_xy: float = 0.05             # m, tip xy within this of a free cube = approaching it
    track_z: float = task.HOVER_HEIGHT + 0.03   # m, ... and at most this far above its centre
    # B3 approach
    approach_zone_xy: float = 0.03
    approach_zone_z: float = 0.03      # m, tip above the cube centre
    approach_xy_tol: float = 0.006
    approach_yaw_tol: float = np.deg2rad(10)
    # B4 grasp
    grasp_settle_ticks: int = 5
    grasp_offset_tol: float = 0.008
    grasp_depth_tol: float = 0.015
    grasp_yaw_tol: float = np.deg2rad(15)
    grasp_tilt_tol: float = np.deg2rad(10)
    # B5 / B6 place, release
    place_zone_xy: float = 0.03
    place_zone_z: float = 0.025        # m, carried cube centre above its target centre
    place_xy_tol: float = 0.006
    release_xy_tol: float = 0.007
    release_z_tol: float = 0.015
    # B7 disturbance
    disturb_tol: float = 0.01
    disturb_tip_clear: float = 0.06    # m, cubes within this of the tip are being handled, not disturbed
    # B8 safety
    tip_min_z: float = task.TABLE_TOP_Z + 0.012

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self):
        return asdict(self)


@dataclass
class Verdict:
    kind: str           # "takeover" | "abort"
    reason: str
    hard: bool
    t: float
    detail: str = ""


HARD_REASONS = ("bad_approach", "empty_grasp", "bad_grasp", "offcenter_grasp", "dropped", "bad_place_approach",
                "bad_release", "disturbed", "stack_broken", "tip_low")
SOFT_REASONS = ("stall", "still", "dither")
REASONS = HARD_REASONS + SOFT_REASONS + ("abort",)


class Gate:
    def __init__(self, config=None, marker_xy=None):
        self.cfg = config or GateConfig()
        self.marker_xy = marker_xy
        self.reset()

    def reset(self, marker_xy=None):
        """New episode."""
        if marker_xy is not None:
            self.marker_xy = marker_xy
        self.t = None
        self.max_stack = 0
        self.cube_ref = [None] * task.N_CUBES
        self._restart()

    def _restart(self):
        """Timers / event state; also at every handback (the policy gets a fresh start)."""
        self.stage, self.stage_t0 = None, None
        self.move_t0 = None              # last time the tip / gripper moved
        self.prev_ee, self.prev_width = None, None
        self.closed_ticks = 0
        self.grasp_checked = False
        self.was_lifted = None           # cube index grasped and lifted on the previous tick
        self.prev_grasped = None
        self.prev_closed = None
        self.prev_place = None           # (grasped, place target) of the previous tick
        self.targets = deque()           # (t, cube) approach-target changes
        self.soft_since = {}

    def handback(self, snap):
        """The expert hands control back: restart the timers and re-reference the cubes."""
        self._restart()
        self.cube_ref = [None] * task.N_CUBES
        self.max_stack = len(analyze(snap, self.marker_xy).stack)

    def _soft(self, reason, active, t, detail):
        if not active:
            self.soft_since.pop(reason, None)
            return None
        t0 = self.soft_since.setdefault(reason, t)
        if t - t0 >= self.cfg.soft_grace:
            return Verdict("takeover", reason, False, t, detail)
        return None

    def update(self, snap, width_cmd, state=None):
        """One tick under policy control. width_cmd: the gripper width the policy commands for
        this tick (checked BEFORE it is sent, so a bad release can be vetoed). Returns the first
        Verdict, or None."""
        t = snap.stamp
        s = state or analyze(snap, self.marker_xy)
        tip = snap.ee[:3, 3]
        closed = width_cmd < GRIPPER_THRESHOLD

        if s.irrecoverable:
            return Verdict("abort", "abort", True, t, s.irrecoverable)
        verdict = self._hard(snap, s, tip, closed, t)
        # bookkeeping for the next tick (also when a verdict fired: offline replays keep going)
        self.prev_grasped, self.prev_closed = s.grasped, closed
        self.was_lifted = s.grasped if s.grasped is not None and s.lifted else (
            self.was_lifted if closed and self.was_lifted is not None and s.grasped is None else None)
        if verdict is not None:
            self._track(snap, s, tip, closed, t)
            return verdict
        return self._track(snap, s, tip, closed, t)

    def _hard(self, snap, s, tip, closed, t):
        c = self.cfg
        if tip[2] < c.tip_min_z:
            return Verdict("takeover", "tip_low", True, t, f"tip z {tip[2]:.3f}")
        # B7: stack shrank / a resting cube moved
        self.max_stack = max(self.max_stack, len(s.stack))
        if len(s.stack) < self.max_stack:
            return Verdict("takeover", "stack_broken", True, t, f"stack {s.stack} (had {self.max_stack})")
        for i in range(task.N_CUBES):
            near = np.linalg.norm(snap.cube_pos[i] - tip) < c.disturb_tip_clear
            if i == s.grasped or near or self.cube_ref[i] is None:
                self.cube_ref[i] = None if (i == s.grasped or near) else snap.cube_pos[i].copy()
                continue
            moved = float(np.linalg.norm(snap.cube_pos[i] - self.cube_ref[i]))
            if moved > c.disturb_tol:
                return Verdict("takeover", "disturbed", True, t, f"cube{i} moved {moved * 1000:.0f} mm")
        # B6: release commanded now, the carried cube not over its target
        target = s.place_target(snap)
        if self.prev_closed and not closed and s.grasped is not None and s.lifted and target is not None:
            xy_err = float(np.linalg.norm(snap.cube_pos[s.grasped, :2] - target[0]))
            dz = float(snap.cube_pos[s.grasped, 2] - target[1])
            if xy_err > c.release_xy_tol or dz > c.release_z_tol:
                return Verdict("takeover", "bad_release", True, t, f"xy err {xy_err * 1000:.1f} mm, dz {dz * 1000:.0f} mm")
        # B4: grasp outcome, once per close event; then a dropped cube
        self.closed_ticks = self.closed_ticks + 1 if closed else 0
        if not closed:
            self.grasp_checked = False
        if closed and not self.grasp_checked and self.closed_ticks >= c.grasp_settle_ticks:
            self.grasp_checked = True
            held = _held_geometry(snap)
            if held is None:
                return Verdict("takeover", "empty_grasp", True, t, f"width {snap.width * 1000:.0f} mm")
            if held not in s.stack:          # closing on an already-stacked cube = still placing
                if s.grasped is None:
                    return Verdict("takeover", "bad_grasp", True, t, f"cube{held} width {snap.width * 1000:.1f} mm")
                off, depth, yaw, tilt = grasp_quality(snap, held)
                if off > c.grasp_offset_tol or depth > c.grasp_depth_tol or yaw > c.grasp_yaw_tol or tilt > c.grasp_tilt_tol:
                    return Verdict("takeover", "offcenter_grasp", True, t,
                                   f"cube{held} off {off * 1000:.1f} mm depth {depth * 1000:.1f} mm "
                                   f"yaw {np.degrees(yaw):.1f} tilt {np.degrees(tilt):.1f} deg")
        if closed and self.was_lifted is not None and s.grasped is None and self.was_lifted not in s.stack:
            return Verdict("takeover", "dropped", True, t, f"cube{self.was_lifted}")
        # B3: descending onto a free cube off-centre / mis-yawed (gripper open)
        if not closed and s.grasped is None and snap.width > WIDTH_OPEN_MIN:
            for i in s.free:
                d_xy = float(np.linalg.norm(tip[:2] - snap.cube_pos[i, :2]))
                dz = tip[2] - snap.cube_pos[i, 2]
                if d_xy < c.approach_zone_xy and -0.01 < dz < c.approach_zone_z:
                    yaw = quarter_yaw_error(snap.ee[:3, :3], snap.cube_rot[i])
                    if d_xy > c.approach_xy_tol or yaw > c.approach_yaw_tol:
                        return Verdict("takeover", "bad_approach", True, t,
                                       f"cube{i} xy err {d_xy * 1000:.1f} mm yaw {np.degrees(yaw):.1f} deg dz {dz * 1000:.0f} mm")
        # B5: carrying down onto the target off-centre
        if target is not None and s.lifted:
            xy_err = float(np.linalg.norm(snap.cube_pos[s.grasped, :2] - target[0]))
            dz = snap.cube_pos[s.grasped, 2] - target[1]
            if xy_err < c.place_zone_xy and dz < c.place_zone_z and xy_err > c.place_xy_tol:
                return Verdict("takeover", "bad_place_approach", True, t,
                               f"cube{s.grasped} xy err {xy_err * 1000:.1f} mm dz {dz * 1000:.0f} mm")
        return None

    def _track(self, snap, s, tip, closed, t):
        """Soft conditions (B1 stall / still, B2 dither); always updates their timers."""
        c = self.cfg
        if self.stage is None or s.stage > self.stage:
            self.stage, self.stage_t0 = s.stage, t
        elif s.stage < self.stage:      # regressions (a dropped cube) restart the clock at the lower stage
            self.stage, self.stage_t0 = s.stage, t
        moving = self.prev_ee is None or \
            np.linalg.norm(tip - self.prev_ee) / c.dt > c.still_speed or abs(snap.width - self.prev_width) > 0.001
        if moving or self.move_t0 is None:
            self.move_t0 = t
        self.prev_ee, self.prev_width = tip.copy(), snap.width
        # dither: approach target A -> B -> A
        if s.grasped is None and not closed:
            near = [i for i in s.free if np.linalg.norm(tip[:2] - snap.cube_pos[i, :2]) < c.track_xy
                    and tip[2] - snap.cube_pos[i, 2] < c.track_z]
            if near:
                tgt = min(near, key=lambda i: np.linalg.norm(tip[:2] - snap.cube_pos[i, :2]))
                if not self.targets or self.targets[-1][1] != tgt:
                    self.targets.append((t, tgt))
        while self.targets and t - self.targets[0][0] > c.dither_window:
            self.targets.popleft()
        seq = [g for _, g in self.targets]
        dither = any(seq[k] == seq[k + 2] for k in range(len(seq) - 2))

        timeout = c.stage_timeout[min(self.stage, len(c.stage_timeout) - 1)]
        if self.stage < 2 * task.N_CUBES:
            v = self._soft("stall", t - self.stage_t0 > timeout, t, f"stage {self.stage} for {t - self.stage_t0:.1f} s")
            if v:
                return v
        v = self._soft("still", t - self.move_t0 > c.still_timeout and len(s.stack) < task.N_CUBES, t,
                       f"still {t - self.move_t0:.1f} s")
        if v:
            return v
        if dither:
            self.targets.clear()
            return Verdict("takeover", "dither", False, t, f"targets {seq}")
        return None
