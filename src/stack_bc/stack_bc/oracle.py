"""Scripted pick-and-stack expert, executed through MoveIt (Pilz LIN, optionally OMPL transits).

Runs sequentially (plan -> execute -> check -> next move) while the recorder samples a 10 Hz
stream in its own thread. Every move is a straight top-down line (tip z -> world -z) between
waypoints inside the IK-feasible set the feasibility map checked. Uses privileged ground-truth
cube poses (sim only), re-read at each decision point so a nudged cube is re-targeted.

Per cube placed on the stack (stack order = a random permutation; order[0] is the base):
  rise/transit at a safe height -> hover over the cube -> slow descend -> close (width 0, force-
  limited) -> GRASP GATE -> lift -> transit at max(pick hover, place hover) -> hover over the stack
  -> slow descend to contact + clearance -> open -> retreat up.

transit="ompl" (collect --transit ompl): each transit (rise -> over -> down above) is instead ONE
OMPL move straight to the hover pose, planned against scene_gt's ground-truth world, so demos show
the planner's path variety; descend / close / gate / lift / place / retreat stay Pilz LIN.

The waypoint geometry (pick_poses, place_pose) is module-level so the DAgger expert (expert.py)
computes exactly the same targets from a state.

Grasp gate (never log a failed grasp as expert data): after the gripper stops closing, the measured
fingertip gap must be consistent with a cube between the pads, and a 1.5 cm test lift must bring
the cube up with the tip. On failure: open, back off, retry once from the cube's current pose;
a second failure ends the episode as failed.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional

import numpy as np

from stack_bc import rotations as rot
from stack_bc import task
from stack_bc.gripper import WIDTH_CLOSED, WIDTH_OPEN

V_FREE = 0.20          # m/s, free-space moves (paper's UR5 station caps at 0.43)
V_APPROACH = 0.05      # m/s, final descend onto a cube / the stack
V_LIFT = 0.10          # m/s
MIN_MOVE = 0.002       # m; skip moves shorter than this (no rotation change either)
TEST_LIFT = 0.015      # m
CARRY_MAX = 0.53       # m, highest ExpertProfile.carry_height (top-down IK ceiling ~0.55 over the table)
GRASP_WIDTH_RANGE = (task.CUBE_SIZE - 0.012, task.CUBE_SIZE + 0.004)  # measured gap holding a cube
GRIPPER_SETTLE = 0.3   # s of sim time with |d width| < 0.5 mm per 0.1 s -> gripper stopped
GRIPPER_SETTLE_NO_DWELL = 0.1   # dwell=False: one still tick, once the gap has moved (see _set_gripper)
GRIPPER_MOVED = 0.001  # m the gap must have moved (or be within of the target) before it counts as stopped
GRIPPER_TIMEOUT = 2.0  # s
TEST_LIFT_DWELL = 0.3  # s still after the test lift before the grasp gate reads the cube (dwell=True)
MAX_GRASP_ATTEMPTS = 2
OMPL_VEL = 0.2         # joint velocity scaling for OMPL transits (also oracle_obj_unknown's)
OMPL_ACC = 0.3         # acceleration scaling for OMPL transits (motion's default)

@dataclass(frozen=True)
class ExpertProfile:
    """How one expert moves (collect --expert, notes/multi_expert.md): transit speed, approach /
    lift speeds and hover height. The decisions (what to pick, where to place), the pick / place
    geometry, the grasp gate and the gripper timing are shared by all experts.
    transit: motion.TRANSIT_PROFILES name of the transit planner."""
    name: str
    transit_vel: float = OMPL_VEL      # joint velocity scaling of OMPL transits
    transit_acc: float = OMPL_ACC      # joint acceleration scaling of OMPL transits
    v_approach: float = V_APPROACH     # m/s, final descents onto a cube / the stack
    v_lift: float = V_LIFT             # m/s, test lift, retreat, back-off
    hover_height: float = task.HOVER_HEIGHT   # m, pre-grasp / pre-place clearance (descent length)
    transit: str = "rrtconnect"
    # Cluttered station: carry height (tip z) for the transit to a place. None = the usual carry
    # (straight from the test-lift pose to the hover over the place). Set: LIN rise to it after the
    # test lift, transit at it, LIN down to the usual hover, then the normal descent - so a carried
    # cube clears the 16 cm wall (padded top 0.485 + cube half 0.02 + margin) instead of needing a
    # detour (STOMP's straight-line start can't find one). Posts (padded tops 0.525 / 0.535) stay
    # above any reachable carry height; those still need a route around.
    carry_height: Optional[float] = None

    def __post_init__(self):
        if self.hover_height > task.HOVER_HEIGHT:
            # a 14 cm retreat off the 3-cube stack (tip z 0.56) is past the IK ceiling: Pilz LIN fails
            raise ValueError("hover_height above task.HOVER_HEIGHT can exceed the IK ceiling on the stack")
        if self.carry_height is not None and self.carry_height > CARRY_MAX:
            raise ValueError(f"carry_height above {CARRY_MAX} m is at the arm's top-down reach ceiling (~0.55)")

    def above(self, z):
        """Hover / retreat tip height over a target at height z."""
        return z + self.hover_height


EXPERT_PROFILES = {
    # the v2 demos / DAgger iteration-1 expert: exactly the constants above
    "nominal": ExpertProfile("nominal"),
    # quick and low: faster transits, short (6 cm) faster descents. Transit tip speed is capped by
    # the interp stream (teleop.SPEED_MARGIN x interpolation.MAX_POS_SPEED, ~0.39 m/s).
    "fast": ExpertProfile("fast", transit_vel=0.4, transit_acc=0.6, v_approach=0.08, v_lift=0.15,
                          hover_height=0.06),
    # nominal speeds with another planner (identical paths in this scene, see notes/multi_expert.md 1b)
    "nominal_rrtstar": ExpertProfile("nominal_rrtstar", transit="rrtstar"),
    # carry_height=0.52 tried 2026-11-20: clears the wall but the carried cube then hits the 20/21 cm posts
    # (padded tops 0.525 / 0.535): STOMP passed 3/30 layouts vs 17/30 without it (notes/multi_expert.md 3)
    "nominal_stomp": ExpertProfile("nominal_stomp", transit="stomp"),
    # the cluttered-station pool (notes/multi_expert.md 3): lazy roadmap / cost-aware bidirectional RRT
    "nominal_lazyprmstar": ExpertProfile("nominal_lazyprmstar", transit="lazyprmstar"),
    "nominal_bitrrt": ExpertProfile("nominal_bitrrt", transit="bitrrt"),
    "nominal_chomp": ExpertProfile("nominal_chomp", transit="chomp"),
}
DEFAULT_EXPERT = EXPERT_PROFILES["nominal"]


class OracleFailure(RuntimeError):
    pass


def canonical_grasp_yaw(cube_R, reference_yaw):
    """Grasp yaw aligned with the cube's faces (4-fold symmetric) closest to reference_yaw."""
    return reference_yaw + rot.wrap_to_quarter_turn(rot.yaw_of(cube_R) - reference_yaw)


def pick_poses(cube_pos, cube_R, reference_yaw, hover_height=task.HOVER_HEIGHT):
    """(hover, grasp) tip poses for a top-down grasp of a cube, faces aligned, yaw nearest
    reference_yaw (the current wrist yaw); hover hover_height above the grasp."""
    grasp = rot.pose_matrix(cube_pos, rot.top_down_grasp(canonical_grasp_yaw(cube_R, reference_yaw)))
    hover = grasp.copy()
    hover[2, 3] += hover_height
    return hover, grasp


def place_pose(ee, carried_pos, carried_R, base_pos, base_R, level):
    """Tip pose that releases the carried cube centered on the cube below (base_*), faces aligned
    with it, PLACE_CLEARANCE above resting contact at stack `level` (1 = on the base)."""
    # Carried cube's pose relative to the tip, measured now (it may have settled in the grip).
    T_tip_cube = np.linalg.inv(ee) @ rot.pose_matrix(carried_pos, carried_R)
    # Desired carried-cube pose: faces aligned with the cube below (the aligned yaw nearest the
    # carried cube's current yaw -> smallest wrist turn).
    cube_yaw_goal = canonical_grasp_yaw(base_R, rot.yaw_of(carried_R))
    R_cube_goal = rot.rot_z(cube_yaw_goal - rot.yaw_of(carried_R)) @ carried_R
    target_center_z = task.CUBE_REST_Z + level * task.CUBE_SIZE
    T_cube_goal = rot.pose_matrix([base_pos[0], base_pos[1], target_center_z + task.PLACE_CLEARANCE], R_cube_goal)
    T_place = T_cube_goal @ np.linalg.inv(T_tip_cube)
    T_place[:3, :3] = rot.top_down_grasp(rot.yaw_of(T_place[:3, :3]))  # keep the tip exactly vertical
    return T_place


class ScriptedStackOracle:
    def __init__(self, sim, env, motion, gripper, scene=None, transit="lin", dwell=True, expert=None):
        """gripper: an EEExecutor (only its set_width is used - force-limited GripperCommand).
        scene: a scene_sensing.SceneManager (sensor-built octomap) or scene_gt.GTScene.
        transit: "lin" (rise / over / down, all Pilz LIN) or "ompl" (one OMPL move; needs a
        scene to plan against).
        dwell=False (collect --no-dwell): no still pauses the policy would have to learn to leave -
        the gripper counts as stopped after one still tick instead of GRIPPER_SETTLE, and the
        grasp gate reads the cube right after the test lift instead of TEST_LIFT_DWELL later.
        Those pauses were the demos' only static ticks besides the final hold (~9 x 0.3 s per
        episode, 7.5% of all ticks).
        expert: an ExpertProfile (collect --expert): speeds, hover height and the transit planner;
        None = nominal, the v2 demos' expert. A non-nominal expert needs transit='ompl'."""
        if transit not in ("lin", "ompl"):
            raise ValueError(f"transit must be 'lin' or 'ompl', not {transit!r}")
        if transit == "ompl" and scene is None:
            raise ValueError("transit='ompl' needs a collision scene (scene_gt.GTScene)")
        if expert is not None and expert != DEFAULT_EXPERT and transit != "ompl":
            raise ValueError("a non-nominal expert needs transit='ompl'")
        self.expert = expert or DEFAULT_EXPERT
        self.profile = None
        if transit == "ompl":
            from stack_bc.motion import TRANSIT_PROFILES   # lazy: keeps oracle importable without moveit
            self.profile = TRANSIT_PROFILES[self.expert.transit]
        self.sim, self.env, self.motion, self.gripper = sim, env, motion, gripper
        self.scene = scene
        self.transit = transit
        self.dwell = dwell
        self.phase = "start"
        self.cmd = None       # last commanded tip pose (4x4 world)
        self.grasps = []
        # obstacle padding of the grasp / place contact blocks (descend, close / open, lift / retreat);
        # None = clutter.PLAN_PADDING as every other move. DAgger's RecoveryExpert sets it
        # (clutter.DESCENT_PADDING, dagger --descent-padding); collection leaves it None.
        self.descent_padding = None

    def run(self, order, target_xy=None):
        """Stack cubes in `order` (base first). target_xy (marker world): first move the base cube
        onto the stack-location marker, then stack on it. Raises OracleFailure; sets phase
        'done' on success."""
        self.cmd = self.env.snapshot().ee.copy()
        if target_xy is not None:
            self._pick_with_retries(order[0])
            self._place(order[0], None, level=0, target_xy=target_xy)
        for k in range(1, len(order)):
            src, dst = order[k], order[k - 1]
            self._pick_with_retries(src)
            self._place(src, dst, level=k)
        self.phase = "done"

    def _pick_with_retries(self, src):
        for attempt in range(MAX_GRASP_ATTEMPTS):
            if self._pick(src):
                return
        raise OracleFailure(f"grasp of cube {src} failed {MAX_GRASP_ATTEMPTS}x")

    # ---- primitives --------------------------------------------------------------------------

    def _move(self, T_goal, speed, label):
        dist = np.linalg.norm(T_goal[:3, 3] - self.cmd[:3, 3])
        if dist < MIN_MOVE and rot.angle_between(T_goal[:3, :3], self.cmd[:3, :3]) < 1e-3:
            return
        self._refresh_scene()
        self.motion.lin(T_goal, speed, label=f"{self.phase}/{label}")
        self.cmd = T_goal.copy()

    def _refresh_scene(self):
        if self.scene is not None:
            self.scene.refresh()

    def _transit(self, T_goal, via_z, contact_rise=False):
        """Rise to via_z, move horizontally (rotating) to above the goal, descend to the goal.
        contact_rise: the vertical rise starts in contact (carried cube still overlapping the
        voxels of the spot it was lifted from), so plan it with octomap contact allowed.
        transit="ompl": one OMPL move to T_goal instead (via_z / contact_rise unused - the GT
        world has the held cube attached, not left behind as voxels)."""
        if self.transit == "ompl":
            self._refresh_scene()
            self.motion.ompl(T_goal, vel_scale=self.expert.transit_vel, acc_scale=self.expert.transit_acc,
                             label=f"{self.phase}/transit", profile=self.profile)
            self.cmd = T_goal.copy()
            return
        up = self.cmd.copy()
        up[2, 3] = max(via_z, self.cmd[2, 3])
        with self._contact() if contact_rise else nullcontext():
            self._move(up, V_LIFT, "rise")
        over = T_goal.copy()
        over[2, 3] = up[2, 3]
        self._move(over, V_FREE, "over")
        self._move(T_goal, V_FREE, "down")

    def _contact(self):
        """Grasp/place segments: the octomap holds the target cube / stack itself, so these short
        vertical moves may touch it. Transits outside this block stay fully collision-checked."""
        return self.scene.contact() if self.scene is not None else nullcontext()

    def _padding(self, pad):
        """Obstacle padding `pad` for the block (GT scene with obstacles only; None = unchanged)."""
        world = getattr(self.scene, "world", None)
        if pad is None or world is None or not hasattr(world, "padding"):
            return nullcontext()
        return world.padding(pad)

    def _set_gripper(self, width):
        """Command a width and wait (sim time) until the measured gap stops moving. dwell=False:
        one still tick suffices, but only once the gap has visibly moved (or is at the target) -
        with a single tick, a gripper slow to start would otherwise read as already stopped."""
        start = self.env.snapshot().width
        self.gripper.set_width(width)
        history, t_end = [], self.sim.now() + GRIPPER_TIMEOUT
        n_settle = int(round((GRIPPER_SETTLE if self.dwell else GRIPPER_SETTLE_NO_DWELL) / 0.1))
        while self.sim.now() < t_end:
            self.sim.sleep(0.1)
            history.append(self.env.snapshot().width)
            moved = abs(history[-1] - start) >= GRIPPER_MOVED or abs(history[-1] - width) < GRIPPER_MOVED
            if len(history) > n_settle and np.all(np.abs(np.diff(history[-n_settle - 1:])) < 0.0005) \
                    and (self.dwell or moved):
                break
        return self.env.snapshot()

    # ---- pick / place ------------------------------------------------------------------------

    def _pick(self, src):
        self.phase = f"pick{src}"
        snap = self.env.snapshot()
        e = self.expert
        z = snap.cube_pos[src][2]
        hover, grasp = pick_poses(snap.cube_pos[src], snap.cube_rot[src], rot.yaw_of(self.cmd[:3, :3]),
                                  e.above(z) - z)
        self._transit(hover, hover[2, 3])

        with self._contact(), self._padding(self.descent_padding):
            cube_p = self.env.snapshot().cube_pos[src]  # re-read: anything nudged during the approach
            self._move(rot.pose_matrix(cube_p, grasp[:3, :3]), e.v_approach, "descend")
            held_width = self._set_gripper(WIDTH_CLOSED).width

            before = self.env.snapshot()
            test = self.cmd.copy()
            test[2, 3] += TEST_LIFT
            self._move(test, e.v_lift, "test_lift")
            if self.dwell:
                self.sim.sleep(TEST_LIFT_DWELL)
            after = self.env.snapshot()
            # Compare the cube's rise to the TIP's actual rise, not the commanded TEST_LIFT: closing
            # the fingers pushes the tip up a few mm (seen: 4 mm), so the tip itself only rises ~12 mm
            # of the commanded 15 and a held cube follows it almost exactly.
            tip_rise = after.ee[2, 3] - before.ee[2, 3]
            lifted = after.cube_pos[src][2] - before.cube_pos[src][2]
            ok = (GRASP_WIDTH_RANGE[0] <= held_width <= GRASP_WIDTH_RANGE[1]) and \
                lifted > max(0.005, 0.7 * tip_rise)
            self.grasps.append(dict(cube=src, width=held_width, lifted=lifted, tip_rise=tip_rise, ok=ok))
            if not ok:
                self._set_gripper(WIDTH_OPEN)
                back = self.cmd.copy()
                back[2, 3] = e.above(self.env.snapshot().cube_pos[src][2])
                self._move(back, e.v_lift, "back_off")
        if ok and self.scene is not None:
            # Nominal grasp (tip at the cube center, faces aligned with the grasp yaw), not the
            # simulator's cube pose: this is what the robot itself knows about what it holds.
            self.scene.attach_cube(np.eye(4))
        return ok

    def _place(self, src, dst, level, target_xy=None):
        """Place the carried cube src on cube dst at stack `level`, or (target_xy, level 0) on the
        stack-location marker - a circle, so the cube keeps its own yaw (no wrist turn)."""
        snap = self.env.snapshot()
        if target_xy is None:
            self.phase = f"place{src}->{dst}"
            base_p, base_R = snap.cube_pos[dst], snap.cube_rot[dst]
        else:
            self.phase = f"place{src}->marker"
            base_p, base_R = np.asarray(target_xy, dtype=float), snap.cube_rot[src]
        e = self.expert
        T_place = place_pose(snap.ee, snap.cube_pos[src], snap.cube_rot[src], base_p, base_R, level)
        hover = T_place.copy()
        hover[2, 3] = e.above(T_place[2, 3])
        if self.transit == "ompl" and e.carry_height is not None:
            # carry_height: rise straight up, transit at that height, down to the usual hover
            z_c = max(e.carry_height, hover[2, 3])
            rise = self.cmd.copy()
            rise[2, 3] = max(z_c, rise[2, 3])
            with self._contact():
                self._move(rise, e.v_lift, "carry_rise")
            high = hover.copy()
            high[2, 3] = z_c
            self._transit(high, z_c)
            self._move(hover, e.v_lift, "carry_down")
        else:
            # Carry at max(pick hover, place hover): cmd is at the test-lift height (grasp + TEST_LIFT).
            via_z = max(hover[2, 3], e.above(self.cmd[2, 3] - TEST_LIFT))
            self._transit(hover, via_z, contact_rise=True)

        with self._contact(), self._padding(self.descent_padding):
            self._move(T_place, e.v_approach, "descend")
            self._set_gripper(WIDTH_OPEN)
            if self.scene is not None:
                self.scene.detach_cube()
            up = self.cmd.copy()
            up[2, 3] = e.above(up[2, 3])
            self._move(up, e.v_lift, "retreat")
