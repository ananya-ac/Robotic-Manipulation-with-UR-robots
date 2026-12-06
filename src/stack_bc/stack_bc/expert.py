"""State-conditioned DAgger expert: the scripted oracle, started from wherever the policy left the task.

ScriptedStackOracle (oracle.py) runs one fixed sequence from a fresh layout. RecoveryExpert reuses
its primitives unchanged - the same pick / place geometry (pick_poses, place_pose), OMPL transits
against the ground-truth world (scene_gt.GTScene), Pilz LIN descents / lifts / retreats at the
same speeds, the same grasp gate and gripper timing (dwell off, as the v2 demos) - and streams them
through teleop.StreamedMotion (no noise) exactly like collect --exec interp, so a correction is
labelled with the demos' own action distribution. What it adds is the decision of WHAT to do
next, made from the current state alone (bad_state.analyze; a deterministic function of the
state, so the same state always gets the same label):

  plan_steps(snap) -> [step, ...]
    irrecoverable state            [("abort", why)]
    the tower is complete          [] (or ("release",) if the gripper still holds the top cube)
    holding a cube already resting on its stack spot
                                   [("release",)]                   - finish the place
    holding a cube badly (bad_state.grasp_quality outside the gate's grasp tolerances)
                                   [("lift",), ("put_down", spot), ("pick", g)]   - regrasp
    holding a cube                 [("lift",)?, ("place", g, dst, level)]
                                   dst = top of the stack (or the marker), lift only if it is still
                                   resting on something
    nothing held                   [("open",)?, ("pick", next_src)]
                                   next_src = the free upright cube nearest the marker (the demos'
                                   nearest_marker rule); the open / back-off only if the gripper
                                   is not open
  Any order the policy already started is accepted (a base it put on the marker, cubes it stacked),
  because the metric is any_order_success.

run_segment() executes the steps of ONE sub-goal: up to and including the next pick (grasp
verified by the test lift) or place (released and retreated), then returns so control goes back
to the policy at a state the demos cover densely. finish=True runs to the end of the task
instead (plan_steps re-evaluated after every primitive).

Precondition for a takeover (stack_bc.dagger): the executor and the interpolation controller
synced to the MEASURED pose, and StreamedMotion reset to hold it, so the first expert waypoint
starts where the arm is and every plan starts from the measured configuration.
"""

import numpy as np

from stack_bc import task
from stack_bc.bad_state import WIDTH_OPEN_MIN, GateConfig, analyze, grasp_quality
from stack_bc.gripper import WIDTH_OPEN
from stack_bc.oracle import TEST_LIFT, OracleFailure, ScriptedStackOracle


class ExpertAbort(RuntimeError):
    """The state is beyond what the expert can fix (TaskState.irrecoverable)."""


def bad_grasp(snap, i, cfg):
    off, depth, yaw, tilt = grasp_quality(snap, i)
    return off > cfg.grasp_offset_tol or depth > cfg.grasp_depth_tol or yaw > cfg.grasp_yaw_tol \
        or tilt > cfg.grasp_tilt_tol


def put_down_spot(snap, i, marker_xy):
    """Table xy to set cube i down for a regrasp: where it is if that is clear of the other cubes
    and the marker, else the nearest clear point of a grid over the spawn region."""
    others = [snap.cube_pos[j, :2] for j in range(task.N_CUBES) if j != i] + [np.asarray(marker_xy)]

    def clear(xy):
        return all(np.linalg.norm(xy - o) >= task.MIN_CUBE_SPACING for o in others)
    here = snap.cube_pos[i, :2]
    if clear(here) and task.SPAWN_X[0] <= here[0] <= task.SPAWN_X[1] and task.SPAWN_Y[0] <= here[1] <= task.SPAWN_Y[1]:
        return here.copy()
    xs, ys = np.meshgrid(np.linspace(*task.SPAWN_X, 12), np.linspace(*task.SPAWN_Y, 23))
    cand = [p for p in np.column_stack([xs.ravel(), ys.ravel()]) if clear(p)]
    if not cand:
        return None
    return min(cand, key=lambda p: np.linalg.norm(p - here))


def plan_steps(snap, marker_xy=None, cfg=None, state=None):
    """The expert's next steps from a state (module docstring). Pure: no sim, testable offline."""
    cfg = cfg or GateConfig()
    s = state or analyze(snap, marker_xy)
    if s.irrecoverable:
        return [("abort", s.irrecoverable)]
    g = s.grasped
    if g is not None and g in s.stack:
        return [("release",)]
    if g is None and len(s.stack) == task.N_CUBES:
        return []
    if g is not None:
        steps = [] if s.lifted else [("lift",)]
        if bad_grasp(snap, g, cfg):
            spot = put_down_spot(snap, g, s.marker_xy)
            if spot is None:
                return [("abort", "no_put_down_spot")]
            return steps + [("put_down", g, spot), ("pick", g)]
        level = len(s.stack)
        return steps + [("place", g, s.stack[-1] if level else None, level)]
    steps = [] if snap.width > WIDTH_OPEN_MIN else [("open",)]
    if s.next_src is None:
        return [("abort", "no_pickable_cube")]
    return steps + [("pick", s.next_src)]


class RecoveryExpert(ScriptedStackOracle):
    def __init__(self, sim, env, teleop, gripper, scene, marker_xy, cfg=None, expert=None):
        """teleop: teleop.StreamedMotion (noise off). gripper: the EEExecutor. scene: scene_gt.GTScene.
        cfg: the gate's GateConfig (its grasp tolerances decide a regrasp). expert: an
        oracle.ExpertProfile (speeds, hover height, transit planner; None = nominal)."""
        super().__init__(sim, env, teleop, gripper, scene, transit="ompl", dwell=False, expert=expert)
        self.marker_xy = np.asarray(marker_xy, dtype=float)
        self.cfg = cfg or GateConfig()
        self.steps_done = []

    def _sync_scene(self, snap):
        """GT world with the cube actually in the hand attached (or none)."""
        s = analyze(snap, self.marker_xy)
        if s.grasped is not None:
            self.scene.attach_cube()
        else:
            self.scene.detach_cube()
        return s

    def run_segment(self, finish=False, max_primitives=8):
        """Execute the steps up to the next sub-goal (or to the end with finish=True). Raises
        ExpertAbort, OracleFailure or motion.PlanningFailure."""
        snap = self.env.snapshot()
        self.cmd = snap.ee.copy()
        self.steps_done = []
        for _ in range(max_primitives):
            snap = self.env.snapshot()
            s = self._sync_scene(snap)
            steps = plan_steps(snap, self.marker_xy, self.cfg, s)
            if not steps:
                self.phase = "done"
                return
            for step in steps:
                self._run(step)
                self.steps_done.append(step[0])
                if step[0] in ("pick", "place", "release") and not finish:
                    return
            if not finish:
                return

    def _run(self, step):
        kind = step[0]
        if kind == "abort":
            raise ExpertAbort(step[1])
        if kind == "open":
            self.phase = "open"
            self._set_gripper(WIDTH_OPEN)
            self.scene.detach_cube()
            self._back_off()
        elif kind == "lift":
            self.phase = "lift"
            with self._contact(), self._padding(self.descent_padding):
                up = self.cmd.copy()
                up[2, 3] += TEST_LIFT
                self._move(up, self.expert.v_lift, "test_lift")
        elif kind == "release":
            self.phase = "release"
            with self._contact(), self._padding(self.descent_padding):
                self._set_gripper(WIDTH_OPEN)
                self.scene.detach_cube()
                up = self.cmd.copy()
                up[2, 3] = self.expert.above(up[2, 3])
                self._move(up, self.expert.v_lift, "retreat")
        elif kind == "pick":
            self._pick_with_retries(step[1])
        elif kind == "place":
            _, g, dst, level = step
            self._place(g, dst, level, target_xy=self.marker_xy if dst is None else None)
        elif kind == "put_down":
            _, g, spot = step
            self._place(g, None, 0, target_xy=spot)
            self.phase = f"put_down{g}"
        else:
            raise ValueError(f"unknown step {step}")

    def escape(self, T_up, padding=None):
        """The pool's back-off before a segment (expert_pool.Choice.pre_lift): a straight vertical LIN to
        T_up with cube contact allowed, planned with obstacle padding `padding` (None = the full one)."""
        self.cmd = self.env.snapshot().ee.copy()
        self.phase = "escape"
        with self._contact(), self._padding(padding):
            self._move(T_up, self.expert.v_lift, "escape")

    def _back_off(self):
        """Rise vertically to the expert's hover height above the nearest cube when the tip is down among
        the cubes."""
        snap = self.env.snapshot()
        tip = snap.ee[:3, 3]
        d = np.linalg.norm(snap.cube_pos[:, :2] - tip[:2], axis=1)
        near = d < 0.06
        if not near.any():
            return
        z = self.expert.above(float(np.max(snap.cube_pos[near, 2])))
        if tip[2] >= z - 0.01:
            return
        up = self.cmd.copy()
        up[2, 3] = z
        with self._contact():
            self._move(up, self.expert.v_lift, "back_off")


__all__ = ["RecoveryExpert", "ExpertAbort", "OracleFailure", "plan_steps", "put_down_spot", "bad_grasp"]
