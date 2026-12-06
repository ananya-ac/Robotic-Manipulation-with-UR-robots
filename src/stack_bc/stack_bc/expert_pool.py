"""Several DAgger experts, one chosen per takeover (notes/multi_expert.md, step 2).

Imitation from multiple oracles (Cheng, Kolobov & Agarwal 2020): at a takeover, the expert expected
to do best FROM THIS STATE labels it. Each expert k is an expert.RecoveryExpert with its own
oracle.ExpertProfile (speeds, hover height, transit planner); they share plan_steps, so they agree
on WHAT to do next and differ only in HOW.

Score of expert k at a takeover = the cost of its next sub-goal (the segment run_segment executes:
up to and including the next pick or place):

  C_k = streamed duration of the segment's arm moves, planned from the measured joints
        + fail_cost * p_fail[k][kind]

  * Moves, as oracle._pick / _place would make them with that expert (segment_targets): a test
    lift first if plan_steps asks for one, then pick: transit to the hover -> LIN descend -> LIN
    test lift; place / put_down: transit to the hover over the place pose -> LIN descend -> LIN
    retreat. Planned with the live MoveItMotion (plan_* only, never executed) against the GT
    scene, and timed as teleop.StreamedMotion.waypoints retimes them (slowed to the interpolator's
    speed caps). Gripper close / open time is the same for every expert and left out.
  * p_fail: per expert and sub-goal, e.g. from the experts' collection logs, expert-only runs or
    data/eval/test_clutter_planners.py (--p-fail JSON). Keys: the stage "pick1" / "place1" /
    "pick2" / ... (pick k = the k-th cube's pick, with k-1 cubes stacked; place k = onto stack
    level k-1), else the kind "pick" / "place". Missing entries count as 0. A move that does not
    plan makes C_k infinite.
  * Segments without a pick / place (a lone "release", or "open" before nothing) cost 0 for
    every expert; the previous expert is kept.

This is a one-sub-goal lookahead, not the full cost-to-go of Cheng et al.: control returns to the
policy after each sub-goal, and the next takeover is scored again.

Selection (--select):
  min_cost     argmin_k C_k, with hysteresis: the previous segment's expert is kept unless another
               is cheaper by more than switch_margin (fraction of the kept expert's cost) - limits
               switching modes along an episode
  min_cost_balanced
               min_cost without hysteresis, except that ties are shared: the cheapest expert labels
               the segment if every other expert is infeasible or costs more than 1 / (1 - switch_margin)
               times as much; otherwise (a tie: the costs are within switch_margin) the tied expert
               with the fewest labelled ticks so far IN THE RUN labels it (equal counts: the previous
               expert, else pool order). Counts = record_labels() of finished episodes (dagger.py,
               also seeded from a resumed dataset) + the planned duration x 10 Hz of this episode's
               choices so far. In clutter most takeover states are ties (notes/multi_expert.md 5),
               so both experts label about equally while real cost differences still decide.
               balance_by="stage" (dagger.py --balance-by stage) keeps the counts per stage key
               (pick1 .. place3), so the ties of EVERY stage are shared; with "run" (default) the run
               total balances while single stages can go almost all to one expert.
  random       uniform over the pool (seeded per episode) - the diversity-only control
  fixed:<name> always that expert - single-expert DAgger
All modes score every expert (the costs are recorded for analysis).

Recovery when no expert plans (first clutter DAgger run, notes/multi_expert.md 5):
  * descent_padding: the grasp / place contact moves (lin_approach and the lin_lift after it, or a
    leading test lift) are scored - and executed by the experts (oracle.descent_padding) - with this
    obstacle padding instead of clutter.PLAN_PADDING; transits keep the full padding.
  * back-off: if every expert is infeasible, a straight LIN lift by each of back_off (m) is tried
    (cube contact allowed; full padding, else clutter.ESCAPE_PADDING when the start is already inside
    the full padding) and every expert is re-scored from the lifted pose; the first lift after which
    one plans is kept (Choice.pre_lift; costs include the lift) and the chosen expert runs it first.
  * hand back: if still nothing plans, Choice.feasible is False and dagger.py gives control back to
    the policy (no labels for that takeover) instead of running an expert that cannot plan.
"""

import dataclasses
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np

from stack_bc import rotations as rot
from stack_bc.bad_state import analyze
from stack_bc.expert import RecoveryExpert, plan_steps
from stack_bc.motion import PlanningFailure, TRANSIT_PROFILES
from stack_bc.oracle import EXPERT_PROFILES, TEST_LIFT, pick_poses, place_pose

SELECT_MODES = ("min_cost", "min_cost_balanced", "random", "fixed")
LABEL_HZ = 10.0     # DAgger record rate: a segment of d s gives about d x 10 labelled ticks


def subgoal(steps):
    """(index into steps, step) of the segment's pick / place / put_down, or (None, None)."""
    for i, step in enumerate(steps):
        if step[0] in ("pick", "place", "put_down"):
            return i, step
    return None, None


def segment_targets(snap, steps, expert, marker_xy):
    """[(kind, T)] of the arm moves of the segment `steps` (plan_steps output) for an expert:
    kind "transit" (OMPL) or "lin_approach" / "lin_lift" / "lin_carry" (Pilz LIN at the expert's v_approach /
    v_lift). Empty if the segment has no pick / place."""
    i, step = subgoal(steps)
    if step is None:
        return []
    moves = []
    ee = snap.ee
    if any(s[0] == "lift" for s in steps[:i]):
        up = ee.copy()
        up[2, 3] += TEST_LIFT
        moves.append(("lin_lift", up))
        ee = up
    if step[0] == "pick":
        c = step[1]
        z = snap.cube_pos[c][2]
        hover, grasp = pick_poses(snap.cube_pos[c], snap.cube_rot[c], rot.yaw_of(ee[:3, :3]), expert.above(z) - z)
        lift = grasp.copy()
        lift[2, 3] += TEST_LIFT
        return moves + [("transit", hover), ("lin_approach", grasp), ("lin_lift", lift)]
    if step[0] == "place":
        _, g, dst, level = step
        base_p, base_R = ((np.asarray(marker_xy, dtype=float), snap.cube_rot[g]) if dst is None
                          else (snap.cube_pos[dst], snap.cube_rot[dst]))
    else:                                   # put_down: set the cube down at a table spot (level 0)
        _, g, spot = step
        level, base_p, base_R = 0, np.asarray(spot, dtype=float), snap.cube_rot[g]
    # A preceding lift moves hand and cube together, so the place pose (from the grasp) is unchanged.
    T_place = place_pose(snap.ee, snap.cube_pos[g], snap.cube_rot[g], base_p, base_R, level)
    hover = T_place.copy()
    hover[2, 3] = expert.above(T_place[2, 3])
    up = T_place.copy()
    up[2, 3] = expert.above(T_place[2, 3])
    carry = getattr(expert, "carry_height", None)
    if carry is not None:          # oracle._place: rise, transit high, down to the hover ("lin_carry": v_lift)
        z_c = max(carry, hover[2, 3])
        rise = ee.copy()
        rise[2, 3] = max(z_c, rise[2, 3])
        high = hover.copy()
        high[2, 3] = z_c
        return moves + [("lin_carry", rise), ("transit", high), ("lin_carry", hover), ("lin_approach", T_place),
                        ("lin_lift", up)]
    return moves + [("transit", hover), ("lin_approach", T_place), ("lin_lift", up)]


def streamed_duration(teleop, times, positions):
    """s the stream takes for a joint plan (teleop.StreamedMotion.waypoints' ticks)."""
    return len(teleop.waypoints(times, positions)) * teleop.dt


@dataclass
class Choice:
    name: str
    costs: dict                    # expert name -> C_k (inf = a move did not plan)
    kind: str                      # sub-goal kind scored ("pick" / "place" / "put_down" / "none")
    score_wall: float              # s wall spent scoring
    detail: dict = field(default_factory=dict)
    stage: str = None              # stage key ("pick1" .. "place3"; else the kind) - label bookkeeping
    feasible: bool = True          # False: no expert plans, even after a back-off (dagger.py hands back)
    pre_lift: tuple = None         # (T_up 4x4, obstacle padding or None): back-off lift to run first


STAGE_KEYS = ("pick1", "place1", "pick2", "place2", "pick3", "place3")
BALANCE_BY = ("run", "stage")


class ExpertPool:
    def __init__(self, names, select, motion, teleop, env, scene, p_fail=None, fail_cost=30.0,
                 switch_margin=0.1, balance_by="run", descent_padding=None, back_off=(0.05, 0.10)):
        """names: oracle.EXPERT_PROFILES keys. select: 'min_cost' | 'random' | 'fixed:<name>'.
        motion: the live MoveItMotion (plan_lin / plan_ompl, not executed). teleop: the
        StreamedMotion (its waypoints() retiming). scene: the scene_gt.GTScene the experts plan
        against. p_fail: {name: {"pick1": p, ..., "pick": p, "place": p}} (stage keys first, then
        kind; module docstring). fail_cost: s charged per expected failure. balance_by
        (min_cost_balanced): "run" shares ties by each expert's labels over the whole run, "stage"
        by its labels at the takeover's stage key, so every stage's ties are shared."""
        if balance_by not in BALANCE_BY:
            raise ValueError(f"balance_by must be one of {BALANCE_BY}, not {balance_by!r}")
        self.balance_by = balance_by
        self.cur_stage = None
        self.descent_padding = descent_padding    # module docstring "Recovery"; None = full padding
        self.back_off = tuple(back_off or ())      # lift heights (m) tried when no expert plans
        unknown = [n for n in names if n not in EXPERT_PROFILES]
        if unknown or not names:
            raise ValueError(f"unknown experts {unknown} (choose from {sorted(EXPERT_PROFILES)})")
        mode, _, fixed = select.partition(":")
        if mode not in SELECT_MODES or (mode == "fixed") != bool(fixed) or (fixed and fixed not in names):
            raise ValueError(f"--select must be min_cost, min_cost_balanced, random or fixed:<one of {names}>, "
                             f"not {select!r}")
        self.names, self.mode, self.fixed = list(names), mode, fixed
        self.profiles = {n: EXPERT_PROFILES[n] for n in self.names}
        self.motion, self.teleop, self.env, self.scene = motion, teleop, env, scene
        self.p_fail = p_fail or {}
        self.fail_cost, self.switch_margin = fail_cost, switch_margin
        self.prev = None
        self.rng = np.random.default_rng(0)
        self.labels = {}     # (expert, stage key) -> labelled ticks of finished episodes (min_cost_balanced)
        self.pending = {}    # (expert, stage key) -> this episode's choices: planned duration x LABEL_HZ

    def new_episode(self, seed):
        self.prev = None
        self.rng = np.random.default_rng(seed)
        self.pending = {}

    def record_labels(self, counts):
        """Add a finished episode's labelled ticks ({(expert, stage key): ticks}; a bare expert name
        counts as stage None) and drop its estimates."""
        for key, k in counts.items():
            key = key if isinstance(key, tuple) else (key, None)
            self.labels[key] = self.labels.get(key, 0) + int(k)
        self.pending = {}

    def label_totals(self):
        """{expert: labelled ticks} over all stages (finished episodes only)."""
        return {n: sum(v for (m, _), v in self.labels.items() if m == n) for n in self.names}

    def label_share(self, name):
        """The count min_cost_balanced compares: name's labels (+ this episode's estimates) over the run,
        or at the current takeover's stage (balance_by="stage")."""
        keep = (lambda st: st == self.cur_stage) if self.balance_by == "stage" else (lambda st: True)
        return sum(v for d in (self.labels, self.pending) for (m, st), v in d.items() if m == name and keep(st))

    def experts(self, sim, env, teleop, gripper, scene, marker_xy, gate_cfg):
        """{name: RecoveryExpert} for one episode."""
        experts = {n: RecoveryExpert(sim, env, teleop, gripper, scene, marker_xy, gate_cfg, expert=p)
                   for n, p in self.profiles.items()}
        for ex in experts.values():
            ex.descent_padding = self.descent_padding
        return experts

    def _padding(self, pad):
        world = getattr(self.scene, "world", None)
        if pad is None or world is None or not hasattr(world, "padding"):
            return nullcontext()
        return world.padding(pad)

    def _plan_cost(self, snap, steps, expert, marker_xy):
        q = snap.q_arm
        total, per_move = 0.0, []
        for kind, T in segment_targets(snap, steps, expert, marker_xy):
            try:
                if kind == "transit":
                    times, positions = self.motion.plan_ompl(
                        T, q, expert.transit_vel, expert.transit_acc, label="score/transit",
                        profile=TRANSIT_PROFILES[expert.transit])
                else:
                    speed = expert.v_approach if kind == "lin_approach" else expert.v_lift
                    # the contact moves near a cube / the stack: as executed (oracle.descent_padding)
                    pad = self.descent_padding if kind in ("lin_approach", "lin_lift") else None
                    with self.scene.contact(), self._padding(pad):
                        times, positions = self.motion.plan_lin(T, speed, q, label=f"score/{kind}")
            except PlanningFailure:
                return np.inf, per_move + [(kind, None)]
            d = streamed_duration(self.teleop, times, positions)
            per_move.append((kind, round(d, 2)))
            total += d
            q = np.asarray(positions[-1], dtype=float)
        return total, per_move

    def choose(self, snap, marker_xy, gate_cfg):
        """Score every expert from the current (measured) state and pick one (module docstring).
        Syncs the GT scene's held cube first, as RecoveryExpert.run_segment does."""
        t0 = time.time()
        s = analyze(snap, marker_xy)
        if s.grasped is not None:
            self.scene.attach_cube()
        else:
            self.scene.detach_cube()
        self.scene.refresh()
        steps = plan_steps(snap, marker_xy, gate_cfg, s)
        _, step = subgoal(steps)
        kind = step[0] if step is not None else "none"
        costs, detail, plan_s = {}, {}, {}
        fail_kind = "place" if kind == "put_down" else kind
        stage_key = (f"pick{len(s.stack) + 1}" if kind == "pick" else
                     f"place{step[3] + 1}" if kind == "place" else None)
        def score(snap_k, steps_k, extra_s=0.0, extra_move=None):
            """Score every expert from snap_k into costs / detail / plan_s; whether any plans."""
            for n, prof in self.profiles.items():
                c, moves = self._plan_cost(snap_k, steps_k, prof, marker_xy)
                c += extra_s
                costs[n] = c + self.fail_cost * self.failure_rate(n, stage_key, fail_kind)
                detail[n] = ([extra_move] if extra_move else []) + moves
                plan_s[n] = c
            return any(np.isfinite(v) for v in costs.values())

        pre_lift, feasible = None, True
        if step is None:
            costs = {n: 0.0 for n in self.profiles}
        elif not score(snap, steps):
            pre_lift = self._back_off_and_score(snap, marker_xy, gate_cfg, score)
            feasible = pre_lift is not None
        self.cur_stage = stage_key or kind
        name = self._select(costs, step is None)
        if step is not None and np.isfinite(plan_s.get(name, np.inf)):
            key = (name, self.cur_stage)
            self.pending[key] = self.pending.get(key, 0.0) + plan_s[name] * LABEL_HZ
        self.prev = name
        return Choice(name, costs, kind, time.time() - t0, detail, stage=self.cur_stage, feasible=feasible,
                      pre_lift=pre_lift)

    def _back_off_and_score(self, snap, marker_xy, gate_cfg, score):
        """Module docstring "Recovery": try each back-off lift; re-score every expert (via `score`, which
        fills the caller's costs) from the lifted pose. (T_up, padding) of the first lift after which an
        expert plans, else None (the caller's costs are left infeasible)."""
        from stack_bc import clutter
        v_lift = min(p.v_lift for p in self.profiles.values())
        for dz in self.back_off:
            T_up = snap.ee.copy()
            T_up[2, 3] += dz
            for pad in (None, clutter.ESCAPE_PADDING):     # full padding first; escape if the start is inside it
                try:
                    with self.scene.contact(), self._padding(pad):
                        times, positions = self.motion.plan_lin(T_up, v_lift, snap.q_arm, label="score/back_off")
                except PlanningFailure:
                    continue
                q_up = np.asarray(positions[-1], dtype=float)
                snap_up = dataclasses.replace(snap, q_arm=q_up, ee=self.env.kin.fk_world(q_up))
                s_up = analyze(snap_up, marker_xy)
                steps_up = plan_steps(snap_up, marker_xy, gate_cfg, s_up)
                d_up = streamed_duration(self.teleop, times, positions)
                if score(snap_up, steps_up, d_up, ("back_off", round(d_up, 2), dz, pad)):
                    return T_up, pad
                break       # the lift planned but nothing plans after it: try the next height
        return None

    def failure_rate(self, name, stage_key, kind):
        """p_fail of expert `name` at a stage key ("pick2", ...), falling back to the kind."""
        table = self.p_fail.get(name, {})
        if stage_key is not None and stage_key in table:
            return float(table[stage_key])
        return float(table.get(kind, 0.0))

    def _select(self, costs, no_subgoal):
        if self.mode == "fixed":
            return self.fixed
        if self.mode == "random":
            return self.names[int(self.rng.integers(len(self.names)))]
        best = min(self.names, key=lambda n: costs[n])
        if self.mode == "min_cost_balanced":
            if no_subgoal or not np.isfinite(costs[best]):
                return self.prev if self.prev is not None else self.names[0]
            tied = [n for n in self.names if np.isfinite(costs[n])
                    and costs[best] >= (1.0 - self.switch_margin) * costs[n]]
            # fewest labels; equal counts -> the previous expert, then pool order
            return min(tied, key=lambda n: (self.label_share(n), n != self.prev, self.names.index(n)))
        if self.prev is None:
            return best if np.isfinite(costs[best]) else self.names[0]
        if no_subgoal or not np.isfinite(costs[best]):
            return self.prev
        keep = costs[self.prev]
        if np.isfinite(keep) and costs[best] >= (1.0 - self.switch_margin) * keep:
            return self.prev
        return best


__all__ = ["ExpertPool", "Choice", "segment_targets", "streamed_duration", "subgoal", "SELECT_MODES"]
