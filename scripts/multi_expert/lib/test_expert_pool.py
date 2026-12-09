"""Offline test of stack_bc.expert_pool (notes/multi_expert.md, step 2a). No sim: ExpertPool.choose
runs unchanged on recorded demo states, with planner_backend.OfflinePlanner behind small adapters
for the live MoveItMotion / GTScene / StreamedMotion it normally uses.

  python3 test_expert_pool.py ~/data/stack_bc/expert_300_station_v2.zarr [--states 40] [--seed 0]

Checks:
  1. selection logic (pure): fixed, random (seeded, reproducible), min_cost with hysteresis,
     infinite costs, segments without a sub-goal
  2. on sampled states (pick: hand open; place: cube lifted; also a "lift first" state): every
     expert's segment plans (finite cost), fast is cheaper than nominal, p_fail shifts the choice,
     and segment_targets reproduces test_expert_profiles.segment_targets (the offline style check)
"""
import argparse
import contextlib
import os
import sys

import numpy as np

from stack_bc.bad_state import GateConfig, analyze
from stack_bc.expert import plan_steps
from stack_bc.expert_pool import ExpertPool, segment_targets, subgoal
from stack_bc.motion import PlanningFailure
from stack_bc.oracle import EXPERT_PROFILES
from stack_bc.planner_backend import OfflinePlanner
from stack_bc.states import dataset_model, episode_slices
from stack_bc.teleop import StreamedMotion
from dagger_gate import episode_snaps, open_dataset
import test_expert_profiles as tep


class Motion:
    """MoveItMotion's plan_ompl / plan_lin on an OfflinePlanner."""
    def __init__(self, planner):
        self.planner, self.scene_monitor = planner, planner.psm

    def plan_ompl(self, T, q, vel_scale=0.2, acc_scale=0.3, label="ompl", profile=None):
        plan = self.planner.ompl(q, T, vel_scale, acc_scale, profile=profile)
        if plan is None:
            raise PlanningFailure(label)
        return plan.times, plan.q

    def plan_lin(self, T, speed, q, acc_scale=0.3, label="lin"):
        plan = self.planner.lin(q, T, speed, acc_scale)
        if plan is None:
            raise PlanningFailure(label)
        return plan.times, plan.q


class Scene:
    """GTScene's interface on the planner's GTWorld, set from a snapshot."""
    def __init__(self, world):
        self.world, self.snap = world, None

    def refresh(self):
        pass

    def attach_cube(self, T=None):
        g = analyze(self.snap).grasped
        self.world.set(self.snap.cube_pos, self.snap.cube_rot, g, np.eye(4))

    def detach_cube(self):
        self.world.set(self.snap.cube_pos, self.snap.cube_rot, None, None)

    @contextlib.contextmanager
    def contact(self):
        self.world.allow_contact(True)
        try:
            yield
        finally:
            self.world.allow_contact(False)


class Env:
    def __init__(self, kin):
        self.kin = kin


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    return bool(cond)


def test_selection():
    print("1. selection logic")
    ok = True
    p = ExpertPool.__new__(ExpertPool)
    p.names, p.switch_margin, p.prev = ["nominal", "fast"], 0.1, None
    p.mode, p.fixed = "fixed", "nominal"
    ok &= check(p._select({"nominal": 9, "fast": 1}, False) == "nominal", "fixed:nominal ignores costs")
    p.mode = "random"
    picks = []
    for seed in (0, 0, 1):
        p.rng = np.random.default_rng(seed)
        picks.append([p._select({}, False) for _ in range(20)])
    ok &= check(picks[0] == picks[1] and set(picks[0]) == {"nominal", "fast"}, "random: seeded, uses both")
    p.mode = "min_cost"
    ok &= check(p._select({"nominal": 4.0, "fast": 2.0}, False) == "fast", "min_cost picks the cheapest first")
    p.prev = "nominal"
    ok &= check(p._select({"nominal": 4.0, "fast": 3.7}, False) == "nominal", "hysteresis keeps prev within 10%")
    ok &= check(p._select({"nominal": 4.0, "fast": 3.5}, False) == "fast", "switches when >10% cheaper")
    ok &= check(p._select({"nominal": np.inf, "fast": 3.0}, False) == "fast", "prev unplannable -> switch")
    ok &= check(p._select({"nominal": np.inf, "fast": np.inf}, False) == "nominal", "nothing plans -> keep prev")
    ok &= check(p._select({"nominal": 0.0, "fast": 0.0}, True) == "nominal", "no sub-goal -> keep prev")
    p.prev = None
    ok &= check(p._select({"nominal": np.inf, "fast": np.inf}, False) == "nominal", "nothing plans, no prev -> first")
    return ok


def sample(root, decoder, n, rng):
    """States whose next segment is a pick (hand open), a place (lifted cube) or lift-then-place."""
    slices = episode_slices(root)
    out, tries, kinds = [], 0, {"pick": 0, "place": 0, "lift+place": 0}
    while len(out) < n and tries < 100 * n:
        tries += 1
        sl = slices[rng.integers(len(slices))]
        k = int(rng.integers(sl.start, sl.stop))
        snap = episode_snaps(root, decoder, slice(k, k + 1))[0][0]
        s = analyze(snap)
        steps = plan_steps(snap, state=s)
        _, step = subgoal(steps)
        if step is None or step[0] == "put_down":
            continue
        kind = "lift+place" if steps[0][0] == "lift" else step[0]
        if kind == "pick" and s.grasped is not None:
            continue
        if kinds[kind] >= max(3, n // 2):
            continue
        hover = segment_targets(snap, steps, EXPERT_PROFILES["nominal"], s.marker_xy)
        hover = [T for m, T in hover if m == "transit"][0]
        if np.linalg.norm(hover[:3, 3] - snap.ee[:3, 3]) < 0.03:
            continue
        kinds[kind] += 1
        out.append((snap, s, steps, kind))
    return out, kinds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zarr")
    ap.add_argument("--states", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ok = test_selection()

    root, decoder = open_dataset(args.zarr)
    _, urdf = dataset_model(root)
    planner = OfflinePlanner(urdf)
    scene = Scene(planner.world)
    teleop = StreamedMotion(None, Env(decoder.kin), Motion(planner), None)
    states, kinds = sample(root, decoder, args.states, np.random.default_rng(args.seed))
    print(f"\n2. scoring on {len(states)} demo states {kinds}")

    def pool(select, p_fail=None):
        return ExpertPool(["nominal", "fast"], select, Motion(planner), teleop, Env(decoder.kin), scene,
                          p_fail=p_fail, fail_cost=30.0)
    pools = {"min_cost": pool("min_cost"), "fixed": pool("fixed:nominal"),
             "pfail": pool("min_cost", {"fast": {"place": 0.5}})}
    cfg = GateConfig()
    finite, cheaper, ratios, walls, pf_switch, pf_n, same_targets = 0, 0, [], [], 0, 0, 0
    skipped = 0
    for snap, s, steps, kind in states:
        scene.snap = snap
        scene.detach_cube()
        if planner.colliding(snap.q_arm):
            skipped += 1
            continue
        for p in pools.values():
            p.prev = None
        c = pools["min_cost"].choose(snap, s.marker_xy, cfg)
        cf = pools["fixed"].choose(snap, s.marker_xy, cfg)
        cp = pools["pfail"].choose(snap, s.marker_xy, cfg)
        walls.append(c.score_wall)
        fin = all(np.isfinite(v) for v in c.costs.values())
        finite += fin
        if fin:
            cheaper += c.costs["fast"] < c.costs["nominal"]
            ratios.append(c.costs["fast"] / c.costs["nominal"])
        if kind != "pick" and fin:
            pf_n += 1
            pf_switch += cp.name == "nominal"
        if cf.name != "nominal":
            ok = False
            print(f"  FAIL fixed:nominal chose {cf.name}")
        if kind != "lift+place":         # test_expert_profiles has no leading lift
            goal = tep.subgoal(snap)
            if goal is not None:
                a = [T for _, T in segment_targets(snap, steps, EXPERT_PROFILES["fast"], s.marker_xy)]
                b = [T for _, T in tep.segment_targets(snap, goal, EXPERT_PROFILES["fast"])]
                same_targets += len(a) == len(b) and all(np.allclose(x, y, atol=1e-6) for x, y in zip(a, b))
    n = len(states) - skipped
    n_cmp = sum(1 for *_, k in states if k != "lift+place") - skipped
    ok &= check(finite >= 0.95 * n, f"all experts plan: {finite}/{n} states ({skipped} start states in collision skipped)")
    ok &= check(cheaper == finite, f"fast cheaper than nominal on {cheaper}/{finite} (cost ratio median "
                                   f"{np.median(ratios):.2f}, range {min(ratios):.2f}-{max(ratios):.2f})")
    ok &= check(pf_switch == pf_n, f"p_fail(fast, place)=0.5 x 30 s -> nominal on {pf_switch}/{pf_n} place states")
    ok &= check(same_targets >= 0.95 * max(n_cmp, 1),
                f"segment_targets == test_expert_profiles' on {same_targets}/{n_cmp} pick/place states")
    print(f"  scoring wall time per takeover: median {np.median(walls) * 1000:.0f} ms, max {max(walls) * 1000:.0f} ms")
    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    good = main()
    sys.stdout.flush()
    os._exit(0 if good else 1)      # skip interpreter teardown: MoveItCpp's destructor segfaults at exit
