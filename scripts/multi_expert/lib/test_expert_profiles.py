"""Offline check of the experts (oracle.EXPERT_PROFILES, notes/multi_expert.md, step 1b). No sim:
planner_backend.OfflinePlanner against the ground-truth world of recorded demo states.

  python3 test_expert_profiles.py ~/data/stack_bc/expert_300_station_v2.zarr [--states 50] [--seed 0]
      [--experts nominal,fast]

Samples demo states whose expert step is a transit (plan_steps -> "pick" with the hand open, or
"place" with a lifted cube) and plans the whole sub-goal segment from the recorded joints, the way
oracle._pick / _place would with each expert:
  pick:  transit to the expert's hover -> LIN descend to the grasp (v_approach) -> LIN test lift
  place: transit to the expert's hover over the place pose -> LIN descend (v_approach) -> LIN retreat
Each move's duration is the streamed one (teleop.StreamedMotion.waypoints: slowed to the interp
speed caps). The first expert is also re-planned once as the within-expert noise floor (OMPL is
random). Prints per expert: segment success, streamed segment / transit / descent durations, tip
path length; and per pair the mean tip distance between the segments' tip paths, resampled by
arc length. Gripper close / open time (same for every expert) is not included.
"""
import argparse
import itertools
import os
import sys

import numpy as np

from stack_bc import rotations as rot
from stack_bc import task
from stack_bc.bad_state import analyze
from stack_bc.expert import plan_steps
from stack_bc.interpolation import MAX_POS_SPEED, MAX_ROT_SPEED
from stack_bc.motion import TRANSIT_PROFILES
from stack_bc.oracle import EXPERT_PROFILES, TEST_LIFT, pick_poses, place_pose
from stack_bc.planner_backend import OfflinePlanner
from stack_bc.states import episode_slices
from stack_bc.teleop import SPEED_MARGIN
from dagger_gate import open_dataset, episode_snaps
from stack_bc.states import dataset_model

DT = 0.1
N_RESAMPLE = 60
MIN_GOAL_DIST = 0.03     # m: skip states already at the transit goal


def subgoal(snap):
    """('pick', src, None) / ('place', g, (dst, level, marker_xy)) of the oracle's next transit, or None."""
    s = analyze(snap)
    steps = plan_steps(snap, state=s)
    if not steps:
        return None
    step = steps[0]
    if step[0] == "pick" and s.grasped is None:
        return "pick", step[1], None
    if step[0] == "place" and s.grasped is not None and s.lifted:
        _, g, dst, level = step
        return "place", g, (dst, level, s.marker_xy)
    return None


def segment_targets(snap, goal, expert):
    """[(kind, T)] of the segment's moves for an expert (its hover heights: ExpertProfile.above)."""
    kind, i, extra = goal
    if kind == "pick":
        z = snap.cube_pos[i][2]
        hover, grasp = pick_poses(snap.cube_pos[i], snap.cube_rot[i], rot.yaw_of(snap.ee[:3, :3]),
                                  expert.above(z) - z)
        lift = grasp.copy()
        lift[2, 3] += TEST_LIFT
        return [("transit", hover), ("descend", grasp), ("lift", lift)]
    dst, level, marker_xy = extra
    if dst is None:
        base_p, base_R = np.array([*marker_xy, 0.0]), snap.cube_rot[i]
    else:
        base_p, base_R = snap.cube_pos[dst], snap.cube_rot[dst]
    T_place = place_pose(snap.ee, snap.cube_pos[i], snap.cube_rot[i], base_p, base_R, level)
    hover = T_place.copy()
    hover[2, 3] = expert.above(T_place[2, 3])
    up = hover.copy()
    return [("transit", hover), ("descend", T_place), ("lift", up)]


def streamed(kin, plan):
    """(streamed duration s, tip path (M, 3)) of a joint plan, as teleop.StreamedMotion.waypoints
    samples and slows it."""
    def T_at(tau):
        return kin.fk_world(plan.q_at(tau))
    d = plan.duration
    n = max(1, int(np.ceil(d / DT - 1e-9)))
    Ts = [T_at(min(k * DT, d)) for k in range(n + 1)]
    v = max(np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(Ts, Ts[1:])) / DT
    w = max(rot.angle_between(a[:3, :3], b[:3, :3]) for a, b in zip(Ts, Ts[1:])) / DT
    scale = max(1.0, v / (SPEED_MARGIN * MAX_POS_SPEED), w / (SPEED_MARGIN * MAX_ROT_SPEED))
    return d * scale, np.array([T[:3, 3] for T in Ts])


def plan_segment(planner, kin, snap, goal, expert):
    """dict(durations per move kind, tip path) or None if any move fails."""
    q = snap.q_arm
    out, path = {}, []
    for kind, T in segment_targets(snap, goal, expert):
        if kind == "transit":
            planner.world.allow_contact(False)
            plan = planner.ompl(q, T, vel_scale=expert.transit_vel, acc_scale=expert.transit_acc,
                                profile=TRANSIT_PROFILES[expert.transit])
        else:
            planner.world.allow_contact(True)       # oracle._contact(): descents / lifts at the cube
            plan = planner.lin(q, T, expert.v_approach if kind == "descend" else expert.v_lift)
        if plan is None:
            planner.world.allow_contact(False)
            print(f"    {expert.name}: {goal[0]} segment failed at {kind} (target z {T[2, 3]:.3f} m)")
            return None
        dur, tips = streamed(kin, plan)
        out[kind] = dur
        path.append(tips)
        q = plan.q[-1]
    planner.world.allow_contact(False)
    out["path"] = np.concatenate(path)
    return out


def sample_states(root, decoder, n, rng):
    slices = episode_slices(root)
    out, tries = [], 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        sl = slices[rng.integers(len(slices))]
        k = int(rng.integers(sl.start, sl.stop))
        snap = episode_snaps(root, decoder, slice(k, k + 1))[0][0]
        goal = subgoal(snap)
        if goal is None:
            continue
        hover = segment_targets(snap, goal, EXPERT_PROFILES["nominal"])[0][1]
        if np.linalg.norm(hover[:3, 3] - snap.ee[:3, 3]) < MIN_GOAL_DIST:
            continue
        out.append((k, snap, goal))
    return out


def resample(path, n=N_RESAMPLE):
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    if s[-1] < 1e-9:
        return np.repeat(path[:1], n, axis=0)
    u = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(u, s, path[:, j]) for j in range(3)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zarr")
    ap.add_argument("--states", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--experts", default="nominal,fast")
    args = ap.parse_args()

    root, decoder = open_dataset(args.zarr)
    _, urdf = dataset_model(root)
    kin = decoder.kin
    states = sample_states(root, decoder, args.states, np.random.default_rng(args.seed))
    n_pick = sum(g[0] == "pick" for *_, g in states)
    print(f"{len(states)} transit states ({n_pick} pick, {len(states) - n_pick} place)")

    names = args.experts.split(",")
    runs = [(names[0], EXPERT_PROFILES[names[0]]), (names[0] + "#2", EXPERT_PROFILES[names[0]])]
    runs += [(n, EXPERT_PROFILES[n]) for n in names[1:]]
    planner = OfflinePlanner(urdf)
    res = {name: {} for name, _ in runs}
    skipped = 0
    for i, (k, snap, goal) in enumerate(states):
        held = goal[1] if goal[0] == "place" else None
        planner.world.set(snap.cube_pos, snap.cube_rot, held, np.eye(4) if held is not None else None)
        if planner.colliding(snap.q_arm):
            skipped += 1
            continue
        for name, expert in runs:
            seg = plan_segment(planner, kin, snap, goal, expert)
            if seg is not None:
                res[name][i] = seg
    n = len(states) - skipped
    print(f"{skipped} start states in collision (skipped)")

    med = lambda x: float(np.median(x)) if len(x) else float("nan")
    print(f"\n{'expert':<16}{'ok':>8}{'segment s':>11}{'transit s':>11}{'descend s':>11}{'lift s':>8}"
          f"{'tip path m':>12}   (streamed durations, medians)")
    for name, _ in runs:
        r = res[name].values()
        print(f"{name:<16}{len(res[name]):>4}/{n:<3}{med([s['transit'] + s['descend'] + s['lift'] for s in r]):>11.2f}"
              f"{med([s['transit'] for s in r]):>11.2f}{med([s['descend'] for s in r]):>11.2f}"
              f"{med([s['lift'] for s in r]):>8.2f}"
              f"{med([np.sum(np.linalg.norm(np.diff(s['path'], axis=0), axis=1)) for s in r]):>12.3f}")

    print("\npairwise: mean tip distance (m) of resampled segment paths | segment duration ratio b/a (medians)")
    for (a, _), (b, _) in itertools.combinations(runs, 2):
        common = sorted(set(res[a]) & set(res[b]))
        if not common:
            print(f"  {a:>15} vs {b:<15} n/a")
            continue
        d = [float(np.mean(np.linalg.norm(resample(res[a][i]["path"]) - resample(res[b][i]["path"]), axis=1)))
             for i in common]
        tot = lambda s: s["transit"] + s["descend"] + s["lift"]
        ratio = [tot(res[b][i]) / tot(res[a][i]) for i in common]
        print(f"  {a:>15} vs {b:<15} dist median {np.median(d):.4f} p90 {np.percentile(d, 90):.4f} | "
              f"duration x{np.median(ratio):.2f}  (n={len(common)})")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)      # skip interpreter teardown: MoveItCpp's destructor segfaults at exit
