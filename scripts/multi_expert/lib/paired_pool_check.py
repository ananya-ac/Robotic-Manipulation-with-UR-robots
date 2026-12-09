"""Paired offline feasibility / cost check of the clutter expert pool (STOMP + LazyPRM*) on recorded
demo states (notes/multi_expert.md 5). No sim.

For every episode of the two clutter demo sets and every one of its 6 stage segments (split by the
desired width, as expert_clutter_analysis.py), states at --fracs of the segment are scored by
expert_pool.ExpertPool.choose exactly as at a DAgger takeover: each expert plans its next sub-goal
(transit with retries / detours / path checks -> LIN descend -> LIN lift or retreat) with
planner_backend.OfflinePlanner against the GT world WITH the recorded obstacles (padded) and the held
cube. When exactly one expert fails, the failing expert is re-planned up to --retry more times, so a
"persistent" one-sided failure is not planner randomness.

  python paired_pool_check.py [--fracs 0.25,0.6] [--retry 2] [--episodes N] [--out ...json]
"""
import argparse
import dataclasses
import json
import os
import re
import sys
import time

import numpy as np

from stack_bc import clutter
from stack_bc import rotations as rot
from stack_bc.bad_state import GateConfig, analyze
from stack_bc.expert import plan_steps
from stack_bc.expert_pool import ExpertPool, subgoal
from stack_bc.planner_backend import OfflinePlanner
from stack_bc.states import dataset_model
from stack_bc.teleop import StreamedMotion
from dagger_gate import episode_snaps, open_dataset
from test_expert_pool import Env, Motion, Scene

SETS = {
    "stomp": os.environ.get("STOMP_DATASET", os.path.expanduser("~/data/stack_bc/clutter_200_stomp.zarr")),
    "lazyprmstar": os.environ.get("LAZY_DATASET", os.path.expanduser("~/data/stack_bc/clutter_200_lazyprmstar.zarr")),
}
POOL = ["nominal_stomp", "nominal_lazyprmstar"]
# per-stage failure rates from the collection logs (expert_clutter_analysis.py, 2026-12-04)
P_FAIL = {
    "nominal_stomp": {"pick1": 0.0, "place1": 0.0044, "pick2": 0.0, "place2": 0.0354, "pick3": 0.0, "place3": 0.0826},
    "nominal_lazyprmstar": {"pick1": 0.0, "place1": 0.0081, "pick2": 0.0163, "place2": 0.0539, "pick3": 0.0526,
                            "place3": 0.0741},
}


class ClutterScene(Scene):
    """test_expert_pool.Scene with the recorded obstacles and the held cube at its measured grasp."""
    def attach_cube(self, T=None):
        g = analyze(self.snap).grasped
        T_cube = rot.pose_matrix(self.snap.cube_pos[g], self.snap.cube_rot[g])
        self.world.set(self.snap.cube_pos, self.snap.cube_rot, g, np.linalg.inv(self.snap.ee) @ T_cube,
                       obstacles=self.snap.obstacles)

    def detach_cube(self):
        self.world.set(self.snap.cube_pos, self.snap.cube_rot, None, None, obstacles=self.snap.obstacles)


def obstacle_poses(model, qpos):
    """{name: 4x4 or None (parked)} from a recorded qpos (the live Snapshot.obstacles format)."""
    out = {}
    for name in clutter.OBSTACLES:
        adr = model.jnt_qposadr[model.body(name).jntadr[0]]
        p = qpos[adr:adr + 3]
        if clutter.is_parked(p):
            out[name] = None
            continue
        w, x, y, z = qpos[adr + 3:adr + 7]
        out[name] = rot.pose_matrix(p, rot.quat_to_matrix([x, y, z, w]))
    return out


def segment_bounds(dw):
    thr = 0.5 * (dw.max() + dw.min())
    ch = np.flatnonzero(np.diff((dw < thr).astype(int))) + 1
    if len(ch) < 6:
        return None
    b = [0, *ch[:6]]
    return [(b[i], b[i + 1]) for i in range(6)]


def first_verdicts(gate_txt):
    """{episode: (tick, reason)} of the first gate verdict per episode in a run's gate.txt (none = clean)."""
    out = {}
    pat = re.compile(r"^ep\s+(\d+) .*first: tick (\d+) t [\d.]+s (\w+):(\w+)")
    for line in open(gate_txt, errors="replace"):
        m = pat.match(line)
        if m:
            out[int(m.group(1))] = (int(m.group(2)), m.group(4))
    return out


def score_state(planner, scene, pool, cfg, snap, marker_xy, retry, row):
    """Score one state with the pool (as a takeover would) into row; returns row."""
    scene.snap = snap
    st = analyze(snap, marker_xy)
    if st.grasped is not None:
        scene.attach_cube()
    else:
        scene.detach_cube()
    if planner.colliding(snap.q_arm):
        row["skip"] = "start in collision (padded)"
        return row
    pool.prev = None
    c = pool.choose(snap, marker_xy, cfg)
    row.update(kind=c.kind, costs={n: float(v) for n, v in c.costs.items()},
               detail={n: [list(m) for m in d] for n, d in c.detail.items()}, wall=c.score_wall)
    st = analyze(snap, marker_xy)
    _, step = subgoal(plan_steps(snap, marker_xy, cfg, st))
    row["stage"] = (f"pick{len(st.stack) + 1}" if c.kind == "pick" else
                    f"place{step[3] + 1}" if c.kind == "place" else c.kind)
    fin = {n: bool(np.isfinite(v)) for n, v in c.costs.items()}
    if sum(fin.values()) == 1:
        bad = [n for n, ok in fin.items() if not ok][0]
        rec = 0
        for _ in range(retry):
            cc, _ = pool._plan_cost(snap, plan_steps(snap, marker_xy, cfg, st), pool.profiles[bad], marker_xy)
            rec += bool(np.isfinite(cc))
        row["retry"] = {"expert": bad, "recovered": rec, "of": retry}
    return row


def main_cval(args):
    """Policy states from the clutter val rollouts: every --stride ticks up to the first gate verdict, plus
    the verdict tick itself (where DAgger would take over). Obstacles from each tick's own qpos."""
    planner, rows, t0 = None, [], time.time()
    cfg = GateConfig()
    for run in args.cval.split(","):
        for sub in ("stomp", "lazy"):
            d = os.path.join(os.environ.get("EVAL_DIR", os.path.expanduser("~/data/eval")), run, sub)
            root, decoder = open_dataset(os.path.join(d, "rollouts.zarr"))
            model, urdf = dataset_model(root)
            if planner is None:
                planner = OfflinePlanner(urdf)
                scene = ClutterScene(planner.world)
                motion = Motion(planner)
                teleop = StreamedMotion(None, Env(decoder.kin), motion, None)
                pool = ExpertPool(POOL, "min_cost", motion, teleop, Env(decoder.kin), scene, p_fail=None)
            verdicts = first_verdicts(os.path.join(d, "gate.txt"))
            ends = np.asarray(root["meta/episode_ends"])
            starts = np.r_[0, ends[:-1]]
            targets = np.asarray(root["meta/episode_target"])
            succ = np.asarray(root["meta/episode_success"])
            for e in range(len(ends)):
                s0, s1 = int(starts[e]), int(ends[e])
                v = verdicts.get(e)
                last = s0 + v[0] if v else s1 - 1
                ticks = sorted(set(range(s0, last, args.stride)) | ({last} if v else set()))
                snaps, _ = episode_snaps(root, decoder, np.array(ticks))
                qp = np.asarray(root["data/qpos"].get_orthogonal_selection(np.array(ticks)))
                for k, snap, q in zip(ticks, snaps, qp):
                    snap = dataclasses.replace(snap, obstacles=obstacle_poses(model, q))
                    row = dict(set=f"{run}/{sub}", run=run, layouts=sub, ep=e, tick=int(k - s0),
                               success=bool(succ[e]), takeover=bool(v and k == last),
                               verdict=v[1] if v and k == last else None)
                    rows.append(score_state(planner, scene, pool, cfg, snap, targets[e], args.retry, row))
                print(f"{run}/{sub} ep {e + 1}/{len(ends)}: {len(rows)} states, {time.time() - t0:.0f} s", flush=True)
            json.dump(rows, open(args.out, "w"))
    json.dump(rows, open(args.out, "w"))
    report(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fracs", default="0.25,0.6")
    ap.add_argument("--retry", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=0, help="per set, 0 = all")
    ap.add_argument("--cval", default="", help="comma-separated clutter val runs (data/eval/<run>/{stomp,lazy}): "
                                               "score policy states instead of the demos")
    ap.add_argument("--stride", type=int, default=20, help="--cval: ticks between scored states")
    ap.add_argument("--out", default=os.path.join(os.environ.get("EVAL_DIR", os.path.expanduser("~/data/eval")), "paired_pool_check.json"))
    args = ap.parse_args()
    if args.cval:
        return main_cval(args)
    fracs = [float(f) for f in args.fracs.split(",")]

    planner, rows, t0 = None, [], time.time()
    cfg = GateConfig()
    for set_name, path in SETS.items():
        root, decoder = open_dataset(path)
        model, urdf = dataset_model(root)
        if planner is None:
            planner = OfflinePlanner(urdf)
            scene = ClutterScene(planner.world)
            motion = Motion(planner)
            teleop = StreamedMotion(None, Env(decoder.kin), motion, None)
            pool = ExpertPool(POOL, "min_cost", motion, teleop, Env(decoder.kin), scene, p_fail=None)
        ends = np.asarray(root["meta/episode_ends"])
        starts = np.r_[0, ends[:-1]]
        targets = np.asarray(root["meta/episode_target"])
        dw_all = np.asarray(root["data/desired_width"])
        qpos0 = np.asarray(root["data/qpos"][list(starts)])
        n_ep = len(ends) if not args.episodes else min(args.episodes, len(ends))
        for e in range(n_ep):
            s0, s1 = int(starts[e]), int(ends[e])
            bounds = segment_bounds(dw_all[s0:s1])
            if bounds is None:
                continue
            obst = obstacle_poses(model, qpos0[e])
            marker_xy = targets[e]
            ticks = [(j, f, s0 + a + int(f * (b - a))) for j, (a, b) in enumerate(bounds) for f in fracs]
            snaps, _ = episode_snaps(root, decoder, np.array([k for *_, k in ticks]))
            for (j, f, k), snap in zip(ticks, snaps):
                snap = dataclasses.replace(snap, obstacles=obst)
                scene.snap = snap
                st = analyze(snap, marker_xy)
                if st.grasped is not None:
                    scene.attach_cube()
                else:
                    scene.detach_cube()
                row = dict(set=set_name, ep=e, seg=j, frac=f, tick=int(k))
                if planner.colliding(snap.q_arm):
                    row["skip"] = "start in collision (padded)"
                    rows.append(row)
                    continue
                pool.prev = None
                c = pool.choose(snap, marker_xy, cfg)
                row.update(kind=c.kind, costs={n: float(v) for n, v in c.costs.items()},
                           detail={n: [list(m) for m in d] for n, d in c.detail.items()}, wall=c.score_wall)
                st = analyze(snap, marker_xy)
                _, step = subgoal(plan_steps(snap, marker_xy, cfg, st))
                row["stage"] = (f"pick{len(st.stack) + 1}" if c.kind == "pick" else
                                f"place{step[3] + 1}" if c.kind == "place" else c.kind)
                fin = {n: bool(np.isfinite(v)) for n, v in c.costs.items()}
                if sum(fin.values()) == 1:            # one-sided: re-plan the failing expert
                    bad = [n for n, ok in fin.items() if not ok][0]
                    rec = 0
                    for _ in range(args.retry):
                        cc, _ = pool._plan_cost(snap, plan_steps(snap, marker_xy, cfg, st), pool.profiles[bad],
                                                marker_xy)
                        rec += bool(np.isfinite(cc))
                    row["retry"] = {"expert": bad, "recovered": rec, "of": args.retry}
                rows.append(row)
            done = sum(1 for r in rows if "costs" in r)
            print(f"{set_name} ep {e + 1}/{n_ep}: {done} states scored, {time.time() - t0:.0f} s", flush=True)
            if e % 20 == 0:
                json.dump(rows, open(args.out, "w"))
    json.dump(rows, open(args.out, "w"))
    report(rows)


def report(rows):
    S, L = POOL
    scored = [r for r in rows if "costs" in r and r["kind"] in ("pick", "place")]
    print(f"\n=== {len(scored)} pick/place states scored, {sum('skip' in r for r in rows)} skipped (start in collision), "
          f"{sum('costs' in r and r['kind'] not in ('pick', 'place') for r in rows)} without a pick/place sub-goal")
    stages = ["pick1", "place1", "pick2", "place2", "pick3", "place3"]
    print(f"{'stage':7s} {'n':>5s} {'both':>6s} {'S only':>7s} {'L only':>7s} {'none':>5s}  "
          f"{'L-only persist':>14s} {'S-only persist':>14s}  {'dur S':>6s} {'dur L':>6s}  {'minCost=L':>9s}")
    tot = dict(n=0, both=0, s=0, l=0, none=0, lp=0, sp=0, ml=0)
    for sg in stages + ["all"]:
        R = scored if sg == "all" else [r for r in scored if r["stage"] == sg]
        if not R:
            continue
        fs = lambda r, n: np.isfinite(r["costs"][n])
        both = [r for r in R if fs(r, S) and fs(r, L)]
        s_only = [r for r in R if fs(r, S) and not fs(r, L)]
        l_only = [r for r in R if fs(r, L) and not fs(r, S)]
        none = [r for r in R if not fs(r, S) and not fs(r, L)]
        lp = sum(r["retry"]["recovered"] == 0 for r in l_only if "retry" in r)
        sp = sum(r["retry"]["recovered"] == 0 for r in s_only if "retry" in r)
        dS = np.median([r["costs"][S] for r in both]) if both else np.nan
        dL = np.median([r["costs"][L] for r in both]) if both else np.nan

        def mc(r):
            c = {n: r["costs"][n] + 30.0 * P_FAIL[n].get(r["stage"], 0.0) for n in POOL}
            return min(POOL, key=lambda n: c[n])
        ml = sum(mc(r) == L for r in R if fs(r, S) or fs(r, L))
        print(f"{sg:7s} {len(R):5d} {len(both):6d} {len(s_only):7d} {len(l_only):7d} {len(none):5d}  "
              f"{lp:>8d}/{len(l_only):<5d} {sp:>8d}/{len(s_only):<5d}  {dS:6.2f} {dL:6.2f}  {ml:>5d} ({ml / max(len(R), 1):.0%})")
    both = [r for r in scored if all(np.isfinite(r["costs"][n]) for n in POOL)]
    gap = np.array([r["costs"][L] - r["costs"][S] for r in both])
    print(f"\nboth feasible: duration L - S  p10 {np.percentile(gap, 10):.2f} p50 {np.median(gap):.2f} "
          f"p90 {np.percentile(gap, 90):.2f} s; L faster in {np.mean(gap < 0):.0%}, L faster by > 10% in "
          f"{np.mean([r['costs'][L] < 0.9 * r['costs'][S] for r in both]):.0%}")
    fs = lambda r, n: np.isfinite(r["costs"][n])

    def line(tag, R):
        if not R:
            return
        print(f"  {tag:24s} n={len(R):5d}: S ok {np.mean([fs(r, S) for r in R]):6.1%}  L ok {np.mean([fs(r, L) for r in R]):6.1%}"
              f"  S only {sum(fs(r, S) and not fs(r, L) for r in R):3d}  L only {sum(fs(r, L) and not fs(r, S) for r in R):3d}"
              f"  none {sum(not fs(r, S) and not fs(r, L) for r in R):3d}")
    print("by source:")
    for sn in sorted({r["set"] for r in scored}):
        line(sn, [r for r in scored if r["set"] == sn])
    if any("takeover" in r for r in scored):
        print("by state type:")
        line("before the first verdict", [r for r in scored if not r["takeover"]])
        line("takeover (first verdict)", [r for r in scored if r["takeover"]])
        for v in sorted({r["verdict"] for r in scored if r["takeover"]}):
            line(f"  takeover: {v}", [r for r in scored if r["takeover"] and r["verdict"] == v])
        sk = [r for r in rows if "skip" in r]
        print(f"skipped (start in collision): {len(sk)}, of which takeover states {sum(r.get('takeover', False) for r in sk)}")
    eps = {}
    for r in scored:
        eps.setdefault((r["set"], r["ep"]), []).append(r)
    l_needed = sum(any(np.isfinite(r["costs"][L]) and not np.isfinite(r["costs"][S]) for r in R) for R in eps.values())
    print(f"episodes with >= 1 state where only LazyPRM* plans: {l_needed}/{len(eps)}")
    print(f"scoring wall per state: median {np.median([r['wall'] for r in scored]):.2f} s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        report(json.load(open(sys.argv[2])))
    else:
        main()
    sys.stdout.flush()
    os._exit(0)      # MoveItCpp's destructor segfaults at exit
