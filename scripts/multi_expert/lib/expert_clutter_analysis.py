"""Expert-data analysis for multi-expert DAgger in clutter (notes/multi_expert.md): the STOMP and LazyPRM*
demo sets, segment by segment.

Per episode the desired gripper width splits the demo into 6 segments (= bad_state stages 0..5):
  0 scan -> grasp cube A, 1 carry A -> marker, 2 -> grasp B, 3 carry B, 4 -> grasp C, 5 carry C.
Per segment: duration, tip path length, xy chord, path / chord ratio, max tip z, max tool tilt, max signed
lateral deviation from the xy chord, whether the xy chord passes within BLOCK_MARGIN of an obstacle footprint,
and the minimum MuJoCo distance from any robot / cube geom to any obstacle (mj_geomDistance, every STRIDE ticks)
with the robot body that attains it. The collection logs give per-phase attempt failures.

Run (container, venv + ROS + workspace sourced):
  python scripts/multi_expert/lib/expert_clutter_analysis.py [--stride 2] [--out ~/data/eval/expert_clutter_analysis.json]
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

import mujoco
import numpy as np
import zarr

from stack_bc import clutter, task
from stack_bc.image_codecs import register_image_codecs
from stack_bc.states import dataset_model

SETS = {
    "stomp": os.environ.get("STOMP_DATASET", os.path.expanduser("~/data/stack_bc/clutter_200_stomp.zarr")),
    "lazyprmstar": os.environ.get("LAZY_DATASET", os.path.expanduser("~/data/stack_bc/clutter_200_lazyprmstar.zarr")),
}
BLOCK_MARGIN = 0.05      # m: a chord within this of an obstacle footprint counts as blocked
DIST_MAX = 0.15
SEG_NAMES = ["pick1", "carry1", "pick2", "carry2", "pick3", "carry3"]


def tilt_deg(state):
    r1, r2 = state[:, 3:6], state[:, 6:9]
    r3 = np.cross(r1, r2)
    return np.degrees(np.arccos(np.clip(np.abs(r3[:, 2]), 0.0, 1.0)))


def segments(dw):
    """Tick indices [start, end) of the 6 stage segments from the desired width (close / open events)."""
    thr = 0.5 * (dw.max() + dw.min())
    closed = dw < thr
    ch = np.flatnonzero(np.diff(closed.astype(int))) + 1
    if len(ch) < 6:
        return None
    b = [0, *ch[:6]]
    return [(b[i], b[i + 1]) for i in range(6)]


def parse_log(path):
    """{seed: (ok, phase or None, reason)} from a collect log's per-seed lines (last line per seed wins)."""
    out = {}
    pat = re.compile(r"^seed (\d+) order \[([^\]]*)\]: (OK|FAIL)\s+\d+ steps \(\d+s wall\)\s*(.*)$")
    with open(path, errors="replace") as f:
        for line in f:
            m = pat.match(line)
            if not m:
                continue
            seed, order, ok, rest = int(m.group(1)), [int(c) for c in m.group(2).split(",")], m.group(3) == "OK", m.group(4)
            ph = re.search(r"\(phase ([^)]+)\)", rest)
            out[seed] = (ok, stage_of(ph.group(1), order) if ph else None, rest.split(" [")[0].split(" (phase")[0])
    return out


def stage_of(phase, order):
    """Collect phase names use cube indices ("pick2", "place0->1", "place1->marker"); map them to the
    stage keys of expert_pool.p_fail ("pick1".."pick3", "place1".."place3") with the stack order."""
    m = re.match(r"(pick|place)(\d)", phase)
    if not m or int(m.group(2)) not in order:
        return phase
    return f"{m.group(1)}{order.index(int(m.group(2))) + 1}"


def reason_class(r):
    for key, lab in [("timing", "timing (recorder / camera)"), ("tip rises", "path rejected: z ceiling"),
                     ("elbow flips", "path rejected: elbow flip"), ("planning failed", "planner failed"),
                     ("no IK", "no IK for goal"), ("IK branch jump", "IK branch jump (crash)")]:
        if key in r:
            return lab + (" [LIN]" if "pilz" in r else "")
    return r[:60]


def analyze(name, path, stride):
    root = zarr.open(path, "r")
    model, _ = dataset_model(root)
    data = mujoco.MjData(model)
    obst_body = {model.body(n).id for n in clutter.OBSTACLES}
    obst_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in obst_body]
    robot_root = model.body_rootid[model.body("wrist_2_link").id]
    keep = {b for b in range(model.nbody) if model.body_rootid[b] == robot_root and b != 0}
    keep |= {model.body(n).id for n in task.CUBE_NAMES}
    other = [g for g in range(model.ngeom) if model.geom_bodyid[g] in keep
             and (model.geom_contype[g] or model.geom_conaffinity[g])]
    bname = lambda g: model.body(model.geom_bodyid[g]).name
    fromto = np.zeros(6)

    D = root["data"]
    state, act, qpos, ts, dw = (np.asarray(D[k]) for k in ("state", "action", "qpos", "timestamp", "desired_width"))
    ends = np.asarray(root["meta/episode_ends"])
    seeds = np.asarray(root["meta/episode_seed"])
    starts = np.r_[0, ends[:-1]]

    eps, segs = [], []
    for e, (s0, s1) in enumerate(zip(starts, ends)):
        st, q, t = state[s0:s1], qpos[s0:s1], ts[s0:s1]
        poses = clutter.poses_from_qpos(model, q[0])
        on_table = {n: p for n, p in poses.items() if p is not None}
        tilt = tilt_deg(st)
        a = act[s0:s1, :3]
        jerk = np.linalg.norm(np.diff(a, 3, axis=0), axis=1) if len(a) > 3 else np.zeros(1)

        # clearance per tick (strided)
        clear = np.full(len(st), np.nan)
        cbody = [None] * len(st)
        for i in range(0, len(st), stride):
            data.qpos[:] = q[i]
            mujoco.mj_kinematics(model, data)
            best, bb = DIST_MAX, None
            for og in obst_geoms:
                if np.linalg.norm(data.geom_xpos[og][:2]) > 1.5:      # parked
                    continue
                for rg in other:
                    if (np.linalg.norm(data.geom_xpos[og] - data.geom_xpos[rg])
                            - model.geom_rbound[og] - model.geom_rbound[rg]) > best:
                        continue
                    dd = mujoco.mj_geomDistance(model, data, rg, og, best, fromto)
                    if dd < best:
                        best, bb = dd, bname(rg)
            clear[i], cbody[i] = best, bb

        sg = segments(dw[s0:s1])
        ep = dict(set=name, ep=e, seed=int(seeds[e]), steps=int(s1 - s0), dur=float(t[-1] - t[0]),
                  n_obst=len(on_table), wall=clutter.WALL in on_table,
                  n_posts=sum(n in on_table for n in clutter.POSTS),
                  tilt_max=float(tilt.max()), z_max=float(st[:, 2].max()),
                  clear_min=float(np.nanmin(clear)), jerk_p95=float(np.percentile(jerk, 95)),
                  seg_ok=sg is not None)
        k = int(np.nanargmin(clear))
        ep["clear_body"] = cbody[k]
        eps.append(ep)
        if sg is None:
            continue
        for j, (a0, a1) in enumerate(sg):
            p = st[a0:a1, :3]
            xy = p[:, :2]
            chord = xy[-1] - xy[0]
            L = float(np.linalg.norm(chord))
            path = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            lat, side = 0.0, 0
            if L > 0.05:
                u = chord / L
                n = np.array([-u[1], u[0]])
                dev = (xy - xy[0]) @ n
                i = int(np.argmax(np.abs(dev)))
                lat, side = float(abs(dev[i])), int(np.sign(dev[i]))
            line = xy[0] + np.linspace(0, 1, 60)[:, None] * chord
            dmin = min((float(clutter.footprint_dist(line, nm, ps).min()) for nm, ps in on_table.items()),
                       default=np.inf)
            c = clear[a0:a1]
            kk = a0 + int(np.nanargmin(c)) if np.isfinite(c).any() else None
            segs.append(dict(set=name, ep=e, seg=j, kind="carry" if j % 2 else "pick",
                             dur=float(t[a1 - 1] - t[a0]), path=path, chord=L,
                             ratio=path / max(float(np.linalg.norm(p[-1] - p[0])), 1e-3),
                             z_max=float(p[:, 2].max()), z_rise=float(p[:, 2].max() - max(p[0, 2], p[-1, 2])),
                             tilt_max=float(tilt[a0:a1].max()), lat=lat, side=side,
                             chord_obst=dmin, blocked=bool(dmin < BLOCK_MARGIN),
                             clear_min=float(np.nanmin(c)) if kk is not None else np.nan,
                             clear_body=cbody[kk] if kk is not None else None))
        print(f"{name} ep {e:3d} seed {seeds[e]:3d}: {s1 - s0} steps, clear {ep['clear_min'] * 100:.1f} cm "
              f"({ep['clear_body']}), tilt {ep['tilt_max']:.0f}", flush=True)
    return eps, segs


def q(x, ps=(10, 50, 90)):
    x = np.asarray([v for v in x if np.isfinite(v)])
    return " / ".join(f"{np.percentile(x, p):.3g}" for p in ps) if len(x) else "-"


def report(eps, segs, logs):
    print("\n=== Episodes (p10 / p50 / p90)")
    for s in SETS:
        E = [e for e in eps if e["set"] == s]
        print(f"{s:12s} n={len(E)} seg_ok={sum(e['seg_ok'] for e in E)} steps {q([e['steps'] for e in E])} "
              f"dur {q([e['dur'] for e in E])} s  tilt_max {q([e['tilt_max'] for e in E])}  "
              f"z_max {q([e['z_max'] for e in E])}  clear_min cm {q([100 * e['clear_min'] for e in E])}  "
              f"jerk_p95 {q([e['jerk_p95'] for e in E])}")
        print(f"{'':12s} layouts: wall {np.mean([e['wall'] for e in E]):.2f}, posts "
              f"{dict(sorted(Counter(e['n_posts'] for e in E).items()))}; "
              f"closest body {Counter(e['clear_body'] for e in E).most_common(5)}")
    print("\n=== Segments by kind x blocked (median: dur s, path/chord ratio, z_rise cm, lateral cm, tilt deg, "
          "clearance cm)")
    for kind in ("pick", "carry"):
        for blk in (False, True):
            for s in SETS:
                S = [g for g in segs if g["set"] == s and g["kind"] == kind and g["blocked"] == blk]
                if not S:
                    continue
                med = lambda k, f=1: np.nanmedian([f * g[k] for g in S])
                print(f"{kind:5s} blocked={int(blk)} {s:12s} n={len(S):3d} dur {med('dur'):.2f} ratio {med('ratio'):.2f}"
                      f" z_rise {med('z_rise', 100):.1f} lat {med('lat', 100):.1f} tilt {med('tilt_max'):.1f}"
                      f" clear {med('clear_min', 100):.1f}  p90 dur {np.percentile([g['dur'] for g in S], 90):.2f}"
                      f" p90 tilt {np.percentile([g['tilt_max'] for g in S], 90):.0f}")
    print("\n=== Per segment index (median dur s / median clearance cm)")
    for j in range(6):
        row = []
        for s in SETS:
            S = [g for g in segs if g["set"] == s and g["seg"] == j]
            row.append(f"{s} {np.median([g['dur'] for g in S]):.2f} / {100 * np.nanmedian([g['clear_min'] for g in S]):.1f}")
        print(f"{SEG_NAMES[j]:7s} " + "   ".join(row))
    print("\n=== Clearance < 3 cm: segments and closest bodies")
    for s in SETS:
        S = [g for g in segs if g["set"] == s]
        tight = [g for g in S if g["clear_min"] < 0.03]
        print(f"{s:12s} {len(tight)}/{len(S)} segments < 3 cm; < 2 cm {sum(g['clear_min'] < 0.02 for g in S)}; "
              f"bodies {Counter(g['clear_body'] for g in tight).most_common(6)}")
    print("\n=== Route style on blocked segments: over (z_rise > 15 cm; unblocked median ~10) vs around (lateral > 5 cm)")
    for s in SETS:
        S = [g for g in segs if g["set"] == s and g["blocked"]]
        over = sum(g["z_rise"] > 0.15 for g in S)
        around = sum(g["lat"] > 0.05 for g in S)
        print(f"{s:12s} n={len(S)} over {over} ({over / max(len(S), 1):.0%})  around {around} "
              f"({around / max(len(S), 1):.0%})")
    print("\n=== Collection attempts (logs)")
    for s, lg in logs.items():
        n, ok = len(lg), sum(v[0] for v in lg.values())
        fails = [(v[1], reason_class(v[2])) for v in lg.values() if not v[0]]
        print(f"{s:12s} attempts {n}, ok {ok} ({ok / n:.0%})")
        for (ph, r), c in sorted(Counter(fails).items(), key=lambda x: -x[1]):
            print(f"    {c:3d}  {str(ph):14s} {r}")
        byphase = defaultdict(int)
        for ph, r in fails:
            if not r.startswith("timing"):
                byphase[ph or "?"] += 1
        # p_fail per stage key: failures / attempts that reached the stage (timing / unknown-phase fails excluded)
        reach, pf = n - sum(1 for ph, r in fails if r.startswith("timing") or ph is None), {}
        for key in ("pick1", "place1", "pick2", "place2", "pick3", "place3"):
            pf[key] = round(byphase.get(key, 0) / max(reach, 1), 4)
            reach -= byphase.get(key, 0)
        print(f"    non-timing fails by stage: {dict(sorted(byphase.items()))}")
        print(f"    p_fail per stage: {pf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(os.environ.get("EVAL_DIR", os.path.expanduser("~/data/eval")), "expert_clutter_analysis.json"))
    args = ap.parse_args()
    register_image_codecs()
    eps, segs = [], []
    for name, path in SETS.items():
        e, s = analyze(name, path, args.stride)
        eps += e
        segs += s
    logs = {name: parse_log(path + ".log") for name, path in SETS.items()}
    with open(args.out, "w") as f:
        json.dump({"episodes": eps, "segments": segs,
                   "logs": {k: {str(sd): v for sd, v in lg.items()} for k, lg in logs.items()}}, f, default=float)
    report(eps, segs, logs)


if __name__ == "__main__":
    main()
