"""Analyse a finished multi-expert DAgger run: outcomes, takeovers, labels per expert x stage, and obstacle /
cube disturbance relative to the takeovers (notes/multi_expert.md).

  python dagger_run_analysis.py ~/data/stack_bc/mx_dagger_clutter_bal2.zarr   (log: <run>.dagger.log next to it)
Writes <run>.analysis.json next to the zarr.
"""
import json
import re
import sys
from collections import Counter, defaultdict

import mujoco
import numpy as np
import zarr

from stack_bc import clutter, task
from stack_bc import rotations as rot
from stack_bc.expert_pool import STAGE_KEYS
from stack_bc.states import dataset_model
from paired_pool_check import obstacle_poses

DT = 0.1
TAKE = re.compile(r"^\s+t\s+([\d.]+)s takeover #(\d+): (\w+)")
EXP = re.compile(r"^\s+expert (\S+) for (\w+) \| costs (\S+) (\S+), (\S+) (\S+)")
SEED = re.compile(r"^seed (\d+): (\w+) \((.*?)\) \|")


def parse_log(path):
    eps, cur = [], []
    for line in open(path):
        if m := TAKE.match(line):
            cur.append(dict(t=float(m[1]), n=int(m[2]), reason=m[3]))
        elif (m := EXP.match(line)) and cur:
            c = cur[-1]
            c.update(expert=m[1], kind=m[2], costs={m[3]: float(m[4]), m[5]: float(m[6])},
                     handback="NO EXPERT PLANS" in line, back_off="back-off" in line)
        elif m := SEED.match(line):
            hb = re.search(r"hand-backs (\d+)", line)
            lab = re.search(r"labelled (\d+)/(\d+)", line)
            eps.append(dict(seed=int(m[1]), ok=m[2] == "SUCCESS", why=m[3], takeovers=cur,
                            hand_backs=int(hb[1]) if hb else 0, labelled=int(lab[1]), ticks=int(lab[2])))
            cur = []
    return eps


def why_class(e):
    w = e["why"]
    if e["ok"]:
        return "success"
    for pat, name in [("LIN planning failed", "expert LIN fail"), ("IK", "IK (policy action)"),
                      ("max interventions", "max interventions"), ("abort: cube.*toppled", "policy toppled a cube"),
                      ("abort: cube.*out_of_reach", "cube out of reach"), ("expert abort", "expert abort"),
                      ("timeout", "timeout")]:
        if re.search(pat, w):
            return name
    return w


def free_pose(model, qpos, body):
    adr = model.jnt_qposadr[model.body(body).jntadr[0]]
    w, x, y, z = qpos[adr + 3:adr + 7]
    return qpos[adr:adr + 3].copy(), rot.quat_to_matrix([x, y, z, w])


def tilt(R):
    """Angle (rad) between the body's z axis and the nearest +-x/y/z world axis being up (cube: any face up)."""
    return float(np.arccos(np.clip(np.abs(R[2, :]).max(), -1, 1)))


def main():
    path = sys.argv[1].rstrip("/")
    root = zarr.open(path, "r")
    log = parse_log(path.replace(".zarr", ".dagger.log"))
    seeds = np.asarray(root["meta/episode_seed"])
    assert [e["seed"] for e in log] == list(seeds), "log / zarr episode order differs"
    ends = np.asarray(root["meta/episode_ends"])
    starts = np.r_[0, ends[:-1]]
    iv = np.asarray(root["data/intervention"])
    lab = np.asarray(root["data/label_mask"])
    eid = np.asarray(root["data/expert_id"])
    est = np.asarray(root["data/expert_stage"])
    names = list(root.attrs["expert_pool"])
    model, _ = dataset_model(root)
    data = mujoco.MjData(model)
    robot_root = model.body_rootid[model.body("wrist_2_link").id]
    cube_bodies = list(task.CUBE_NAMES)

    def nearest_body(qp, body, exclude=()):
        data.qpos[:] = qp
        mujoco.mj_kinematics(model, data)
        bid = model.body(body).id
        own = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid]
        best = (np.inf, None)
        ft = np.zeros(6)
        for b in range(model.ngeom):
            ob = model.geom_bodyid[b]
            if ob in (0, bid) or not (model.geom_contype[b] or model.geom_conaffinity[b]):
                continue
            nm = model.body(ob).name
            if nm in exclude or not (model.body_rootid[ob] == robot_root or nm in cube_bodies or nm in clutter.OBSTACLES):
                continue
            for a in own:
                best = min(best, (mujoco.mj_geomDistance(model, data, a, b, 0.05, ft), nm))
        return best[1]

    rows = []
    for e, ep in enumerate(log):
        s0, s1 = int(starts[e]), int(ends[e])
        qpos = np.asarray(root["data/qpos"][s0:s1])
        o0 = obstacle_poses(model, qpos[0])
        t_obst, obst_which, obst_by = None, None, None
        for k in range(len(qpos)):
            ok = obstacle_poses(model, qpos[k])
            if clutter.disturbed(o0, ok):
                t_obst = k
                obst_which = max((n for n in o0 if o0[n] is not None),
                                 key=lambda n: np.linalg.norm(ok[n][:3, 3] - o0[n][:3, 3]))
                obst_by = nearest_body(qpos[max(k - 3, 0)], obst_which, exclude=clutter.OBSTACLES)
                break
        oT = obstacle_poses(model, qpos[-1])
        dpT, dtT = clutter.disturbance(o0, oT)
        t_cube, cube_which, cube_by = None, None, None     # first cube on the table tilted > 10 deg (the gate's TILT_TOL)
        for k in range(len(qpos)):
            hit = [c for c in cube_bodies if tilt(free_pose(model, qpos[k], c)[1]) > np.radians(10)
                   and free_pose(model, qpos[k], c)[0][2] < task.CUBE_REST_Z + 0.02]
            if hit:
                t_cube, cube_which = k, hit[0]
                cube_by = nearest_body(qpos[k], cube_which)
                break
        ivs = iv[s0:s1]
        t_take = int(np.argmax(ivs >= 0)) if (ivs >= 0).any() else None
        if ep["takeovers"]:
            t_take = int(round(ep["takeovers"][0]["t"] / DT))
        took = ep["takeovers"]
        for tk in took:
            tk["obst_disturbed"] = t_obst is not None and t_obst <= round(tk["t"] / DT)
        rows.append(dict(seed=ep["seed"], ok=ep["ok"], cls=why_class(ep), why=ep["why"], n_take=len(took),
                         hand_backs=ep["hand_backs"], labelled=int(lab[s0:s1].sum()), ticks=s1 - s0,
                         t_take=t_take, t_obst=t_obst, obst=obst_which, obst_by=obst_by,
                         obst_end_cm=dpT * 100, obst_end_tilt=float(np.degrees(dtT)),
                         t_cube=t_cube, cube=cube_which, cube_by=cube_by, takeovers=took))

    N = len(rows)
    P = lambda *a: print(*a, flush=True)
    P(f"=== {path}: {N} episodes, {sum(r['ok'] for r in rows)} successes, "
      f"{sum(r['n_take'] for r in rows)} takeovers, labelled {int(lab.sum())}/{len(lab)} ticks "
      f"({100 * lab.mean():.1f}%)")
    P("\n-- outcome classes")
    for c, n in Counter(r["cls"] for r in rows).most_common():
        P(f"  {c:26s} {n}")
    P("\n-- successes")
    for r in rows:
        if r["ok"]:
            o = "clean" if r["t_obst"] is None else (f"disturbed at {r['t_obst'] * DT:.1f} s "
                                                      f"({r['obst_end_cm']:.1f} cm, {r['obst_end_tilt']:.0f} deg at end)")
            P(f"  seed {r['seed']}: takeovers {r['n_take']}, labelled {r['labelled']}, obstacle {o}")
    dis = [r for r in rows if r["t_obst"] is not None]
    P(f"\n-- obstacle disturbed (> 1 cm / 5 deg) in {len(dis)}/{N} episodes; toppled (> 45 deg) at the end "
      f"{sum(r['obst_end_tilt'] > 45 for r in rows)}")
    P(f"  which: {dict(Counter(r['obst'] for r in dis))}; by: {dict(Counter(r['obst_by'] for r in dis).most_common())}")
    tk = [r for r in dis if r["t_take"] is not None]
    before = [r for r in tk if r["t_obst"] <= r["t_take"]]
    P(f"  episodes with a takeover: {sum(r['t_take'] is not None for r in rows)}; obstacle disturbed before the "
      f"first takeover in {len(before)}")
    if before:
        lead = np.array([(r["t_take"] - r["t_obst"]) * DT for r in before])
        P(f"  lead disturbance -> first takeover: p10 {np.percentile(lead, 10):.1f} / p50 {np.median(lead):.1f} / "
          f"p90 {np.percentile(lead, 90):.1f} s")
    nt = [r for r in rows if r["t_take"] is None]
    P(f"  no-takeover episodes: {len(nt)} ({dict(Counter(r['cls'] for r in nt))}), obstacle disturbed in "
      f"{sum(r['t_obst'] is not None for r in nt)}")
    cub = [r for r in rows if r["t_cube"] is not None]
    P(f"\n-- a table-level cube tilted > 10 deg in {len(cub)} episodes; by: {dict(Counter(r['cube_by'] for r in cub).most_common())}")
    tc = [r for r in rows if r["cls"] == "policy toppled a cube"]
    P(f"  'policy toppled a cube' aborts {len(tc)}: obstacle disturbed before the topple in "
      f"{sum(r['t_obst'] is not None and r['t_cube'] is not None and r['t_obst'] <= r['t_cube'] for r in tc)}; "
      f"tipped by {dict(Counter(r['cube_by'] for r in tc).most_common())}; takeover before abort in "
      f"{sum(r['n_take'] > 0 for r in tc)}")

    allt = [t for r in rows for t in r["takeovers"]]
    P(f"\n-- takeovers: {len(allt)}")
    P(f"  reasons: {dict(Counter(t['reason'] for t in allt).most_common())}")
    hb = [t for t in allt if t.get("handback")]
    bo = [t for t in allt if t.get("back_off")]
    P(f"  hand-backs (no expert plans) {len(hb)}, back-off lifts {len(bo)}")
    for flag in (True, False):
        T = [t for t in allt if t["obst_disturbed"] == flag]
        if T:
            P(f"  obstacle {'disturbed' if flag else 'clean    '} at takeover: {len(T)} takeovers, hand-back "
              f"{sum(t.get('handback', False) for t in T)} ({100 * np.mean([t.get('handback', False) for t in T]):.0f}%)")
    P(f"  hand-backs by reason: {dict(Counter(t['reason'] for t in hb).most_common())}")
    fin = [t for t in allt if "costs" in t and all(np.isfinite(v) for v in t["costs"].values())]
    tie = [t for t in fin if min(t["costs"].values()) >= 0.9 * max(t["costs"].values())]
    one = [t for t in allt if "costs" in t and sum(np.isfinite(v) for v in t["costs"].values()) == 1]
    P(f"  both experts plan {len(fin)}, within the 10% margin {len(tie)}, only one plans {len(one)} "
      f"({dict(Counter(n for t in one for n, v in t['costs'].items() if np.isfinite(v)))})")
    P(f"  chosen (all takeovers): {dict(Counter(t.get('expert') for t in allt))}; "
      f"chosen (not handed back): {dict(Counter(t.get('expert') for t in allt if not t.get('handback')))}")
    ratio = [t["costs"]["nominal_lazyprmstar"] / t["costs"]["nominal_stomp"] for t in fin if t["costs"]["nominal_stomp"] > 0]
    if ratio:
        P(f"  cost ratio LazyPRM*/STOMP where both plan: p10 {np.percentile(ratio, 10):.2f} / p50 "
          f"{np.median(ratio):.2f} / p90 {np.percentile(ratio, 90):.2f}")

    P("\n-- labelled ticks, expert x stage")
    tab = defaultdict(int)
    for k in np.flatnonzero(lab):
        tab[(names[eid[k]], STAGE_KEYS[est[k]] if est[k] >= 0 else "?")] += 1
    P("  " + "expert".ljust(22) + "".join(s.rjust(8) for s in STAGE_KEYS) + "   total")
    for n in names:
        P("  " + n.ljust(22) + "".join(str(tab[(n, s)]).rjust(8) for s in STAGE_KEYS)
          + str(sum(tab[(n, s)] for s in STAGE_KEYS)).rjust(8))
    P(f"  labelled ticks come from {sum(r['labelled'] > 0 for r in rows)} episodes; top 10 episodes hold "
      f"{sum(sorted((r['labelled'] for r in rows), reverse=True)[:10])}")
    lab_obst = sum(int(lab[starts[e] + r["t_obst"]:ends[e]].sum()) for e, r in enumerate(rows) if r["t_obst"] is not None)
    P(f"  labelled ticks after an obstacle was disturbed: {lab_obst}/{int(lab.sum())}")
    succ_lab = sum(r["labelled"] for r in rows if r["ok"])
    P(f"  labelled ticks in successful episodes: {succ_lab}")
    json.dump(rows, open(path.replace(".zarr", ".analysis.json"), "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
