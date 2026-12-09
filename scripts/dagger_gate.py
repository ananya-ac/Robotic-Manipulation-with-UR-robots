"""Offline calibration and check of the DAgger bad-state gate (stack_bc/bad_state.py). No sim.

  python3 dagger_gate.py calibrate DEMOS.zarr [--episodes N] [--out gate_config.json]
      Per-stage durations, still runs and the gate's measured quantities (approach / grasp / place /
      release errors, cube motion, tip height) over expert demos, with percentiles. Writes a
      GateConfig whose thresholds sit above the demo extremes (x margin) but never looser than the
      defaults' intent: max(default, demo p99.9 * margin).
  python3 dagger_gate.py check ZARR [--config gate_config.json] [--episodes ...]
      Replays the gate over every episode (demos or evaluate --record rollouts): first verdict per
      episode (tick, sim time, reason, detail) vs the episode's success. On demos every verdict is a
      false positive; on rollouts a failure should be flagged before it ends, a success ideally not.
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import zarr

from stack_bc import task
from stack_bc.bad_state import (GRIPPER_THRESHOLD, WIDTH_OPEN_MIN, Gate, GateConfig, _held_geometry, analyze,
                                grasp_quality, quarter_yaw_error)
from stack_bc.kinematics import ArmKinematics
from stack_bc.states import QposDecoder, dataset_model, episode_slices


def open_dataset(path):
    root = zarr.open(os.path.expanduser(path), "r")
    model, urdf = dataset_model(root)
    return root, QposDecoder(model, ArmKinematics(urdf))


def episode_snaps(root, decoder, sl):
    qpos, stamps = root["data/qpos"][sl], root["data/timestamp"][sl]
    wcmd = root["data/desired_width"][sl]
    return [decoder(q, t) for q, t in zip(qpos, stamps)], wcmd


def pct(x, qs=(50, 90, 99, 100)):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return "n/a"
    return " ".join(f"p{q} {np.percentile(x, q):.4g}" for q in qs) + f" (n={len(x)})"


def measure(snaps, wcmd, cfg):
    """The gate's quantities on every tick where its zone applies (no thresholds)."""
    m = {k: [] for k in ("approach_xy", "approach_yaw", "grasp_off", "grasp_depth", "grasp_yaw", "grasp_tilt",
                         "grasp_width", "place_xy", "release_xy", "release_dz", "tip_z", "moved")}
    stages, still_runs = [], []
    t_stage, stage, t_move, prev_tip, prev_w = None, None, None, None, None
    closed_ticks, checked, prev_closed = 0, False, False
    refs = [None] * task.N_CUBES
    for snap, w in zip(snaps, wcmd):
        s = analyze(snap)
        tip, t = snap.ee[:3, 3], snap.stamp
        closed = w < GRIPPER_THRESHOLD
        m["tip_z"].append(tip[2])
        if stage is None or s.stage != stage:
            if stage is not None and s.stage > stage:
                stages.append((stage, t - t_stage))
            stage, t_stage = s.stage, t
        moving = prev_tip is None or np.linalg.norm(tip - prev_tip) / cfg.dt > cfg.still_speed or abs(snap.width - prev_w) > 0.001
        if moving or t_move is None:
            if t_move is not None:
                still_runs.append(t - t_move)
            t_move = t
        prev_tip, prev_w = tip.copy(), snap.width
        for i in range(task.N_CUBES):
            near = np.linalg.norm(snap.cube_pos[i] - tip) < cfg.disturb_tip_clear
            if i == s.grasped or near or refs[i] is None:
                refs[i] = None if (i == s.grasped or near) else snap.cube_pos[i].copy()
            else:
                m["moved"].append(np.linalg.norm(snap.cube_pos[i] - refs[i]))
        target = s.place_target(snap)
        if prev_closed and not closed and s.grasped is not None and s.lifted and target is not None:
            m["release_xy"].append(np.linalg.norm(snap.cube_pos[s.grasped, :2] - target[0]))
            m["release_dz"].append(snap.cube_pos[s.grasped, 2] - target[1])
        closed_ticks = closed_ticks + 1 if closed else 0
        if not closed:
            checked = False
        if closed and not checked and closed_ticks >= cfg.grasp_settle_ticks:
            checked = True
            held = _held_geometry(snap)
            if held is not None and held not in s.stack:
                m["grasp_width"].append(snap.width)
                if s.grasped is not None:
                    for k, v in zip(("grasp_off", "grasp_depth", "grasp_yaw", "grasp_tilt"), grasp_quality(snap, held)):
                        m[k].append(v)
        if not closed and s.grasped is None and snap.width > WIDTH_OPEN_MIN:
            for i in s.free:
                d_xy = np.linalg.norm(tip[:2] - snap.cube_pos[i, :2])
                dz = tip[2] - snap.cube_pos[i, 2]
                if d_xy < cfg.approach_zone_xy and -0.01 < dz < cfg.approach_zone_z:
                    m["approach_xy"].append(d_xy)
                    m["approach_yaw"].append(quarter_yaw_error(snap.ee[:3, :3], snap.cube_rot[i]))
        if target is not None and s.lifted:
            xy_err = np.linalg.norm(snap.cube_pos[s.grasped, :2] - target[0])
            if xy_err < cfg.place_zone_xy and snap.cube_pos[s.grasped, 2] - target[1] < cfg.place_zone_z:
                m["place_xy"].append(xy_err)
        prev_closed = closed
    still_runs.append(snaps[-1].stamp - t_move)
    return m, stages, still_runs


def select(root, episodes):
    sls = episode_slices(root)
    return [(e, sls[e]) for e in (episodes if episodes else range(len(sls)))]


def calibrate(args):
    root, dec = open_dataset(args.zarr)
    cfg = GateConfig()
    eps = select(root, args.episodes)
    if args.max_episodes:
        eps = eps[:args.max_episodes]
    agg = {}
    stage_d, stills = {}, []
    for e, sl in eps:
        snaps, wcmd = episode_snaps(root, dec, sl)
        m, stages, still = measure(snaps, wcmd, cfg)
        for k, v in m.items():
            agg.setdefault(k, []).extend(v)
        for st, d in stages:
            stage_d.setdefault(st, []).append(d)
        stills.extend(still)
    print(f"{args.zarr}: {len(eps)} episodes")
    for st in sorted(stage_d):
        print(f"  stage {st} duration s: {pct(stage_d[st])}")
    print(f"  still runs s: {pct(stills)}")
    for k, v in agg.items():
        scale = np.degrees if "yaw" in k or "tilt" in k else (lambda x: np.asarray(x) * 1000)
        unit = "deg" if "yaw" in k or "tilt" in k else "mm"
        print(f"  {k} [{unit}]: {pct(scale(np.asarray(v)))}")

    def hi(key, default, margin=args.margin):
        v = agg.get(key, [])
        return float(max(default, np.percentile(v, 99.9) * margin)) if len(v) else default
    out = GateConfig()
    out.stage_timeout = [float(max(d, np.max(stage_d.get(k, [0])) * args.margin))
                         for k, d in enumerate(out.stage_timeout)]
    out.still_timeout = float(max(out.still_timeout, np.max(stills) * args.margin))
    out.approach_xy_tol = hi("approach_xy", out.approach_xy_tol)
    out.approach_yaw_tol = hi("approach_yaw", out.approach_yaw_tol)
    out.grasp_offset_tol = hi("grasp_off", out.grasp_offset_tol)
    out.grasp_depth_tol = hi("grasp_depth", out.grasp_depth_tol)
    out.grasp_yaw_tol = hi("grasp_yaw", out.grasp_yaw_tol)
    out.grasp_tilt_tol = hi("grasp_tilt", out.grasp_tilt_tol)
    out.place_xy_tol = hi("place_xy", out.place_xy_tol)
    out.release_xy_tol = hi("release_xy", out.release_xy_tol)
    out.release_z_tol = hi("release_dz", out.release_z_tol)
    out.disturb_tol = hi("moved", out.disturb_tol)
    out.tip_min_z = float(min(out.tip_min_z, np.min(agg["tip_z"]) - 0.003))
    if args.out:
        with open(os.path.expanduser(args.out), "w") as f:
            json.dump(out.to_dict(), f, indent=2)
        print(f"wrote {args.out}")
    changed = {k: (getattr(cfg, k), v) for k, v in out.to_dict().items() if getattr(cfg, k) != v}
    for k, (a, b) in changed.items():
        print(f"  {k}: default {a} -> {b}")


def check(args):
    root, dec = open_dataset(args.zarr)
    cfg = GateConfig.from_dict(json.load(open(os.path.expanduser(args.config)))) if args.config else GateConfig()
    succ = root["meta/episode_success"][:]
    seeds = root["meta/episode_seed"][:]
    eps = select(root, args.episodes)
    if args.max_episodes:
        eps = eps[:args.max_episodes]
    first_reasons, all_reasons = Counter(), Counter()
    rows = []
    for e, sl in eps:
        snaps, wcmd = episode_snaps(root, dec, sl)
        gate = Gate(cfg, marker_xy=snaps[0].marker_pos[:2])
        first, n = None, 0
        for k, (snap, w) in enumerate(zip(snaps, wcmd)):
            v = gate.update(snap, float(w))
            if v is not None:
                n += 1
                all_reasons[v.reason] += 1
                if first is None:
                    first = (k, v)
                if args.first_only:
                    break
        t_end = snaps[-1].stamp - snaps[0].stamp
        final = analyze(snaps[-1])
        if first is None:
            line = "-"
        else:
            k, v = first
            first_reasons[v.reason] += 1
            line = f"tick {k} t {v.t - snaps[0].stamp:.1f}s {v.kind}:{v.reason} ({v.detail})"
        rows.append((bool(succ[e]), first is not None))
        print(f"ep {e:3d} (seed {seeds[e]}) {'OK  ' if succ[e] else 'FAIL'} {t_end:5.1f}s final stack {final.stack} "
              f"| verdicts {n:3d} | first: {line}", flush=True)
    rows = np.array(rows)
    ok, flagged = rows[:, 0], rows[:, 1]
    print(f"\nsuccesses flagged {int((ok & flagged).sum())}/{int(ok.sum())}, "
          f"failures flagged {int((~ok & flagged).sum())}/{int((~ok).sum())}")
    print("first-verdict reasons:", dict(first_reasons))
    print("all verdict ticks by reason:", dict(all_reasons))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "check"):
        q = sub.add_parser(name)
        q.add_argument("zarr")
        q.add_argument("--episodes", type=int, nargs="*", default=None)
        q.add_argument("--max-episodes", type=int, default=None)
        if name == "calibrate":
            q.add_argument("--out", default=None)
            q.add_argument("--margin", type=float, default=1.25)
        else:
            q.add_argument("--config", default=None)
            q.add_argument("--first-only", action="store_true")
    args = p.parse_args()
    calibrate(args) if args.cmd == "calibrate" else check(args)


if __name__ == "__main__":
    main()
