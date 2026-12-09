"""Which robot body touches which obstacle, and when, in recorded cluttered-station episodes.

  python3 clutter_contacts.py <zarr> [<zarr> ...]       (ROS venv: mujoco; no sim)

For every episode of each zarr (collect --keep-failed writes failures to <out>_failed.zarr, with the
reasons in attrs["failure_reasons"]; evaluate --record rollouts.zarr in the cluttered world), replays the recorded qpos in the clutter scene and reports:
  * the first tick an obstacle has moved > 2 mm from its tick-0 pose, and the contacts involving
    obstacles at that tick and the 3 before (geom pair, penetration);
  * per (body, obstacle), the minimum MuJoCo distance over the episode (mj_geomDistance, up to 10 cm)
    and the tick / EE position where it occurs - the clearance budget the planner padding has to cover.
"""
import sys
from collections import defaultdict

import mujoco
import numpy as np
import zarr

from stack_bc import clutter
from stack_bc.image_codecs import register_image_codecs
from stack_bc.states import dataset_model, episode_slices

MOVED = 0.002
DIST_MAX = 0.10


def body_of(m, g):
    return m.body(m.geom_bodyid[g]).name


def main():
    register_image_codecs()
    for path in sys.argv[1:]:
        root = zarr.open(path, "r")
        model, _ = dataset_model(root)
        d = mujoco.MjData(model)
        obst_geoms = {g for g in range(model.ngeom) if body_of(model, g) in clutter.OBSTACLES}
        obst_body = {model.body(n).id for n in clutter.OBSTACLES}
        # every non-obstacle, non-world geom that can collide: robot links, cubes, marker
        other = [g for g in range(model.ngeom) if g not in obst_geoms and model.geom_bodyid[g] != 0
                 and (model.geom_contype[g] or model.geom_conaffinity[g])]
        adr = {n: model.jnt_qposadr[model.body(n).jntadr[0]] for n in clutter.OBSTACLES}
        reasons = list(root.attrs.get("failure_reasons", []))
        seeds = root["meta/episode_seed"][:] if "episode_seed" in root["meta"] else None
        print(f"\n===== {path}  ({len(episode_slices(root))} episodes)")
        for ei, sl in enumerate(episode_slices(root)):
            qpos = root["data/qpos"][sl]
            seed = int(seeds[ei]) if seeds is not None else ei
            why = next((r for r in reasons if r.startswith(f"seed {seed}:")), "success")
            if "episode_success" in root["meta"] and not reasons:      # evaluate --record rollouts
                why = "SUCCESS" if root["meta/episode_success"][ei] else "FAIL"
            print(f"\n--- episode {ei} (seed {seed}): {why[:160]}")
            p0 = {n: qpos[0, a:a + 3] for n, a in adr.items()}
            moved = [max(np.linalg.norm(q[a:a + 3] - p0[n]) for n, a in adr.items()) for q in qpos]
            first = next((t for t, v in enumerate(moved) if v > MOVED), None)
            print(f"  obstacles: max displacement {max(moved) * 100:.1f} cm"
                  + (f", first moved at tick {first}/{len(qpos)}" if first is not None else " (never moved)"))
            if first is not None:
                for t in range(max(first - 3, 0), first + 1):
                    d.qpos[:] = qpos[t]
                    mujoco.mj_forward(model, d)
                    hits = []
                    for c in d.contact[:d.ncon]:
                        g1, g2 = c.geom1, c.geom2
                        if (g1 in obst_geoms) == (g2 in obst_geoms):
                            continue
                        og, rg = (g1, g2) if g1 in obst_geoms else (g2, g1)
                        if model.geom_bodyid[rg] == 0:
                            continue                         # obstacle on the table: expected
                        hits.append(f"{body_of(model, rg)}/{model.geom(rg).name or rg} x {body_of(model, og)} "
                                    f"({-c.dist * 1000:.1f} mm)")
                    ee = d.site_xpos[0] if model.nsite else None
                    print(f"  tick {t}: " + ("; ".join(hits) if hits else "no obstacle contact"))
            # minimum distance per (body, obstacle) over the episode
            best = defaultdict(lambda: (np.inf, -1))
            fromto = np.zeros(6)
            for t in range(0, len(qpos), 2):
                d.qpos[:] = qpos[t]
                mujoco.mj_forward(model, d)
                for og in obst_geoms:
                    if np.linalg.norm(d.geom_xpos[og][:2]) > 1.5:
                        continue                             # parked
                    for rg in other:
                        if model.geom_bodyid[rg] in obst_body:
                            continue
                        dist = mujoco.mj_geomDistance(model, d, rg, og, DIST_MAX, fromto)
                        key = (body_of(model, rg), body_of(model, og))
                        if dist < best[key][0]:
                            best[key] = (dist, t)
            close = sorted(((v[0], k, v[1]) for k, v in best.items() if v[0] < 0.04), key=lambda x: x[0])
            print("  closest approaches (< 4 cm):")
            for dist, (b, o), t in close[:10]:
                print(f"    {dist * 1000:6.1f} mm  {b:<34} {o:<12} tick {t}")


if __name__ == "__main__":
    main()
