"""Merge episodes of several stack_bc datasets (e.g. one per expert, notes/multi_expert.md) into one
training dataset, so the mix trains with an unchanged single-dataset recipe.

  python mix_datasets.py OUT --src ~/.cache/stack_bc/expert_300_station_v2_lz4.zarr:150 \
      --src ~/.cache/stack_bc/expert_150_station_fast_lz4.zarr \
      --val-like ~/.cache/stack_bc/expert_300_station_v2_lz4.zarr [--dry-run]

--src PATH[:N]  the first N episodes of PATH (all if N is omitted), in the order given. Each episode
                is tagged meta/episode_expert = PATH's attrs["expert"] (untagged = "nominal").
--val-like REF  keep the held-out layouts of REF. Training holds out episodes by INDEX
                (get_val_mask(n_episodes, val_ratio, seed), stack_image_dataset.py), and evaluation
                replays REF's held-out episodes (run_station_val.sh VAL_EPISODES). The output is
                ordered so its held-out indices hold exactly the episodes whose seeds are REF's
                held-out seeds; it fails if that count differs from the number of held-out slots.
                Without it, episodes keep the --src order.
--seeds-of REF  keep only source episodes whose seed is one of REF's episode seeds (e.g. a single-
                expert copy of v2 on exactly v2's layouts: notes/multi_expert.md, fast-expert ablation).
--pad-val       with --val-like: if fewer episodes lie on REF's held-out layouts than the output has
                held-out slots (an expert failed on a val layout), fill the spare slots with non-val
                episodes from the end of the order instead of failing. Those are only lost to
                training; a val layout is never trained on.

Arrays are copied as stored: images stay LZ4 (feed decode_images.py outputs, not JPEG 2000
sources, or the copy decodes JPEG 2000 and is slow), other arrays are concatenated in memory.
Attrs come from the first source, minus next_seed, plus expert="mixed", experts, mix_sources and
val_like. Runs in the robodiff env or ~/venvs/ros-jazzy (zarr + numcodecs only).
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import zarr

IMAGE_KEYS = ("wrist_rgb", "front_rgb", "wrist_depth")


def get_val_mask(n_episodes, val_ratio, seed=0):
    """diffusion_policy.common.sampler.get_val_mask, copied so this runs without diffusion_policy."""
    mask = np.zeros(n_episodes, dtype=bool)
    if val_ratio <= 0:
        return mask
    n_val = min(max(1, round(n_episodes * val_ratio)), n_episodes - 1)
    mask[np.random.default_rng(seed=seed).choice(n_episodes, size=n_val, replace=False)] = True
    return mask


def episode_bounds(root):
    ends = root["meta/episode_ends"][:].astype(np.int64)
    return np.concatenate([[0], ends[:-1]]), ends


def parse_src(spec):
    path, _, n = spec.rpartition(":") if spec.rsplit(":", 1)[-1].isdigit() else (spec, "", "")
    return os.path.expanduser(path), int(n) if n else None


def plan(sources, val_like, val_ratio, seed, seeds_of=None, pad_val=False):
    """[(source index, episode index)] in output order + the output's val mask."""
    eps = [(s, e) for s, (_, root, n) in enumerate(sources) for e in range(n)]
    seeds = np.array([sources[s][1]["meta/episode_seed"][e] for s, e in eps])
    if seeds_of is not None:
        keep = np.isin(seeds, list(seeds_of))
        print(f"--seeds-of: keeping {keep.sum()} of {len(eps)} episodes "
              f"(dropped seeds {sorted(seeds[~keep].tolist())})")
        eps, seeds = [ep for ep, k in zip(eps, keep) if k], seeds[keep]
        if len(set(seeds.tolist())) != len(seeds):
            raise SystemExit("--seeds-of: a seed appears in more than one kept episode")
    val_mask = get_val_mask(len(eps), val_ratio, seed)
    if val_like is None:
        return eps, seeds, val_mask
    ref = zarr.open(val_like, "r")
    ref_seeds = ref["meta/episode_seed"][:]
    held = set(ref_seeds[get_val_mask(len(ref_seeds), val_ratio, seed)].tolist())
    on_val = np.isin(seeds, list(held))
    if pad_val and on_val.sum() < val_mask.sum():
        spare = np.flatnonzero(~on_val)[-(val_mask.sum() - on_val.sum()):]
        print(f"--pad-val: {len(held) - on_val.sum()} held-out layouts have no episode "
              f"(missing seeds {sorted(held - set(seeds.tolist()))}); padding with seeds {seeds[spare].tolist()}")
        on_val = on_val.copy()
        on_val[spare] = True
    if on_val.sum() != val_mask.sum():
        raise SystemExit(f"{on_val.sum()} episodes lie on {val_like}'s {len(held)} held-out layouts, but the "
                         f"output holds out {val_mask.sum()} of {len(eps)} episodes - change the --src counts")
    order = np.empty(len(eps), dtype=np.int64)
    order[val_mask] = np.flatnonzero(on_val)          # held-out layouts -> held-out indices
    order[~val_mask] = np.flatnonzero(~on_val)        # the rest keep their --src order
    assert not np.isin(seeds[order][~val_mask], list(held)).any(), "a held-out layout landed in training"
    return [eps[i] for i in order], seeds[order], val_mask


def _copy_images(src, dst, key, a, b, out_start):
    frames = zarr.open(src, "r")["data"][key][a:b]
    zarr.open(dst, "r+")["data"][key][out_start:out_start + (b - a)] = frames
    return b - a


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--src", action="append", required=True, help="PATH[:N] (repeatable)")
    parser.add_argument("--val-like", help="reference dataset whose held-out layouts stay held out")
    parser.add_argument("--seeds-of", help="keep only episodes on this dataset's seeds (layouts)")
    parser.add_argument("--pad-val", action="store_true", help="pad held-out slots of missing val layouts")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="task.dataset.val_ratio")
    parser.add_argument("--val-seed", type=int, default=42, help="task.dataset.seed")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--dry-run", action="store_true", help="print the layout and stop")
    args = parser.parse_args()
    out = os.path.expanduser(args.out)
    if os.path.exists(out) and not args.dry_run:
        parser.error(f"{out} exists - remove it first")

    sources = []
    for spec in args.src:
        path, n = parse_src(spec)
        root = zarr.open(path, "r")
        n_have = len(root["meta/episode_ends"])
        if n is not None and n > n_have:
            parser.error(f"{path} has {n_have} episodes, asked for {n}")
        if not root["meta/episode_success"][: n or n_have].all():
            parser.error(f"{path}: failed episodes in the selection")
        sources.append((path, root, n or n_have))
    keys = sorted(sources[0][1]["data"].array_keys())
    meta_keys = sorted(sources[0][1]["meta"].array_keys())
    for path, root, _ in sources[1:]:
        if sorted(root["data"].array_keys()) != keys or sorted(root["meta"].array_keys()) != meta_keys:
            parser.error(f"{path}: arrays differ from {sources[0][0]}")
    experts = [root.attrs.get("expert", "nominal") for _, root, _ in sources]
    val_like = os.path.expanduser(args.val_like) if args.val_like else None

    seeds_of = None
    if args.seeds_of:
        seeds_of = set(zarr.open(os.path.expanduser(args.seeds_of), "r")["meta/episode_seed"][:].tolist())
    eps, seeds, val_mask = plan(sources, val_like, args.val_ratio, args.val_seed, seeds_of, args.pad_val)
    bounds = [episode_bounds(root) for _, root, _ in sources]
    lens = np.array([bounds[s][1][e] - bounds[s][0][e] for s, e in eps])
    ep_expert = np.array([experts[s] for s, _ in eps])
    for name in sorted(set(experts)):
        sel = ep_expert == name
        print(f"{name:>10}: {sel.sum():3d} episodes ({(sel & ~val_mask).sum()} train / {(sel & val_mask).sum()} val), "
              f"{lens[sel].sum()} steps ({lens[sel & ~val_mask].sum()} train)")
    print(f"held-out indices {np.flatnonzero(val_mask).tolist()}")
    print(f"held-out seeds   {seeds[val_mask].tolist()}")
    if args.dry_run:
        return

    t0 = time.time()
    dst = zarr.open_group(out, "w")
    attrs = sources[0][1].attrs.asdict()
    attrs.pop("next_seed", None)
    attrs.update(expert=experts[0] if len(set(experts)) == 1 else "mixed", experts=",".join(sorted(set(experts))),
                 mix_sources=[f"{p}:{n}" for p, _, n in sources], val_like=val_like or "none")
    dst.attrs.update(attrs)

    meta = dst.require_group("meta")
    for key in meta_keys:
        if key == "episode_ends":
            continue
        tmpl = sources[0][1]["meta"][key]
        meta.array(key, np.stack([sources[s][1]["meta"][key][e] for s, e in eps]), chunks=tmpl.chunks,
                   compressor=tmpl.compressor)
    meta.array("episode_ends", np.cumsum(lens), chunks=(1024,))
    meta.array("episode_expert", ep_expert.astype("<U16"), chunks=(1024,))

    data = dst.require_group("data")
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    n_total = int(lens.sum())
    for key in keys:
        tmpl = sources[0][1]["data"][key]
        if key in IMAGE_KEYS:
            data.create_dataset(key, shape=(n_total,) + tmpl.shape[1:], dtype=tmpl.dtype,
                                chunks=(1,) + tmpl.shape[1:], compressor=tmpl.compressor)
        else:
            cols = [sources[s][1]["data"][key][bounds[s][0][e]:bounds[s][1][e]] for s, e in eps]
            data.array(key, np.concatenate(cols), chunks=tmpl.chunks, compressor=tmpl.compressor)

    for key in [k for k in keys if k in IMAGE_KEYS]:
        t1, done = time.time(), 0
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(_copy_images, sources[s][0], out, key, int(bounds[s][0][e]),
                                   int(bounds[s][1][e]), int(o)) for (s, e), o in zip(eps, starts)]
            for f in futures:
                done += f.result()
                rate = done / (time.time() - t1)
                print(f"\r{key}: {done}/{n_total} frames  {rate:.0f} frames/s  ETA {(n_total - done) / rate:.0f}s   ",
                      end="", flush=True)
        print()

    # Spot check: random output frames / rows equal their source.
    rng = np.random.default_rng(0)
    for i in rng.choice(len(eps), size=min(20, len(eps)), replace=False):
        s, e = eps[i]
        a, b = bounds[s][0][e], bounds[s][1][e]
        k = int(rng.integers(b - a))
        for key in keys:
            if not np.array_equal(sources[s][1]["data"][key][a + k], data[key][starts[i] + k]):
                raise RuntimeError(f"{key}: output episode {i} step {k} differs from its source")
        if dst["meta/episode_seed"][i] != sources[s][1]["meta/episode_seed"][e]:
            raise RuntimeError(f"meta: output episode {i} seed differs from its source")
    print(f"20 random episodes: one random step of every array identical to its source")
    print(f"wrote {out}: {len(eps)} episodes, {n_total} steps in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
