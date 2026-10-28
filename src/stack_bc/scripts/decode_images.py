"""Copy a stack_bc dataset with its JPEG 2000 image arrays re-stored as lossless Blosc LZ4.

Image datasets keep frames compressed in RAM and decode them per sample (stack_image_dataset.py).
With JPEG 2000 that decode (~10 ms per 240x320 frame, 2 frames per sample) bottlenecks training;
LZ4 decodes in ~0.1 ms. The output holds the exact pixels JPEG 2000 decoding yields today (decoded
once here, then stored losslessly), so training inputs are unchanged - point task.dataset.zarr_path
at the output. Non-image arrays, meta and attrs are copied as they are.

Runs in the robodiff env (diffusion_policy's codecs decode the source):

  conda activate robodiff
  python decode_images.py ~/data/stack_bc/expert_300_rgb.zarr ~/.cache/stack_bc/expert_300_rgb_lz4.zarr
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import zarr
from numcodecs import Blosc

IMAGE_KEYS = ("wrist_rgb", "front_rgb")   # JPEG 2000 arrays written by stack_bc.recorder (front: station world)
LZ4 = Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE)
BLOCK = 512   # frames per worker task


def _setup(dp_root):
    sys.path.insert(0, os.path.expanduser(dp_root))
    from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
    register_codecs(verbose=False)


def _convert_block(src, dst, key, start, stop):
    frames = zarr.open(src, "r")["data"][key][start:stop]       # JPEG 2000 decode
    zarr.open(dst, "r+")["data"][key][start:stop] = frames       # LZ4 encode, one frame per chunk
    return stop - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--dp-root", default="~/diffusion_policy", help="diffusion_policy checkout (codecs)")
    args = parser.parse_args()
    src, dst = os.path.expanduser(args.src), os.path.expanduser(args.dst)
    if os.path.exists(dst):
        parser.error(f"{dst} exists - remove it first")
    _setup(args.dp_root)

    s = zarr.open(src, "r")
    d = zarr.open_group(dst, "w")
    d.attrs.update(s.attrs.asdict())
    zarr.copy_all(s["meta"], d.require_group("meta"))
    data = d.require_group("data")
    for key, arr in s["data"].arrays():
        if key in IMAGE_KEYS:
            data.create_dataset(key, shape=arr.shape, dtype=arr.dtype, chunks=(1,) + arr.shape[1:],
                                compressor=LZ4)
        else:
            zarr.copy(arr, data, name=key)

    for key in IMAGE_KEYS:
        if key not in s["data"]:
            continue
        n = s["data"][key].shape[0]
        blocks = [(i, min(i + BLOCK, n)) for i in range(0, n, BLOCK)]
        t0, done = time.time(), 0
        with ProcessPoolExecutor(args.workers, initializer=_setup, initargs=(args.dp_root,)) as pool:
            futures = [pool.submit(_convert_block, src, dst, key, a, b) for a, b in blocks]
            for f in futures:
                done += f.result()
                rate = done / (time.time() - t0)
                print(f"\r{key}: {done}/{n} frames  {rate:.0f} frames/s  "
                      f"ETA {(n - done) / rate:.0f}s   ", end="", flush=True)
        print()

    # Spot check: converted frames equal the JPEG 2000 decode, bit for bit.
    rng = np.random.default_rng(0)
    for key in IMAGE_KEYS:
        if key in s["data"]:
            idx = rng.choice(s["data"][key].shape[0], size=min(50, s["data"][key].shape[0]), replace=False)
            for i in idx:
                if not np.array_equal(s["data"][key][int(i)], d["data"][key][int(i)]):
                    raise RuntimeError(f"{key}[{i}] differs after conversion")
            print(f"{key}: {len(idx)} random frames identical to the JPEG 2000 decode")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
