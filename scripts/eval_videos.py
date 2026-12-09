"""One MP4 per recorded evaluate rollout: overhead render (from qpos) | recorded wrist camera
[| recorded wrist depth, when the rollouts include data/wrist_depth].

  MUJOCO_GL=osmesa python3 eval_videos.py ROLLOUTS_ZARR SCENE_XML OUT_DIR LABEL

Writes OUT_DIR/ep<demo episode>_<SUCCESS|FAIL>.mp4 at 10 fps (real time). The overhead view is
re-rendered offline with stack_bc.replay's overview camera, in the episode's recorded colours (meta/episode_rgba); the
wrist panel is what the policy actually saw (randomized colours included).
"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "osmesa")
import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import zarr  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from stack_bc.image_codecs import register_image_codecs  # noqa: E402
from stack_bc.replay import render  # noqa: E402

rollouts, scene_xml, out_dir, label = sys.argv[1:5]
register_image_codecs()
root = zarr.open(os.path.expanduser(rollouts), "r")
ends = root["meta/episode_ends"][:]
seeds = root["meta/episode_seed"][:]            # evaluate stores the demo episode index here
success = root["meta/episode_success"][:]
model = mujoco.MjModel.from_xml_path(os.path.expanduser(scene_xml))
os.makedirs(out_dir, exist_ok=True)


def caption(frame, text, ok):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 22], fill=(252, 252, 251))
    draw.text((8, 5), text, fill=(11, 11, 11))
    draw.text((img.width - 70, 5), "SUCCESS" if ok else "FAIL", fill=(12, 120, 12) if ok else (208, 59, 59))
    return np.asarray(img)


has_depth = "wrist_depth" in root["data"]


def depth_panel(mm):
    """uint16 mm (240, 320) -> (480, 640, 3) grey, near = bright over 30-730 mm, invalid = black."""
    d = mm.astype(np.float32)
    g = (255 * (1 - np.clip((d - 30) / 700, 0, 1))).astype(np.uint8)
    g[mm == 0] = 0
    return np.dstack([g] * 3).repeat(2, axis=0).repeat(2, axis=1)


rgba_meta = root["meta/episode_rgba"][:] if "episode_rgba" in root["meta"] else None
only = {int(e) for e in os.environ.get("EPISODES", "").split()}   # optional: re-render just these


def apply_episode_colors(k):
    """The overhead render in the episode's own cube / table / marker colours (meta/episode_rgba,
    randomize.COLOR_SLOTS order), so it matches the recorded wrist camera."""
    from stack_bc.randomize import COLOR_SLOTS
    if rgba_meta is None:
        return
    for (_, mat), rgba in zip(COLOR_SLOTS, rgba_meta[k]):
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat)
        if mid >= 0:
            model.mat_rgba[mid] = rgba


for k, end in enumerate(ends):
    if only and int(seeds[k]) not in only:
        continue
    apply_episode_colors(k)
    start = 0 if k == 0 else int(ends[k - 1])
    qpos = root["data/qpos"][start:int(end)]
    wrist = root["data/wrist_rgb"][start:int(end)]
    depth = root["data/wrist_depth"][start:int(end)] if has_depth else None
    ok, ep = bool(success[k]), int(seeds[k])
    path = os.path.join(out_dir, f"ep{ep:03d}_{'SUCCESS' if ok else 'FAIL'}.mp4")
    with imageio.get_writer(path, fps=10, codec="libx264", quality=8, macro_block_size=8) as w:
        for t, top in enumerate(render(model, qpos, 640, 480)):
            panels = [top, wrist[t].repeat(2, axis=0).repeat(2, axis=1)]
            if depth is not None:
                panels.append(depth_panel(depth[t]))
            frame = np.hstack(panels)
            w.append_data(caption(frame, f"{label} | held-out episode {ep} | t = {t / 10:5.1f} s", ok))
    print(f"{path}: {len(qpos)} ticks")
