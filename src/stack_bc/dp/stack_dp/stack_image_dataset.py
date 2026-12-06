"""Wrist-image dataset for the UR5e cube-stacking task (stack_bc collect --wrist-images).

Zarr layout (ReplayBuffer format, written by stack_bc.recorder):
  data/wrist_rgb   (T, 240, 320, 3) uint8 : wrist camera RGB at each 10 Hz tick (JPEG 2000)
  data/front_rgb   (T, 240, 320, 3) uint8 : DP-paper station only (collect --front-images): the fixed
                                            front camera, the paper's second policy view (JPEG 2000)
  data/wrist_depth (T, 240, 320) uint16   : wrist depth in mm from the same render (0 = invalid);
                                            live (collect --wrist-depth) or backfill_depth.py
  data/state       (T, 37)                : proprio = the first 10 dims: EE pos(3) + EE rot6d(6)
                                            + measured gripper width(1); the cube poses after it
                                            are NOT given to image policies
  data/action      (T, 10)                : desired EE pos(3) + desired EE rot6d(6) + desired width(1)
  meta/episode_ends, meta/episode_success

Observation keys (chosen by the task config's shape_meta; one dataset serves every variant):
  wrist         rgb (3, H, W) the last n_obs_steps wrist frames
  proprio       low_dim (10)  state[:, :10] for the same steps
  wrist_context rgb (3, H, W) optional: the episode's frame 0 (the overview at task.SCAN_Q),
                              repeated for every obs step                  (overview + context)
  wrist_depth   rgb (1, H, W) depth, stack_dp.depth.depth_unit -> [0, 1]   (depth variants B, C)
  wrist_rgbd    rgb (4, H, W) RGB + depth stacked as one image              (depth variant A)
  front         rgb (3, H, W) the last n_obs_steps front-camera frames       (DP-paper station)
"rgb" is diffusion_policy's type for any image key (it routes the key to an image encoder).

Images are copied into memory still compressed (zarr MemoryStore, no recompression) and decoded per
sample, as diffusion_policy's real-world datasets do. Normalization: image keys (colour and depth
alike, already in [0, 1]) by the image range normalizer; proprio and action range-scaled to [-1, 1]
except rot6d dims (identity), as stack_lowdim_dataset.

DAgger aggregation (stack_bc.dagger rollouts; extra_zarr_paths):
  extra_zarr_paths  further datasets (each with data/label_mask) sampled alongside zarr_path, every
                    one in its own in-memory ReplayBuffer (images stay compressed; no re-encoding)
  label windows     from an extra dataset only windows whose CURRENT step (n_obs_steps - 1) is an
                    expert label are sampled, so the observation history may come from the policy's
                    own states (that is the point) while the action targets are the expert's; each
                    sample carries "action_mask" (horizon,) = label_mask of its action steps (all
                    ones for zarr_path), which stack_dp.masked_policy multiplies into the loss
  extra_repeat      each extra dataset's windows are listed this many times per epoch (oversampling
                    the scarce corrections against the 300 demos); extras are train-only (validation
                    stays zarr_path's val split), and their episode_success is ignored
  normalizer_ckpt   a diffusion_policy checkpoint whose normalizer get_normalizer() returns instead of
                    fitting one: fine-tuning keeps the input / output scales the weights were trained
                    under (stack_dp.finetune_workspace)

relative_action=True: each window's action chunk is expressed relative to the measured tip pose
(proprio) at its current observation step, n_obs_steps - 1 (stack_dp.relative); the normalizer is
fit on those relative chunks. Proprio stays absolute. policy_server.py converts the predictions back
around the proprio it is sent, so the eval client is unchanged.
"""

import copy
from typing import Dict

import numpy as np
import torch
import zarr

from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
from diffusion_policy.common.normalize_util import get_image_range_normalizer
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, downsample_mask, get_val_mask
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer

from stack_dp.depth import depth_unit
from stack_dp.relative import all_relative_windows, to_relative
from stack_dp.stack_lowdim_dataset import ACTION_ROT6D_DIMS, _range_except

register_codecs(verbose=False)

PROPRIO_DIM = 10
PROPRIO_ROT6D_DIMS = list(range(3, 9))
RGB_ARRAY = "wrist_rgb"           # zarr arrays
DEPTH_ARRAY = "wrist_depth"
# Other camera views: obs key -> zarr array, each read and decoded like wrist_rgb.
VIEW_ARRAYS = {"front": "front_rgb"}
OBS_IMAGE_KEYS = ("wrist", "wrist_context", "wrist_depth", "wrist_rgbd") + tuple(VIEW_ARRAYS)
OBS_LOWDIM_KEYS = ("proprio",)
NEEDS_RGB = {"wrist", "wrist_context", "wrist_rgbd"}
NEEDS_DEPTH = {"wrist_depth", "wrist_rgbd"}


def rgb_chw(frames):
    """(..., H, W, 3) uint8 -> (..., 3, H, W) float32 in [0, 1]."""
    return np.moveaxis(frames, -1, -3).astype(np.float32) / 255.0


class StackImageDataset(BaseImageDataset):
    def __init__(self,
                 shape_meta: dict,
                 zarr_path,
                 horizon=1,
                 pad_before=0,
                 pad_after=0,
                 n_obs_steps=None,
                 seed=42,
                 val_ratio=0.0,
                 max_train_episodes=None,
                 relative_action=False,
                 extra_zarr_paths=None,
                 extra_repeat=1,
                 normalizer_ckpt=None):
        super().__init__()
        self.normalizer_ckpt = normalizer_ckpt
        if relative_action and n_obs_steps is None:
            raise ValueError("relative_action needs n_obs_steps (the reference is the last obs step)")
        self.relative_action = relative_action
        obs_meta = shape_meta["obs"]
        unknown = set(obs_meta) - set(OBS_IMAGE_KEYS) - set(OBS_LOWDIM_KEYS)
        if unknown:
            raise ValueError(f"unsupported obs keys {sorted(unknown)}; expected {OBS_IMAGE_KEYS + OBS_LOWDIM_KEYS}")
        if "proprio" not in obs_meta or not ({"wrist", "wrist_rgbd"} | set(VIEW_ARRAYS)) & set(obs_meta):
            raise ValueError(f"shape_meta.obs needs 'proprio' and one of wrist, wrist_rgbd, {', '.join(VIEW_ARRAYS)}")
        self.obs_keys = [k for k in OBS_IMAGE_KEYS if k in obs_meta]
        arrays = ["state", "action"]
        if NEEDS_RGB & set(obs_meta):
            arrays.append(RGB_ARRAY)
        if NEEDS_DEPTH & set(obs_meta):
            arrays.append(DEPTH_ARRAY)
            if DEPTH_ARRAY not in zarr.open(zarr_path, "r")["data"]:
                raise ValueError(f"{zarr_path} has no data/{DEPTH_ARRAY}: record with collect --wrist-depth "
                                 "or add it with python3 -m stack_bc.backfill_depth")
        root = zarr.open(zarr_path, "r")
        for key, array in VIEW_ARRAYS.items():
            if key in obs_meta:
                if array not in root["data"]:
                    raise ValueError(f"{zarr_path} has no data/{array}: record in the station world with "
                                     "collect --wrist-images --front-images")
                arrays.append(array)
        self.arrays = arrays

        self.replay_buffer = ReplayBuffer.copy_from_path(zarr_path, store=zarr.MemoryStore(), keys=arrays)
        n_episodes = self.replay_buffer.n_episodes
        success = np.ones(n_episodes, dtype=bool)
        if "episode_success" in self.replay_buffer.meta:
            success = np.asarray(self.replay_buffer.meta["episode_success"][:], dtype=bool)
        val_mask = get_val_mask(n_episodes=n_episodes, val_ratio=val_ratio, seed=seed) & success
        train_mask = downsample_mask(mask=~val_mask & success, max_n=max_train_episodes, seed=seed)

        # Only the first n_obs_steps of images / proprio in a window are used: don't decode the rest.
        key_first_k = {k: n_obs_steps for k in arrays if k != "action"} if n_obs_steps is not None else {}
        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, sequence_length=horizon, pad_before=pad_before,
            pad_after=pad_after, keys=arrays, key_first_k=key_first_k, episode_mask=train_mask)

        self.episode_ends = np.asarray(self.replay_buffer.episode_ends[:])
        if "wrist_context" in obs_meta:
            starts = np.concatenate([[0], self.episode_ends[:-1]])
            self.context_frames = np.stack([self.replay_buffer[RGB_ARRAY][int(s)] for s in starts])  # (E, H, W, 3)
        self.key_first_k = key_first_k
        self.train_mask = train_mask
        self.val_mask = val_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        self.n_obs_steps = n_obs_steps

        # Sources: 0 = zarr_path, then the DAgger extras; each (replay buffer, sampler, episode ends,
        # context frames or None, labelled). _index rows: (source, window index in its sampler).
        self.sources = [(self.replay_buffer, self.sampler, self.episode_ends,
                         getattr(self, "context_frames", None), False)]
        for path in extra_zarr_paths or []:
            self.sources.append(self._extra_source(path, obs_meta))
        rows = [np.column_stack([np.zeros(len(self.sampler), np.int64), np.arange(len(self.sampler))])]
        for k, src in enumerate(self.sources[1:], start=1):
            r = np.column_stack([np.full(len(src[1]), k, np.int64), np.arange(len(src[1]))])
            rows.append(np.tile(r, (int(extra_repeat), 1)))
        self._index = np.concatenate(rows).reshape(-1, 2)

    def _extra_source(self, path, obs_meta):
        """A DAgger dataset: all its episodes, windows restricted to labelled current steps."""
        root = zarr.open(path, "r")
        if "label_mask" not in root["data"]:
            raise ValueError(f"{path} has no data/label_mask (not a stack_bc.dagger dataset)")
        missing = [a for a in self.arrays if a not in root["data"]]
        if missing:
            raise ValueError(f"{path} lacks data/{missing}")
        keys = self.arrays + ["label_mask"]
        rb = ReplayBuffer.copy_from_path(path, store=zarr.MemoryStore(), keys=keys)
        sampler = SequenceSampler(replay_buffer=rb, sequence_length=self.horizon, pad_before=self.pad_before,
                                  pad_after=self.pad_after, keys=keys, key_first_k=self.key_first_k,
                                  episode_mask=np.ones(rb.n_episodes, dtype=bool))
        label = np.asarray(rb["label_mask"][:], dtype=bool)
        cur = self.n_obs_steps - 1 if self.n_obs_steps is not None else 0
        idx = sampler.indices      # (N, 4): buffer_start, buffer_end, sample_start, sample_end
        buf_cur = np.clip(idx[:, 0] + cur - idx[:, 2], idx[:, 0], idx[:, 1] - 1)
        sampler.indices = idx[label[buf_cur]]
        ends = np.asarray(rb.episode_ends[:])
        context = None
        if "wrist_context" in obs_meta:
            starts = np.concatenate([[0], ends[:-1]])
            context = np.stack([rb[RGB_ARRAY][int(s)] for s in starts])
        print(f"[StackImageDataset] {path}: {rb.n_episodes} episodes, {int(label.sum())}/{len(label)} labelled "
              f"ticks, {len(sampler)} windows", flush=True)
        return rb, sampler, ends, context, True

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, sequence_length=self.horizon, pad_before=self.pad_before,
            pad_after=self.pad_after, keys=self.arrays, key_first_k=self.key_first_k,
            episode_mask=self.val_mask)
        val_set.train_mask = self.val_mask
        val_set.sources = [(self.replay_buffer, val_set.sampler, self.episode_ends,
                            getattr(self, "context_frames", None), False)]
        val_set._index = np.column_stack([np.zeros(len(val_set.sampler), np.int64), np.arange(len(val_set.sampler))])
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        if self.normalizer_ckpt:
            return load_ckpt_normalizer(self.normalizer_ckpt)
        normalizer = LinearNormalizer()
        actions = self.replay_buffer["action"][:]
        if self.relative_action:
            actions = all_relative_windows(actions, self.replay_buffer["state"][:, :PROPRIO_DIM], self.episode_ends,
                                           self.n_obs_steps, self.horizon)
        extra = []
        for rb, _, ends, _, _ in self.sources[1:]:
            label = np.asarray(rb["label_mask"][:], dtype=bool)
            a = rb["action"][:]
            if self.relative_action:      # rows ordered (current step, horizon): keep labelled current steps
                a = all_relative_windows(a, rb["state"][:, :PROPRIO_DIM], ends, self.n_obs_steps, self.horizon)
                extra.append(a.reshape(len(label), self.horizon, -1)[label].reshape(-1, a.shape[-1]))
            else:
                extra.append(a[label])
        if extra:
            actions = np.concatenate([actions] + extra)
        normalizer["action"] = _range_except(actions, ACTION_ROT6D_DIMS)
        normalizer["proprio"] = _range_except(self.replay_buffer["state"][:, :PROPRIO_DIM], PROPRIO_ROT6D_DIMS)
        for key in self.obs_keys:
            normalizer[key] = get_image_range_normalizer()
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer["action"][:])

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        source, local = (int(v) for v in self._index[idx])
        _, sampler, episode_ends, context_frames, labelled = self.sources[source]
        sample = sampler.sample_sequence(local)
        T_slice = slice(self.n_obs_steps)          # all steps when n_obs_steps is None
        obs = {"proprio": sample["state"][T_slice, :PROPRIO_DIM].astype(np.float32)}       # (To, 10)
        rgb = rgb_chw(sample[RGB_ARRAY][T_slice]) if RGB_ARRAY in sample else None          # (To, 3, H, W)
        depth = depth_unit(sample[DEPTH_ARRAY][T_slice])[:, None] if DEPTH_ARRAY in sample else None  # (To, 1, H, W)
        if "wrist" in self.obs_keys:
            obs["wrist"] = rgb
        if "wrist_depth" in self.obs_keys:
            obs["wrist_depth"] = depth
        if "wrist_rgbd" in self.obs_keys:
            obs["wrist_rgbd"] = np.concatenate([rgb, depth], axis=1)                         # (To, 4, H, W)
        for key, array in VIEW_ARRAYS.items():
            if key in self.obs_keys:
                obs[key] = rgb_chw(sample[array][T_slice])                                    # (To, 3, H, W)
        if "wrist_context" in self.obs_keys:
            # The window's episode: its first buffer index lies inside it (padding repeats inside too).
            buffer_start = sampler.indices[local][0]
            episode = int(np.searchsorted(episode_ends, buffer_start, side="right"))
            frame = rgb_chw(context_frames[episode])
            obs["wrist_context"] = np.repeat(frame[None], len(obs["proprio"]), axis=0)     # (To, 3, H, W)
        action = sample["action"].astype(np.float32)
        if self.relative_action:      # relative to the measured pose at the current obs step
            action = to_relative(action, obs["proprio"][-1])
        # action_mask: which action steps are training targets (DAgger: expert-labelled ones only)
        mask = sample["label_mask"].astype(np.float32) if labelled else np.ones(len(action), np.float32)
        data = {"obs": obs, "action": action, "action_mask": mask}
        return dict_apply(data, torch.from_numpy)


def load_ckpt_normalizer(path):
    """The LinearNormalizer stored in a diffusion_policy checkpoint (its EMA model's, else the model's)."""
    import dill
    payload = torch.load(open(path, "rb"), pickle_module=dill, map_location="cpu")
    sds = payload["state_dicts"]
    sd = sds["ema_model"] if "ema_model" in sds else sds["model"]
    prefix = "normalizer."
    normalizer = LinearNormalizer()
    normalizer.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
    return normalizer
