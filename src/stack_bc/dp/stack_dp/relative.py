"""Relative action chunks (dataset relative_action=True; the authors' UMI representation).

An action (10) = tip pos(3) + rot6d(6) + gripper width(1), absolute in the world. Relative to a
reference pose - the MEASURED tip pose at the chunk's current observation step - it becomes
  pos:   p - p_ref                (world-aligned offset: "down" stays world -z)
  rot6d: of R_ref^T R             (rotation relative to the current orientation)
  width: unchanged (absolute)
Every pose of a chunk shares the one reference, so within a chunk this is still position control
(no step-to-step accumulation, unlike the per-step velocity actions the DP paper found worse); only
the anchor moves from the world to the robot's current pose. A policy that misjudges its own
position then still commands the right MOTION, instead of re-anchoring to a wrong absolute pose.

rot6d = first two ROWS of the rotation matrix, Gram-Schmidt on rows to decode - exactly
stack_bc.rotations (pytorch3d convention). numpy only: imported by the dataset (robodiff env) and
the policy server.
"""

import numpy as np


def rot6d_to_matrix(d6):
    """(..., 6) -> (..., 3, 3)."""
    d6 = np.asarray(d6, dtype=np.float64)
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.linalg.norm(a1, axis=-1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=-1, keepdims=True)
    return np.stack([b1, b2, np.cross(b1, b2)], axis=-2)


def matrix_to_rot6d(R):
    """(..., 3, 3) -> (..., 6)."""
    R = np.asarray(R)
    return R[..., :2, :].reshape(*R.shape[:-2], 6)


def to_relative(action, ref):
    """action (..., T, 10) absolute -> relative to ref (..., 10) (a proprio row: pos, rot6d, width)."""
    action = np.asarray(action, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)[..., None, :]
    R_ref = rot6d_to_matrix(ref[..., 3:9])
    R = rot6d_to_matrix(action[..., 3:9])
    out = action.copy()
    out[..., :3] = action[..., :3] - ref[..., :3]
    out[..., 3:9] = matrix_to_rot6d(np.swapaxes(R_ref, -1, -2) @ R)
    return out.astype(np.float32)


def to_absolute(action, ref):
    """Inverse of to_relative."""
    action = np.asarray(action, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)[..., None, :]
    R_ref = rot6d_to_matrix(ref[..., 3:9])
    R = rot6d_to_matrix(action[..., 3:9])
    out = action.copy()
    out[..., :3] = action[..., :3] + ref[..., :3]
    out[..., 3:9] = matrix_to_rot6d(R_ref @ R)
    return out.astype(np.float32)


def all_relative_windows(actions, proprio, episode_ends, n_obs_steps, horizon):
    """Every training window's relative action chunk, for the normalizer: (N * horizon, 10). For
    each current step t of each episode, the window's actions t-(To-1) .. t-(To-1)+horizon-1 (edge
    steps repeated, as SequenceSampler pads), relative to proprio[t]."""
    chunks, start = [], 0
    offsets = np.arange(horizon) - (n_obs_steps - 1)
    for end in np.asarray(episode_ends):
        t = np.arange(start, end)
        idx = np.clip(t[:, None] + offsets[None, :], start, end - 1)
        chunks.append(to_relative(actions[idx], proprio[t]).reshape(-1, actions.shape[-1]))
        start = end
    return np.concatenate(chunks)
