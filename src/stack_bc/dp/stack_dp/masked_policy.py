"""DiffusionUnetHybridImagePolicy whose denoising loss is restricted to labelled action steps.

DAgger windows (stack_image_dataset extra_zarr_paths) carry batch["action_mask"] (B, horizon): 1 where
the action is an expert label, 0 where the policy itself drove (its action is not a target). The
loss is the parent's epsilon MSE, averaged over the labelled (step, dim) elements only; for batches
without a mask, or with all ones (the demos), it equals the parent's loss exactly. Inference
(predict_action) is untouched, so checkpoints load and serve like the parent's (policy_server.py).
"""

import torch
import torch.nn.functional as F

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.policy.diffusion_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy


class MaskedDiffusionUnetHybridImagePolicy(DiffusionUnetHybridImagePolicy):
    def compute_loss(self, batch):
        if "action_mask" not in batch:
            return super().compute_loss(batch)
        step_mask = batch["action_mask"].float()                     # (B, T)
        nobs = self.normalizer.normalize(batch["obs"])
        nactions = self.normalizer["action"].normalize(batch["action"])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory
        if self.obs_as_global_cond:
            this_nobs = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            global_cond = nobs_features.reshape(batch_size, -1)
        else:
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()

        condition_mask = self.mask_generator(trajectory.shape)
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                  (trajectory.shape[0],), device=trajectory.device).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = cond_data[condition_mask]
        pred = self.model(noisy_trajectory, timesteps, local_cond=local_cond, global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == "epsilon":
            target = noise
        elif pred_type == "sample":
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        weight = loss_mask.type(pred.dtype) * step_mask[:, :, None]
        loss = F.mse_loss(pred, target, reduction="none") * weight
        return loss.sum() / weight.sum().clamp(min=1.0)
