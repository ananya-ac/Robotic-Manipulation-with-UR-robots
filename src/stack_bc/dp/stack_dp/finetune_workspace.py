"""TrainDiffusionUnetHybridWorkspace that starts from an existing checkpoint's weights (DAgger fine-tuning).

training.init_ckpt: the checkpoint to start from (e.g. expert_300_station_v2_rel/checkpoints/epoch=0599.ckpt).
training.init_from: "ema" (default: the EMA weights, i.e. the policy that was evaluated and that
collected the DAgger data) or "model" (the raw training weights).
Both the model and the EMA model start from those weights; the optimizer, lr schedule, epoch and
global step start fresh (the config's lr / warmup / num_epochs). Pair it with the dataset's
normalizer_ckpt = the same checkpoint so the normalizer stays the one the weights were trained with.

The weights are loaded in run(), not __init__: policy_server.py (and create_from_checkpoint)
build the workspace from a checkpoint's cfg and then load that checkpoint's own payload, which must
not touch init_ckpt. When the run directory already holds latest.ckpt (an interrupted fine-tune),
init_ckpt is skipped and the parent resumes from latest.ckpt.
"""

import dill
import torch

from diffusion_policy.workspace.train_diffusion_unet_hybrid_workspace import TrainDiffusionUnetHybridWorkspace


def load_init_weights(workspace, init, source="ema"):
    payload = torch.load(open(init, "rb"), pickle_module=dill, map_location="cpu")
    sds = payload["state_dicts"]
    if source == "ema" and "ema_model" in sds:
        sd = sds["ema_model"]
    elif source in ("ema", "model"):
        sd = sds["model"]
    else:
        raise ValueError(f"training.init_from must be 'ema' or 'model', not {source!r}")
    workspace.model.load_state_dict(sd)
    if workspace.ema_model is not None:
        workspace.ema_model.load_state_dict(sd)
    print(f"[finetune] model + EMA initialised from {init} ({source} weights)", flush=True)


class FinetuneDiffusionUnetHybridWorkspace(TrainDiffusionUnetHybridWorkspace):
    def run(self):
        init = self.cfg.training.get("init_ckpt", None)
        resuming = self.cfg.training.resume and self.get_checkpoint_path().is_file()
        if init and not resuming:
            load_init_weights(self, init, self.cfg.training.get("init_from", "ema"))
        elif resuming:
            print(f"[finetune] {self.get_checkpoint_path()} exists: resuming the fine-tune", flush=True)
        return super().run()
