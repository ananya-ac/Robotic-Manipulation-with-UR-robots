"""LoRA fine-tuning workspace: a frozen base policy + trainable low-rank adapters (stack_dp.lora).

cfg.lora (see dp/config/train_stack_station_lora.yaml):
  targets      presets ("unet", "encoder") and / or regexes over module names
  rank, alpha  adapter rank and scale (scale = alpha / rank); dropout on the adapter input
  train_norm   "none" | "encoder" | "all": also train GroupNorm affine (encoder only / everywhere)
  extra_regex  also train the parameters whose names match (null = none)

Structure is set up in __init__, so every path that builds the workspace from a checkpoint's cfg
gets the same modules and can load the checkpoint's own payload:
  - training resume from latest.ckpt (the parent's run())
  - policy_server.py / load_policy (workspace(cfg) + load_payload) - an UNMERGED LoRA checkpoint
    serves as is; scripts/merge_lora.py makes a plain one
  1. the parent builds model, ema_model (deepcopy) and an optimizer over all parameters
  2. inject adapters into model, freeze the base, ema_model = deepcopy(model)
  3. rebuild the optimizer over the trainable parameters only (the base gets no Adam state)
The base weights are loaded in run() (not __init__, like FinetuneDiffusionUnetHybridWorkspace), from
training.init_ckpt (training.init_from: "ema" or "model"), into model and ema_model with only the
adapter keys missing; a run directory that already holds latest.ckpt resumes instead.

The EMA (diffusion_policy EMAModel) copies parameters that do not require grad, so the frozen base
stays bit-identical in ema_model; only the adapters are averaged.
"""

import copy

import dill
import hydra
import torch

from stack_dp import lora
from stack_dp.finetune_workspace import FinetuneDiffusionUnetHybridWorkspace


def base_state_dict(init, source="ema"):
    payload = torch.load(open(init, "rb"), pickle_module=dill, map_location="cpu")
    sds = payload["state_dicts"]
    if source == "ema" and "ema_model" in sds:
        return sds["ema_model"]
    if source in ("ema", "model"):
        return sds["model"]
    raise ValueError(f"training.init_from must be 'ema' or 'model', not {source!r}")


class LoRADiffusionUnetHybridWorkspace(FinetuneDiffusionUnetHybridWorkspace):
    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        targets, rank, alpha, dropout, train_norm, extra = lora.lora_settings(cfg.lora)
        lora.inject(self.model, targets, rank=rank, alpha=alpha, dropout=dropout)
        self.trainable = lora.mark_trainable(self.model, train_norm=train_norm, extra_regex=extra)
        if self.ema_model is not None:
            self.ema_model = copy.deepcopy(self.model)
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=params)
        n_train = sum(p.numel() for p in params)
        n_all = sum(p.numel() for p in self.model.parameters())
        print(f"[lora] trainable {n_train:,} / {n_all:,} params ({100 * n_train / n_all:.2f}%), "
              f"{len(self.trainable)} tensors", flush=True)

    def run(self):
        init = self.cfg.training.get("init_ckpt", None)
        resuming = self.cfg.training.resume and self.get_checkpoint_path().is_file()
        if resuming:
            print(f"[lora] {self.get_checkpoint_path()} exists: resuming the adapter fine-tune", flush=True)
        elif init:
            sd = base_state_dict(init, self.cfg.training.get("init_from", "ema"))
            lora.load_base(self.model, sd)
            if self.ema_model is not None:
                self.ema_model.load_state_dict(self.model.state_dict())
            print(f"[lora] base = {init}", flush=True)
        else:
            raise ValueError("LoRA fine-tuning needs training.init_ckpt (the frozen base policy)")
        # skip FinetuneDiffusionUnetHybridWorkspace.run (it would strict-load init_ckpt)
        return super(FinetuneDiffusionUnetHybridWorkspace, self).run()
