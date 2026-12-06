"""Merge a LoRA checkpoint (stack_dp.lora_workspace) into a plain diffusion_policy checkpoint.

  conda activate robodiff
  python ~/ros2_ws/src/Robotic-Manipulation-with-UR-robots/src/stack_bc/scripts/merge_lora.py \
      --ckpt <run>/checkpoints/epoch=0050-....ckpt [--out <run>/checkpoints/merged_epoch=0050.ckpt]

W <- W + (alpha / rank) * B @ A for every adapted layer of BOTH state dicts (model and ema_model), in
float64, then the lora keys are dropped. The output's cfg is the input's with the lora: block removed
and _target_ = stack_dp.finetune_workspace.FinetuneDiffusionUnetHybridWorkspace (the dagger
fine-tune workspace, whose __init__ builds the plain policy), so policy_server.py, run_eval.sh and
run_dagger.sh load it like any other checkpoint. The optimizer state is dropped (it belongs to the
adapter parameters). With --scale S the adapters are merged at S x their trained strength
(S = 0 gives back the base exactly; useful for interpolation probes).

Pure tensor work: no model is built, no GPU is needed. Pickles (_output_dir etc.) are kept.
"""

import argparse
import os
import sys

import dill
import torch
from omegaconf import OmegaConf

DEFAULT_STACK_DP_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "dp")
PLAIN_WORKSPACE = "stack_dp.finetune_workspace.FinetuneDiffusionUnetHybridWorkspace"


def merge_payload(payload, scale_mult=1.0):
    from stack_dp import lora
    cfg = payload["cfg"]
    if "lora" not in cfg:
        raise SystemExit("not a LoRA checkpoint (its cfg has no lora: block)")
    _, rank, alpha, _, _, _ = lora.lora_settings(cfg.lora)
    scale = scale_mult * alpha / rank
    sds = {}
    for key, sd in payload["state_dicts"].items():
        if key == "optimizer":
            continue
        n = sum(1 for k in sd if k.endswith(".lora_A.weight"))
        sds[key] = lora.merge_state_dict(sd, scale)
        print(f"[merge] {key}: merged {n} adapted layers (scale {scale:g})")
    new_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    OmegaConf.set_struct(new_cfg, False)
    lora_block = OmegaConf.to_container(new_cfg.lora)
    del new_cfg["lora"]
    new_cfg._target_ = PLAIN_WORKSPACE
    new_cfg.merged_from_lora = {**lora_block, "scale_mult": scale_mult}
    return {"cfg": new_cfg, "state_dicts": sds, "pickles": payload.get("pickles", {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="LoRA checkpoint (training output)")
    parser.add_argument("--out", help="default: merged_<ckpt name> next to it")
    parser.add_argument("--scale", type=float, default=1.0, help="multiplier on the adapters' alpha/rank")
    parser.add_argument("--stack-dp-root", default=DEFAULT_STACK_DP_ROOT)
    args = parser.parse_args()
    sys.path.insert(0, os.path.abspath(args.stack_dp_root))

    payload = torch.load(open(args.ckpt, "rb"), pickle_module=dill, map_location="cpu")
    merged = merge_payload(payload, args.scale)
    out = args.out or os.path.join(os.path.dirname(args.ckpt), "merged_" + os.path.basename(args.ckpt))
    with open(out, "wb") as f:
        torch.save(merged, f, pickle_module=dill)
    print(f"[merge] wrote {out}")


if __name__ == "__main__":
    main()
