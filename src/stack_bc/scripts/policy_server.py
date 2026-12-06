"""Serve a trained diffusion_policy checkpoint to the ROS-side eval client (stack_bc.evaluate).

Runs in the `robodiff` conda env (torch + diffusion_policy), separate from the ROS venv:

  conda activate robodiff
  python ~/ur_ws_jazzy/src/stack_bc/scripts/policy_server.py \
      --ckpt ~/diffusion_policy/data/outputs/overfit_stack/checkpoints/latest.ckpt [--port 5555]

--dp-root (default ~/diffusion_policy) and --stack-dp-root (this repo's src/stack_bc/dp) are put on
sys.path so the checkpoint's classes import from anywhere (depth checkpoints of the cross-attention
variant reference stack_dp.vision): running `python <script>` only adds the SCRIPT's directory to
sys.path, not the cwd.

Protocol (ZMQ REQ/REP on localhost, pickled dicts - local and trusted only):
  {"cmd": "info"}               -> {"n_obs_steps", "n_action_steps", "horizon", "obs_dim", "action_dim",
                                    "obs_keys", "inputs", "inference_steps", "ckpt"}
  {"cmd": "reset"}              -> {"ok": True}   start of episode: clears recurrent state (LSTM-GMM)
  {"cmd": "reset", "guide": [(4x4, (3,))...]}     ... and, with --guide clearance, sets this episode's
                                   obstacle boxes (stack_bc.clutter.obstacle_boxes); replies add
                                   "guided": bool, and every "act" reply then carries "guide": stats
                                   (stack_dp.guidance.GuideStats.as_dict: fired steps, max displacement,
                                   final J / min clearance, ms)
  {"cmd": "act", "obs": ...}    -> {"action": (Ta, action_dim) float32, "latency_s": float,
                                    "action_pred": (Tp - To + 1, action_dim) float32 (diffusion policies)}
    low-dim checkpoints: "obs" = (To, obs_dim) float32; info["obs_keys"] / ["inputs"] are None
    image checkpoints (cfg has shape_meta; stack_wrist_image / _context_image / depth variants):
      info["obs_keys"] = the checkpoint's keys ({key: {"shape", "type"}}); info["inputs"] = the RAW
      inputs to send, "obs" = {input: array}:
        wrist, wrist_context  (To, H, W, 3) uint8 RGB, as recorded (data/wrist_rgb)
        front                 (To, H, W, 3) uint8 RGB, station front camera (data/front_rgb)
        wrist_depth           (To, H, W) uint16 mm, as recorded (data/wrist_depth)
        proprio               (To, 10) float32 (spaces.state_vector(snap)[:10])
      The server builds the checkpoint's keys from them exactly as stack_image_dataset does
      (wrist_rgbd = RGB + depth stacked; depth via stack_dp.depth.depth_unit). info["obs_dim"] is None.
"action" is the policy's executable slice (predictions To-1 .. To-1+Ta, un-normalized), i.e.
exactly what the paper executes before re-planning. "action_pred" continues it to the end of the
prediction horizon (its first Ta rows equal "action"); evaluate --latency-comp uses the extra rows to
keep the arm moving while the next chunk is being inferred.
--warm-start S: each chunk's denoising starts from the previous prediction advanced by Ta steps,
noised to S x the chain, instead of from pure noise (the paper's warm start, Sec 2; no retraining:
the model denoises from any level). "reset" makes the next query cold again; replies carry
"warm": bool. Works for both the diffusion policy
(To=2, Ta=8) and the LSTM-GMM baseline (To=1, Ta=1, stateful - hence "reset"; no "action_pred").
"""

import argparse
import os
import sys
import time

import dill
import hydra
import numpy as np
import torch
import zmq
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)
DEFAULT_DP_ROOT = os.path.expanduser("~/diffusion_policy")
DEFAULT_STACK_DP_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "dp")
depth_unit = None   # stack_dp.depth.depth_unit, imported in main() once --stack-dp-root is on sys.path


def load_policy(ckpt_path, device, use_ema=True):
    payload = torch.load(open(ckpt_path, "rb"), pickle_module=dill)
    cfg = payload["cfg"]
    workspace = hydra.utils.get_class(cfg._target_)(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    has_ema = getattr(cfg.training, "use_ema", False) and getattr(workspace, "ema_model", None) is not None
    policy = workspace.ema_model if (use_ema and has_ema) else workspace.model
    # Not chained: RobomimicLowdimPolicy.to() (LSTM-GMM) returns None instead of self.
    policy.to(device)
    policy.eval()
    return policy, cfg


def obs_spec(cfg):
    """{key: {"shape": tuple, "type": "rgb" | "low_dim"}} for image checkpoints, None for low-dim."""
    if "shape_meta" not in cfg:
        return None
    return {k: {"shape": tuple(v.shape), "type": v.get("type", "low_dim")} for k, v in cfg.shape_meta.obs.items()}


# Checkpoint image keys -> the raw client inputs they are built from (stack_image_dataset's keys).
# Raw inputs: "wrist" / "wrist_context" (To, H, W, 3) uint8 RGB, "wrist_depth" (To, H, W) uint16 mm.
KEY_INPUTS = {"wrist": ("wrist",), "wrist_context": ("wrist_context",), "wrist_depth": ("wrist_depth",),
              "front": ("front",),   # DP-paper station front camera (data/front_rgb), as recorded
              "wrist_rgbd": ("wrist", "wrist_depth")}


def required_inputs(spec):
    """The raw keys a client must send for this checkpoint (low_dim keys are sent as they are)."""
    keys = set()
    for key, s in spec.items():
        keys.update(KEY_INPUTS.get(key, (key,)) if s["type"] == "rgb" else (key,))
    return sorted(keys)


def _rgb(a, key, n, h, w):
    if a.shape != (n, h, w, 3) or a.dtype != np.uint8:
        raise ValueError(f"{key}: got {a.shape} {a.dtype}, expected ({n}, {h}, {w}, 3) uint8")
    return np.moveaxis(a, -1, 1).astype(np.float32) / 255.0                    # (n, 3, h, w), as the dataset


def _depth(a, key, n, h, w):
    if a.shape != (n, h, w) or a.dtype != np.uint16:
        raise ValueError(f"{key}: got {a.shape} {a.dtype}, expected ({n}, {h}, {w}) uint16 mm")
    return depth_unit(a)[:, None]                                               # (n, 1, h, w), as the dataset


def image_obs_tensors(obs, spec, n_obs_steps, device):
    """Validate a client's dict of raw inputs (required_inputs) and build the policy's batched input,
    with the same conversions as stack_image_dataset (RGB / 255, depth via stack_dp.depth)."""
    need = required_inputs(spec)
    if set(obs) != set(need):
        raise ValueError(f"obs keys {sorted(obs)}, expected {need}")
    raw = {k: np.asarray(v) for k, v in obs.items()}
    out = {}
    for key, s in spec.items():
        if s["type"] == "rgb":
            c, h, w = s["shape"]
            if key == "wrist_rgbd":
                a = np.concatenate([_rgb(raw["wrist"], "wrist", n_obs_steps, h, w),
                                    _depth(raw["wrist_depth"], "wrist_depth", n_obs_steps, h, w)], axis=1)
            elif key == "wrist_depth":
                a = _depth(raw[key], key, n_obs_steps, h, w)
            else:
                a = _rgb(raw[key], key, n_obs_steps, h, w)
            if a.shape[1] != c:
                raise ValueError(f"{key}: built {a.shape[1]} channels, checkpoint expects {c}")
        else:
            a = raw[key]
            if a.shape != (n_obs_steps,) + s["shape"]:
                raise ValueError(f"{key}: got {a.shape}, expected {(n_obs_steps,) + s['shape']}")
            a = a.astype(np.float32)
        out[key] = torch.from_numpy(a)[None].to(device)
    return out


def zero_inputs(spec, n_obs_steps):
    """Raw all-zero client inputs for this checkpoint (warm-up)."""
    shapes = {}
    for key, s in spec.items():
        if s["type"] == "rgb":
            _, h, w = s["shape"]
            for k in KEY_INPUTS.get(key, (key,)):
                shapes[k] = np.zeros((n_obs_steps, h, w), np.uint16) if k == "wrist_depth" else \
                    np.zeros((n_obs_steps, h, w, 3), np.uint8)
        else:
            shapes[key] = np.zeros((n_obs_steps,) + s["shape"], np.float32)
    return shapes


def warm_start_init(prev_naction, shift):
    """Initial guess for the next chunk: the previous prediction (normalized, (B, T, Da)) advanced by
    `shift` executed steps, its last step repeated to fill the end of the horizon."""
    tail = prev_naction[:, shift:]
    pad = prev_naction[:, -1:].expand(-1, prev_naction.shape[1] - tail.shape[1], -1)
    return torch.cat([tail, pad], dim=1)


def make_warm_sampler(policy, init_naction, strength):
    """Replacement for policy.conditional_sample (same signature, all diffusion_policy UNet policies)
    that starts from init_naction noised to a level of `strength` instead of from pure noise
    (SDEdit-style partial denoising; the paper's warm start, Sec 2 - not in the released code).

    The model was trained to denoise from every timestep, so no retraining is needed: noise the
    guess to the first inference timestep below strength * num_train_timesteps, then run the
    scheduler's remaining steps conditioned on the CURRENT observation as usual."""
    def sample(condition_data, condition_mask, local_cond=None, global_cond=None, generator=None, **kwargs):
        model, scheduler = policy.model, policy.noise_scheduler
        scheduler.set_timesteps(policy.num_inference_steps)
        t_max = strength * scheduler.config.num_train_timesteps
        steps = [t for t in scheduler.timesteps if int(t) < t_max] or [scheduler.timesteps[-1]]
        x0 = condition_data.clone()
        da = init_naction.shape[-1]
        x0[..., :da] = init_naction.to(x0.dtype)      # action dims first (+ obs dims when not global cond)
        noise = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=generator)
        trajectory = scheduler.add_noise(x0, noise, torch.tensor([int(steps[0])], device=x0.device))
        for t in steps:
            trajectory[condition_mask] = condition_data[condition_mask]
            model_output = model(trajectory, t, local_cond=local_cond, global_cond=global_cond)
            trajectory = scheduler.step(model_output, t, trajectory, generator=generator, **kwargs).prev_sample
        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory
    return sample


def predict(policy, batch, warm=None, sampler=None):
    """policy.predict_action, optionally warm-started (warm = (init_naction, strength)) or with another
    replacement sampler (clearance guidance: stack_dp.guidance.make_guided_sampler). The policy's own
    predict_action still does the obs encoding, normalization and slicing; only its sampler is swapped
    for this one call."""
    if warm is None and sampler is None:
        return policy.predict_action(batch)
    policy.conditional_sample = sampler if sampler is not None else make_warm_sampler(policy, *warm)
    try:
        return policy.predict_action(batch)
    finally:
        del policy.conditional_sample        # back to the class method


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no-ema", action="store_true", help="use the raw model instead of the EMA weights")
    parser.add_argument("--dp-root", default=DEFAULT_DP_ROOT, help="diffusion_policy repo checkout")
    parser.add_argument("--stack-dp-root", default=DEFAULT_STACK_DP_ROOT,
                        help="this repo's src/stack_bc/dp (stack_dp: depth conversion, custom encoders)")
    parser.add_argument("--inference-steps", type=int, default=16,
                        help="denoising steps per query. <100 swaps in a DDIM sampler over the same trained "
                             "model (paper Sec. 3.4 / Table 7 real-world: 16); 100 = the full DDPM chain "
                             "(~0.4 s/query on an RTX 4070, too slow for 10 Hz control)")
    parser.add_argument("--warm-start", type=float, default=0.0, metavar="S",
                        help="warm-start each chunk from the previous prediction (advanced by n_action_steps), "
                             "noised to S x the diffusion chain and denoised from there (0 < S <= 1; smaller = "
                             "closer to the previous plan). 0 (default) = every chunk from pure noise. The first "
                             "query after a 'reset' is always cold")
    g = parser.add_argument_group("clearance guidance (stack_dp.guidance; notes/continual.md)")
    g.add_argument("--guide", choices=("none", "clearance"), default="none",
                   help="clearance: steer the denoising away from the obstacle boxes the client sends with "
                        "'reset' (key 'guide': [(4x4 pose, half-extents)], stack_bc.clutter.obstacle_boxes). "
                        "No boxes (station world, old clients) = unguided")
    g.add_argument("--guide-mode", choices=("x0", "dps", "final"), default="x0")
    g.add_argument("--guide-clear", type=float, default=0.025, help="m, wanted clearance (clutter.PLAN_PADDING)")
    g.add_argument("--guide-scale", type=float, default=1.0, help="gradient step = scale * dJ/da (m per m)")
    g.add_argument("--guide-max-step", type=float, default=0.01, help="m, cap per gradient step and chunk point")
    g.add_argument("--guide-inner", type=int, default=2, help="gradient steps per guided DDIM step")
    g.add_argument("--guide-last-k", type=int, default=6, help="guide only the last k DDIM steps (0 = none)")
    g.add_argument("--guide-polish", type=int, default=8, help="projection steps on the finished chunk")
    g.add_argument("--guide-smooth", type=float, default=3.0,
                   help="Gaussian smoothing of the gradient along the chunk (sigma in steps, 0 = off)")
    g.add_argument("--guide-sweep", type=int, default=2, help="interpolated points per waypoint segment")
    g.add_argument("--guide-w-cube", type=float, default=1.0, help="weight of the carried-cube term")
    g.add_argument("--guide-w-jerk", type=float, default=0.0, help="weight of the jerk (smoothness) term")
    g.add_argument("--guide-rot", action="store_true", help="also guide the rotation dims (default: positions)")
    args = parser.parse_args()
    if not 0.0 <= args.warm_start <= 1.0:
        parser.error("--warm-start must be in [0, 1]")
    if args.guide != "none" and args.warm_start > 0:
        parser.error("--guide and --warm-start can't be combined")
    sys.path.insert(0, os.path.expanduser(args.dp_root))
    sys.path.insert(0, os.path.expanduser(args.stack_dp_root))
    global depth_unit
    from stack_dp.depth import depth_unit   # the dataset's conversion (after the path is set)
    args.ckpt = os.path.expanduser(args.ckpt)

    policy, cfg = load_policy(args.ckpt, args.device, use_ema=not args.no_ema)
    is_diffusion = hasattr(policy, "noise_scheduler")
    if is_diffusion:
        train_steps = policy.noise_scheduler.config.num_train_timesteps
        if args.inference_steps < train_steps:
            from diffusers.schedulers.scheduling_ddim import DDIMScheduler
            policy.noise_scheduler = DDIMScheduler.from_config(policy.noise_scheduler.config)
        policy.num_inference_steps = args.inference_steps
    elif args.warm_start > 0:
        raise SystemExit("--warm-start needs a diffusion policy checkpoint")
    if args.guide != "none":
        if not is_diffusion:
            raise SystemExit("--guide needs a diffusion policy checkpoint")
        from stack_dp import guidance
    spec = obs_spec(cfg)
    To = int(cfg.n_obs_steps)
    # relative_action checkpoints (stack_dp.relative): predictions are chunks relative to the measured
    # tip pose at the last obs step - converted back here around the proprio the client sent, so
    # clients always get absolute targets. Warm start would mix chunks of different references.
    relative = bool(cfg.task.dataset.get("relative_action", False)) if spec else False
    if relative and args.warm_start > 0:
        raise SystemExit("--warm-start is not supported for relative_action checkpoints")
    if relative:
        from stack_dp.relative import to_absolute
    info = dict(n_obs_steps=To, n_action_steps=int(cfg.n_action_steps), horizon=int(cfg.horizon),
                obs_dim=None if spec else int(cfg.obs_dim),
                action_dim=int(cfg.shape_meta.action.shape[0]) if spec else int(cfg.action_dim),
                obs_keys=spec, inputs=required_inputs(spec) if spec else None,
                inference_steps=int(args.inference_steps) if is_diffusion else None,
                warm_start=args.warm_start if is_diffusion else None,
                relative_action=relative, ckpt=os.path.abspath(args.ckpt),
                guide=None if args.guide == "none" else dict(
                    kind=args.guide, mode=args.guide_mode, clear=args.guide_clear, scale=args.guide_scale,
                    max_step=args.guide_max_step, inner=args.guide_inner, last_k=args.guide_last_k,
                    polish=args.guide_polish, smooth=args.guide_smooth, sweep=args.guide_sweep, w_cube=args.guide_w_cube, w_jerk=args.guide_w_jerk,
                    rot=args.guide_rot))
    Ta = info["n_action_steps"]
    prev_naction = None     # last prediction, normalized (warm start); cleared by "reset"
    guide_cost = None       # guidance.ClearanceCost for the current episode's boxes; set by "reset"

    # Warm-up pass (CUDA init/kernels) so the first real request isn't slow.
    with torch.no_grad():
        if spec:
            policy.predict_action(image_obs_tensors(zero_inputs(spec, To), spec, To, args.device))
        else:
            policy.predict_action({"obs": torch.zeros(1, To, info["obs_dim"], device=args.device)})
    policy.reset()  # recurrent policies (LSTM-GMM) must not start episodes with warm-up state

    sock = zmq.Context().socket(zmq.REP)
    sock.bind(f"tcp://127.0.0.1:{args.port}")
    print(f"policy server ready on port {args.port}: {info}", flush=True)
    while True:
        req = sock.recv_pyobj()
        if req.get("cmd") == "info":
            sock.send_pyobj(info)
            continue
        if req.get("cmd") == "reset":
            policy.reset()  # start-of-episode: clears recurrent state (no-op for diffusion policies)
            prev_naction = None
            guide_cost = None
            boxes = req.get("guide") or []
            if args.guide != "none" and boxes:
                guide_cost = guidance.ClearanceCost(
                    boxes, clear=args.guide_clear, sweep=args.guide_sweep, w_cube=args.guide_w_cube,
                    w_jerk=args.guide_w_jerk, device=args.device)
            sock.send_pyobj({"ok": True, "guided": guide_cost is not None, "n_boxes": len(boxes)})
            continue
        if req.get("cmd") != "act":
            sock.send_pyobj({"error": f"unknown cmd {req.get('cmd')!r}"})
            continue
        if spec:
            try:
                batch = image_obs_tensors(req["obs"], spec, To, args.device)
            except (ValueError, TypeError) as exc:
                sock.send_pyobj({"error": str(exc)})
                continue
        else:
            obs = np.asarray(req["obs"], dtype=np.float32)
            if obs.shape != (To, info["obs_dim"]):
                sock.send_pyobj({"error": f"obs shape {obs.shape}, expected {(To, info['obs_dim'])}"})
                continue
            batch = {"obs": torch.from_numpy(obs)[None].to(args.device)}
        t0 = time.perf_counter()
        warm = None
        if args.warm_start > 0 and prev_naction is not None:
            warm = (warm_start_init(prev_naction, Ta), args.warm_start)
        sampler, gstats = None, None
        if guide_cost is not None and spec:     # image checkpoints (the proprio row anchors the chunk)
            gstats = guidance.GuideStats()
            ref_t = torch.as_tensor(np.asarray(req["obs"]["proprio"], np.float32)[-1:], device=args.device)
            sampler = guidance.make_guided_sampler(
                policy, guide_cost, ref_t, gstats, mode=args.guide_mode, last_k=args.guide_last_k,
                n_inner=args.guide_inner, lr=args.guide_scale, max_step=args.guide_max_step,
                guide_rot=args.guide_rot, relative=relative, polish=args.guide_polish,
                smooth_sigma=args.guide_smooth)
        with torch.no_grad():
            out = predict(policy, batch, warm, sampler)
            if args.warm_start > 0:   # keep this prediction (normalized, full horizon) for the next query
                prev_naction = policy.normalizer["action"].normalize(out["action_pred"])
        action = out["action"][0].cpu().numpy().astype(np.float32)
        ref = np.asarray(req["obs"]["proprio"], dtype=np.float32)[-1] if relative else None
        if relative:
            action = to_absolute(action, ref)
        rep = {"action": action, "latency_s": time.perf_counter() - t0, "warm": warm is not None}
        if gstats is not None:
            rep["guide"] = gstats.as_dict()
        if "action_pred" in out:   # the full predicted horizon; from step To-1 on = "action" + the rest
            pred = out["action_pred"][0, To - 1:].cpu().numpy().astype(np.float32)
            rep["action_pred"] = to_absolute(pred, ref) if relative else pred
        sock.send_pyobj(rep)


if __name__ == "__main__":
    main()
