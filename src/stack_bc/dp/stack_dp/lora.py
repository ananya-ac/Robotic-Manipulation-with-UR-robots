"""LoRA adapters for the diffusion policy (ConditionalUnet1D + robomimic ResNet-18 obs encoders).

A LoRA layer is the original layer plus a low-rank residual path, scaled by alpha / rank:
  Linear:  y = W x + b + s * B(A(x))           A: Linear(in, r),        B: Linear(r, out)
  ConvNd:  y = W * x + b + s * B(A(x))         A: ConvNd(in, r, k, same stride/padding/dilation),
                                               B: ConvNd(r, out, 1)
so the change to the weight is exactly  dW = s * B @ A  (contracted over r; for convs B is 1x1), and
merging it into W is exact (merge_state_dict).

The LoRA layers subclass the torch layers and keep the ORIGINAL Parameter objects under the original
names ("weight", "bias"), so a base checkpoint's state dict loads into an injected model with
strict=False and the only missing keys are "<layer>.lora_A.weight" / "<layer>.lora_B.weight".
B starts at zero: an injected, untrained model computes exactly what the base computes.

Targets are given as presets or raw regexes over module names (named_modules()):
  unet      the UNet's residual-block convs, FiLM cond encoders and residual 1x1 convs, the
            downsampling convs and final_conv's block: 44 layers (not the diffusion-step encoder,
            the ConvTranspose upsamplers or the 1x1 output conv)
  encoder   ResNet-18 layer3 / layer4 convs of every camera (backbone.nets.6 / .7), plus the
            spatial-softmax keypoint conv and the encoder's output Linear: 12 layers per camera
robomimic's VisualCore reaches the backbone and pool under two names (backbone.* and nets.0.*), so
their state-dict keys appear twice; merge_state_dict merges both copies identically.
Only plain (groups=1, zeros-padded) Conv1d / Conv2d and Linear layers are wrapped; anything else that
matches is reported and skipped.

numpy-free, torch only: imported by the training workspace, merge_lora.py and policy_server.py
(through the checkpoint's workspace class).
"""

import math
import re

import torch
import torch.nn as nn

PRESETS = {
    "unet": r"^model\.((down|up)_modules\.\d+\.\d+\.(blocks\.\d+\.block\.0|cond_encoder\.1|residual_conv)"
            r"|mid_modules\.\d+\.(blocks\.\d+\.block\.0|cond_encoder\.1)"
            r"|down_modules\.\d+\.2\.conv"
            r"|final_conv\.0\.block\.0)$",
    "encoder": r"^obs_encoder\.obs_nets\.[^.]+\.(backbone\.nets\.[67]\.\d+\.(conv[12]|downsample\.0)"
               r"|pool\.nets|nets\.3)$",
}

LORA_KEYS = ("lora_A", "lora_B")


class _LoRAMixin:
    """Shared by the three LoRA layer types. self.lora_A / lora_B / lora_scale set by _attach."""

    def _attach(self, a, b, rank, alpha, dropout):
        self.lora_rank = rank
        self.lora_alpha = alpha
        self.lora_scale = alpha / rank
        self.lora_A = a
        self.lora_B = b
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def lora_delta(self):
        """dW (same shape as self.weight) = scale * B @ A."""
        return lora_delta_weight(self.lora_A.weight, self.lora_B.weight, self.lora_scale)

    def forward(self, x):
        return super().forward(x) + self.lora_scale * self.lora_B(self.lora_A(self.lora_dropout(x)))

    def extra_repr(self):
        return f"{super().extra_repr()}, lora_rank={self.lora_rank}, lora_alpha={self.lora_alpha}"


class LoRALinear(_LoRAMixin, nn.Linear):
    pass


class LoRAConv1d(_LoRAMixin, nn.Conv1d):
    pass


class LoRAConv2d(_LoRAMixin, nn.Conv2d):
    pass


def lora_delta_weight(A, B, scale):
    """dW from the adapter weights. Linear: A (r, in), B (out, r). ConvNd: A (r, in, *k), B (out, r, 1..)."""
    B2 = B.reshape(B.shape[0], B.shape[1])
    return scale * torch.einsum("or,r...->o...", B2, A)


def _wrap(layer, rank, alpha, dropout):
    """A LoRA version of layer that SHARES its weight / bias Parameters. None if unsupported."""
    if type(layer) not in (nn.Linear, nn.Conv1d, nn.Conv2d):
        return None
    dev, dt = layer.weight.device, layer.weight.dtype
    if type(layer) is nn.Linear:
        new = LoRALinear.__new__(LoRALinear)
        nn.Module.__init__(new)
        new.in_features, new.out_features = layer.in_features, layer.out_features
        a = nn.Linear(layer.in_features, rank, bias=False, device=dev, dtype=dt)
        b = nn.Linear(rank, layer.out_features, bias=False, device=dev, dtype=dt)
    elif type(layer) in (nn.Conv1d, nn.Conv2d):
        if layer.groups != 1 or layer.padding_mode != "zeros" or isinstance(layer.padding, str):
            return None
        cls = LoRAConv1d if type(layer) is nn.Conv1d else LoRAConv2d
        new = cls.__new__(cls)
        nn.Module.__init__(new)
        for attr in ("in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation",
                     "transposed", "output_padding", "groups", "padding_mode", "_reversed_padding_repeated_twice"):
            setattr(new, attr, getattr(layer, attr))
        conv = type(layer)
        a = conv(layer.in_channels, rank, layer.kernel_size, stride=layer.stride, padding=layer.padding,
                 dilation=layer.dilation, bias=False, device=dev, dtype=dt)
        b = conv(rank, layer.out_channels, 1, bias=False, device=dev, dtype=dt)
    else:
        return None
    new.weight = layer.weight
    new.bias = layer.bias
    new.train(layer.training)
    new._attach(a, b, rank, alpha, dropout)
    return new


def resolve_targets(targets):
    """Presets / regexes -> list of compiled regexes."""
    if isinstance(targets, str):
        targets = [targets]
    return [re.compile(PRESETS.get(t, t)) for t in targets]


def inject(module, targets, rank=8, alpha=None, dropout=0.0, verbose=True):
    """Replace the matching layers of module by LoRA layers (in place). Returns the wrapped names."""
    if rank < 1:
        raise ValueError(f"LoRA rank must be >= 1, not {rank}")
    alpha = float(rank if alpha is None else alpha)
    regs = resolve_targets(targets)
    matches = [(n, m) for n, m in module.named_modules() if n and any(r.search(n) for r in regs)]
    wrapped, skipped = [], []
    for name, layer in matches:
        if isinstance(layer, (_LoRAMixin, nn.Identity)):    # Identity: blocks without a residual conv
            continue
        new = _wrap(layer, rank, alpha, dropout)
        if new is None:
            skipped.append(f"{name} ({type(layer).__name__})")
            continue
        parent_name, _, child = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, child, new)
        wrapped.append(name)
    if verbose:
        n_lora = sum(p.numel() for n, p in module.named_parameters() if is_lora_param(n))
        print(f"[lora] wrapped {len(wrapped)} layers (rank {rank}, alpha {alpha:g}): {n_lora:,} adapter params",
              flush=True)
        if skipped:
            print(f"[lora] skipped (unsupported): {', '.join(skipped)}", flush=True)
    if not wrapped:
        raise ValueError(f"no layer matched the LoRA targets {list(targets)}")
    return wrapped


def is_lora_param(name):
    return any(f"{k}." in name for k in LORA_KEYS)


def mark_trainable(module, train_norm="none", extra_regex=None):
    """Freeze everything except the adapters (+ optional GroupNorm affine / regex-matched params).
    train_norm: "none" | "encoder" (GroupNorms under obs_encoder) | "all" (every GroupNorm / LayerNorm).
    Returns the list of trainable parameter names."""
    module.requires_grad_(False)
    extra = re.compile(extra_regex) if extra_regex else None
    norms = (nn.GroupNorm, nn.LayerNorm)
    for mname, m in module.named_modules():
        if train_norm != "none" and isinstance(m, norms) and (train_norm == "all" or mname.startswith("obs_encoder.")):
            m.requires_grad_(True)
    for n, p in module.named_parameters():
        if is_lora_param(n) or (extra is not None and extra.search(n)):
            p.requires_grad_(True)
    return [n for n, p in module.named_parameters() if p.requires_grad]


def adapter_state_dict(module, trainable_only=True):
    """The adapter (and other trainable) tensors only."""
    sd = module.state_dict()
    names = {n for n, p in module.named_parameters() if p.requires_grad} if trainable_only else set()
    return {k: v for k, v in sd.items() if is_lora_param(k) or k in names}


def merge_state_dict(sd, scale):
    """A LoRA state dict -> the plain one: W += scale * B @ A for every adapted layer, lora keys dropped.
    scale = alpha / rank (one value for the whole model, as inject uses)."""
    out = {k: v for k, v in sd.items() if not is_lora_param(k)}
    prefixes = {k[:-len(".lora_A.weight")] for k in sd if k.endswith(".lora_A.weight")}
    for p in sorted(prefixes):
        A, B = sd[f"{p}.lora_A.weight"], sd[f"{p}.lora_B.weight"]
        W = out[f"{p}.weight"]
        out[f"{p}.weight"] = (W.double() + lora_delta_weight(A.double(), B.double(), scale)).to(W.dtype)
    return out


def load_base(module, sd, verbose=True):
    """Load a base (non-LoRA) state dict into an injected module: everything but the adapters must match."""
    missing, unexpected = module.load_state_dict(sd, strict=False)
    bad_missing = [k for k in missing if not is_lora_param(k)]
    if bad_missing or unexpected:
        raise RuntimeError(f"base state dict does not fit the LoRA model: missing {bad_missing[:5]} "
                           f"(+{max(0, len(bad_missing) - 5)}), unexpected {list(unexpected)[:5]}")
    if verbose:
        print(f"[lora] base weights loaded ({len(missing)} adapter tensors keep their init)", flush=True)


def lora_settings(cfg_lora):
    """(targets, rank, alpha, dropout, train_norm, extra_regex) from the cfg's lora: block (dict-like)."""
    get = cfg_lora.get
    rank = int(get("rank", 8))
    alpha = get("alpha", None)
    return (list(get("targets", ["unet"])), rank, float(rank if alpha is None else alpha),
            float(get("dropout", 0.0)), str(get("train_norm", "none")), get("extra_regex", None))
