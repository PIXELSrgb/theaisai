"""SOTA baseline optimizers (AdamW, Muon) and learning-rate schedules for Project GENESIS.

Design principles:
1. Never cripple baselines: both AdamW and Muon use best-practice decoupled
   weight decay (excluding biases, norms, and embeddings), fused CUDA kernels
   when available, and proper aspect-ratio scaling.
2. `Muon` is implemented as a unified `torch.optim.Optimizer` subclass
   supporting `use_muon=True` param groups (Newton-Schulz orthogonalized
   Nesterov momentum for 2D hidden weight matrices) alongside `use_muon=False`
   param groups (decoupled AdamW for embeddings, lm_head, norms, biases, 1D
   parameters). This ensures full compatibility with `torch.amp.GradScaler`,
   LR schedulers, and single-object `state_dict()` checkpointing.
3. Exact deterministic `GenesisLRScheduler` supporting Warmup-Stable-Decay
   (WSD) and Cosine schedules with linear warmup and configurable minimum LR.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import torch
from torch import Tensor
import torch.nn as nn


# Keywords identifying parameters that must NOT receive Muon orthogonalization
# or decoupled weight decay (embeddings, output projections, norms, biases).
_NO_DECAY_KEYWORDS = (
    "bias",
    "norm",
    "ln_",
    "ln1",
    "ln2",
    "ln_f",
    "rmsnorm",
    "layernorm",
    "embed",
    "wte",
    "wpe",
    "tok_emb",
    "pos_emb",
    "value_embed",
    "ve_",
)

_NON_MUON_KEYWORDS = (
    "embed",
    "wte",
    "wpe",
    "tok_emb",
    "pos_emb",
    "lm_head",
    "unembed",
    "output_head",
    "classifier",
    "value_embed",
    "ve_",
)


def _name_matches(name: str, keywords: Tuple[str, ...]) -> bool:
    low = name.lower()
    return any(k in low for k in keywords)


def zeropower_via_newtonschulz5(
    G: Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> Tensor:
    """Compute approximate orthogonal polar factor of 2D matrix `G` via quintic Newton-Schulz.

    Uses Keller Jordan's tuned quintic coefficients `(3.4445, -4.7750, 2.0315)`
    which converge rapidly in 5 iterations to a near-orthogonal matrix `U S' V^T`
    with singular values concentrated near 1.

    Automatically runs in bfloat16 on CUDA devices with native bf16 support
    (A100/L4/H100) and in float32 on CPU or fp16-only GPUs (T4/V100) to avoid
    fp16 overflow.
    """
    if G.ndim != 2:
        raise ValueError(f"zeropower_via_newtonschulz5 expects a 2D tensor, got {G.ndim}D")

    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = G.is_cuda and torch.cuda.is_bf16_supported()
    work_dtype = torch.bfloat16 if use_bf16 else torch.float32

    X = G.to(dtype=work_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T

    # Ensure spectral norm is <= 1 before Newton-Schulz iterations
    X = X / (X.norm() + eps)

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon (MomentUm Orthogonalized by Newton-Schulz) with unified auxiliary AdamW groups.

    Each parameter group must specify `"use_muon": bool` (defaults to True for
    2D parameters if omitted).
    - Groups with `use_muon=True`: Nesterov momentum -> quintic Newton-Schulz
      orthogonalization -> aspect-ratio scaling -> decoupled weight decay.
    - Groups with `use_muon=False`: standard decoupled AdamW (bias-corrected
      first and second moments) so embeddings, lm_head, norms, biases, and 1D
      weights train cleanly inside the same optimizer instance.

    Scaling modes for Muon rectangular matrices `(rows, cols)`:
    - `"moonlight"`: `0.2 * sqrt(max(rows, cols))` (Liu et al. 2025, matches
      AdamW update RMS across widths so a shared LR works seamlessly).
    - `"jordan"`: `sqrt(max(1.0, rows / cols))` (Keller Jordan's original
      aspect-ratio factor; pairs best with `muon_lr` ~ 0.01-0.02).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        scale_mode: Literal["jordan", "moonlight"] = "jordan",
        cautious: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")
        if scale_mode not in ("jordan", "moonlight"):
            raise ValueError(f"Unknown scale_mode: {scale_mode!r}")

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            betas=adamw_betas,
            eps=adamw_eps,
            scale_mode=scale_mode,
            cautious=cautious,
            use_muon=True,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", True))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])

            if use_muon:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                scale_mode = str(group.get("scale_mode", "jordan"))
                cautious = bool(group.get("cautious", False))

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("Muon does not support sparse gradients")

                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    update_in = g.add(buf, alpha=momentum) if nesterov else buf

                    # Support 2D matrices directly; flatten >2D tensors to (out, -1)
                    orig_shape = update_in.shape
                    if update_in.ndim == 2:
                        mat = update_in
                    elif update_in.ndim > 2:
                        mat = update_in.reshape(orig_shape[0], -1)
                    else:
                        # Defensive fallback if a 1D tensor was placed in a Muon group
                        mat = None

                    if mat is not None:
                        orth = zeropower_via_newtonschulz5(mat, steps=ns_steps)
                        rows, cols = mat.shape
                        if scale_mode == "moonlight":
                            scale = 0.2 * math.sqrt(max(rows, cols))
                        else:
                            scale = math.sqrt(max(1.0, rows / cols))
                        update = orth.reshape(orig_shape).mul_(scale)
                    else:
                        update = update_in

                    if cautious:
                        # Cautious masking: preserve sign agreement with raw gradient
                        mask = (update * g > 0).to(update.dtype)
                        mask_mean = mask.mean().clamp(min=1e-3)
                        update = update * (mask / mask_mean)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                cautious = bool(group.get("cautious", False))

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("Muon auxiliary AdamW does not support sparse gradients")

                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    t = state["step"]

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_correction1 = 1.0 - beta1 ** t
                    bias_correction2 = 1.0 - beta2 ** t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    update = (exp_avg / bias_correction1) / denom

                    if cautious:
                        mask = (update * g > 0).to(update.dtype)
                        mask_mean = mask.mean().clamp(min=1e-3)
                        update = update * (mask / mask_mean)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)

        return loss


def partition_parameters(
    model: nn.Module,
    for_muon: bool = False,
) -> Dict[str, List[Tuple[str, nn.Parameter]]]:
    """Classify trainable model parameters into optimizer groups without duplication.

    Returns a dict with keys:
    - If `for_muon=False`: `"decay"`, `"no_decay"`
    - If `for_muon=True`: `"muon"`, `"adamw_decay"`, `"adamw_no_decay"`

    Handles weight tying cleanly by tracking seen `id(param)` values.
    """
    seen: set[int] = set()
    muon_params: List[Tuple[str, nn.Parameter]] = []
    decay_params: List[Tuple[str, nn.Parameter]] = []
    no_decay_params: List[Tuple[str, nn.Parameter]] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)

        explicit_muon = getattr(param, "_use_muon", None)
        is_no_decay = param.ndim < 2 or _name_matches(name, _NO_DECAY_KEYWORDS)

        if for_muon:
            is_muon_eligible = (
                explicit_muon
                if explicit_muon is not None
                else (
                    param.ndim == 2
                    and min(param.shape) >= 2
                    and not _name_matches(name, _NON_MUON_KEYWORDS)
                    and not _name_matches(name, ("norm", "bias"))
                )
            )
            if is_muon_eligible:
                muon_params.append((name, param))
            elif not is_no_decay and not _name_matches(name, ("lm_head", "unembed", "output_head")):
                decay_params.append((name, param))
            else:
                no_decay_params.append((name, param))
        else:
            if is_no_decay:
                no_decay_params.append((name, param))
            else:
                decay_params.append((name, param))

    if for_muon:
        return {
            "muon": muon_params,
            "adamw_decay": decay_params,
            "adamw_no_decay": no_decay_params,
        }
    return {
        "decay": decay_params,
        "no_decay": no_decay_params,
    }


def _can_use_fused_adamw(params: Sequence[nn.Parameter]) -> bool:
    """Return True if all parameters reside on CUDA and PyTorch supports fused AdamW."""
    if not params:
        return False
    if not torch.cuda.is_available():
        return False
    return all(p.is_cuda and not p.is_complex() for p in params)


def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 6e-4,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    muon_lr: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_weight_decay: Optional[float] = None,
    muon_ns_steps: int = 5,
    muon_scale_mode: Literal["jordan", "moonlight"] = "jordan",
    muon_nesterov: bool = True,
    cautious: bool = False,
    fused: Optional[bool] = None,
) -> torch.optim.Optimizer:
    """Construct a fairly tuned SOTA `AdamW` or `Muon` optimizer for `model`.

    Args:
        model: PyTorch module whose trainable parameters will be optimized.
        optimizer_name: `"adamw"` or `"muon"`.
        lr: Base learning rate for AdamW (and for Muon's auxiliary AdamW params).
        weight_decay: Decoupled weight decay for eligible 2D+ weights.
        betas: AdamW beta coefficients `(beta1, beta2)`.
        eps: AdamW epsilon.
        muon_lr: Learning rate for Muon 2D hidden matrices. If None and
            `scale_mode == "jordan"`, defaults to `min(0.05, lr * 20.0)`
            (e.g. `lr=1e-3` -> `muon_lr=0.02`, matching modded-nanogpt).
            If None and `scale_mode == "moonlight"`, defaults to `lr`.
        muon_momentum: Momentum for Muon matrices (default 0.95).
        muon_weight_decay: Decoupled weight decay for Muon matrices (defaults to `weight_decay * 0.1`
            if `scale_mode == "jordan"` else `weight_decay`).
        muon_ns_steps: Newton-Schulz iterations (default 5).
        muon_scale_mode: `"jordan"` or `"moonlight"`.
        muon_nesterov: Whether to apply Nesterov momentum in Muon.
        cautious: Optional cautious sign-agreement masking.
        fused: Force fused AdamW on/off (None = auto-enable on CUDA).
    """
    opt_key = optimizer_name.strip().lower()

    if opt_key == "adamw":
        groups = partition_parameters(model, for_muon=False)
        decay_p = [p for _, p in groups["decay"]]
        no_decay_p = [p for _, p in groups["no_decay"]]
        param_groups: List[Dict[str, Any]] = []
        if decay_p:
            param_groups.append(
                {"params": decay_p, "weight_decay": weight_decay, "lr": lr, "group_name": "decay"}
            )
        if no_decay_p:
            param_groups.append(
                {"params": no_decay_p, "weight_decay": 0.0, "lr": lr, "group_name": "no_decay"}
            )

        all_p = decay_p + no_decay_p
        use_fused = _can_use_fused_adamw(all_p) if fused is None else bool(fused)
        kwargs: Dict[str, Any] = dict(lr=lr, betas=betas, eps=eps)
        if use_fused:
            kwargs["fused"] = True
        return torch.optim.AdamW(param_groups, **kwargs)

    if opt_key == "muon":
        groups = partition_parameters(model, for_muon=True)
        muon_p = [p for _, p in groups["muon"]]
        adamw_decay_p = [p for _, p in groups["adamw_decay"]]
        adamw_no_decay_p = [p for _, p in groups["adamw_no_decay"]]

        if muon_lr is None:
            eff_muon_lr = lr if muon_scale_mode == "moonlight" else min(0.05, lr * 20.0)
        else:
            eff_muon_lr = float(muon_lr)

        if muon_weight_decay is None:
            eff_muon_wd = weight_decay if muon_scale_mode == "moonlight" else min(weight_decay, 0.01)
        else:
            eff_muon_wd = float(muon_weight_decay)

        param_groups = []
        if muon_p:
            param_groups.append(
                {
                    "params": muon_p,
                    "use_muon": True,
                    "lr": eff_muon_lr,
                    "weight_decay": eff_muon_wd,
                    "momentum": muon_momentum,
                    "nesterov": muon_nesterov,
                    "ns_steps": muon_ns_steps,
                    "scale_mode": muon_scale_mode,
                    "cautious": cautious,
                    "group_name": "muon",
                }
            )
        if adamw_decay_p:
            param_groups.append(
                {
                    "params": adamw_decay_p,
                    "use_muon": False,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "betas": betas,
                    "eps": eps,
                    "cautious": cautious,
                    "group_name": "adamw_decay",
                }
            )
        if adamw_no_decay_p:
            param_groups.append(
                {
                    "params": adamw_no_decay_p,
                    "use_muon": False,
                    "lr": lr,
                    "weight_decay": 0.0,
                    "betas": betas,
                    "eps": eps,
                    "cautious": cautious,
                    "group_name": "adamw_no_decay",
                }
            )

        return Muon(
            param_groups,
            lr=eff_muon_lr,
            weight_decay=eff_muon_wd,
            momentum=muon_momentum,
            nesterov=muon_nesterov,
            ns_steps=muon_ns_steps,
            adamw_betas=betas,
            adamw_eps=eps,
            scale_mode=muon_scale_mode,
            cautious=cautious,
        )

    raise ValueError(f"Unsupported optimizer_name={optimizer_name!r}. Choose 'adamw' or 'muon'.")


# ---------------------------------------------------------------------------
# Learning Rate Schedules: WSD (Warmup-Stable-Decay) and Cosine
# ---------------------------------------------------------------------------

ScheduleType = Literal["wsd", "cosine", "constant"]
WSDDecayStyle = Literal["cosine", "linear", "rsqrt"]


class GenesisLRScheduler:
    """Deterministic step-indexed LR scheduler supporting WSD, Cosine, and Constant schedules.

    Preserves relative base learning rates across parameter groups (e.g. Muon
    vs auxiliary AdamW) and supports exact checkpoint save/resume.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        schedule: ScheduleType = "wsd",
        total_steps: int = 1000,
        warmup_steps: int = 50,
        min_lr_ratio: float = 0.1,
        wsd_decay_fraction: float = 0.2,
        wsd_decay_style: WSDDecayStyle = "cosine",
        muon_momentum_warmup_steps: int = 0,
        muon_momentum_start: float = 0.85,
    ) -> None:
        if schedule not in ("wsd", "cosine", "constant"):
            raise ValueError(f"Unsupported schedule: {schedule!r}")
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        if not 0.0 <= min_lr_ratio <= 1.0:
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
        if not 0.0 <= wsd_decay_fraction <= 1.0:
            raise ValueError(f"wsd_decay_fraction must be in [0, 1], got {wsd_decay_fraction}")

        self.optimizer = optimizer
        self.schedule: ScheduleType = schedule
        self.total_steps = int(total_steps)
        self.warmup_steps = max(0, min(int(warmup_steps), self.total_steps))
        self.min_lr_ratio = float(min_lr_ratio)
        self.wsd_decay_fraction = float(wsd_decay_fraction)
        self.wsd_decay_style: WSDDecayStyle = wsd_decay_style
        self.muon_momentum_warmup_steps = int(muon_momentum_warmup_steps)
        self.muon_momentum_start = float(muon_momentum_start)

        self.base_lrs: List[float] = [float(g["lr"]) for g in optimizer.param_groups]
        self.base_momentums: List[Optional[float]] = [
            float(g["momentum"]) if g.get("use_muon") and "momentum" in g else None
            for g in optimizer.param_groups
        ]
        self.last_step: int = -1

    def get_lr_multiplier(self, step: int) -> float:
        """Return scalar LR multiplier in `[min_lr_ratio, 1.0]` for `step` (0-indexed)."""
        s = max(0, int(step))

        # Linear warmup: step 0 -> 1/(warmup_steps) ... step warmup_steps-1 -> 1.0
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps)

        if self.schedule == "constant":
            return 1.0

        if s >= self.total_steps:
            return self.min_lr_ratio

        if self.schedule == "cosine":
            denom = max(1, (self.total_steps - 1) - self.warmup_steps)
            progress = min(1.0, max(0.0, float(s - self.warmup_steps) / float(denom)))
            cosine_val = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine_val

        # WSD: Warmup -> Stable -> Decay
        decay_steps = max(1, int(round(self.total_steps * self.wsd_decay_fraction)))
        decay_start = max(self.warmup_steps, self.total_steps - decay_steps)
        if s < decay_start:
            return 1.0

        denom = max(1, self.total_steps - decay_start)
        progress = min(1.0, max(0.0, float(s - decay_start + 1) / float(denom)))
        if self.wsd_decay_style == "linear":
            decay = 1.0 - progress
        elif self.wsd_decay_style == "rsqrt":
            # 1 - sqrt(progress) cooldown used in modern LLM speedruns
            decay = 1.0 - math.sqrt(progress)
        else:
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * decay

    def step(self, step_idx: Optional[int] = None) -> List[float]:
        """Update optimizer param group learning rates (and optional Muon momentum warmup)."""
        if step_idx is None:
            step_idx = self.last_step + 1
        self.last_step = int(step_idx)

        mult = self.get_lr_multiplier(self.last_step)
        lrs: List[float] = []
        for group, base_lr, base_mom in zip(
            self.optimizer.param_groups, self.base_lrs, self.base_momentums
        ):
            new_lr = base_lr * mult
            group["lr"] = new_lr
            lrs.append(new_lr)

            if base_mom is not None and self.muon_momentum_warmup_steps > 0:
                frac = min(1.0, float(self.last_step) / float(self.muon_momentum_warmup_steps))
                group["momentum"] = self.muon_momentum_start + frac * (base_mom - self.muon_momentum_start)

        return lrs

    def get_last_lr(self) -> List[float]:
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "schedule": self.schedule,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "wsd_decay_fraction": self.wsd_decay_fraction,
            "wsd_decay_style": self.wsd_decay_style,
            "muon_momentum_warmup_steps": self.muon_momentum_warmup_steps,
            "muon_momentum_start": self.muon_momentum_start,
            "base_lrs": list(self.base_lrs),
            "base_momentums": list(self.base_momentums),
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.last_step = int(state["last_step"])
        if "base_lrs" in state and len(state["base_lrs"]) == len(self.optimizer.param_groups):
            self.base_lrs = [float(x) for x in state["base_lrs"]]
        if "base_momentums" in state and len(state["base_momentums"]) == len(self.optimizer.param_groups):
            self.base_momentums = [
                float(x) if x is not None else None for x in state["base_momentums"]
            ]
        # Re-apply current step's LRs immediately on resume
        if self.last_step >= 0:
            self.step(self.last_step)


__all__ = [
    "zeropower_via_newtonschulz5",
    "Muon",
    "partition_parameters",
    "build_optimizer",
    "ScheduleType",
    "WSDDecayStyle",
    "GenesisLRScheduler",
]
