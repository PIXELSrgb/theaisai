"""Original Project GENESIS novel training mechanisms (`genesis/training/novel_mechanism.py`).

Implements the modular `TrainingMechanism` hook interface and all four registered
mechanisms specified in `research/hypotheses.md` §3:

1. `cvr_polarmuon`: **Cautious Variance-Reduced Polar-NorMuon**
   - 3-step Polar Express minimax quintic orthogonalization (Amsel et al., 2025)
     with adaptive 3->5 escalation when update-gradient alignment < tau_align.
   - Norm-clamped low-precision MARS stochastic variance reduction.
   - Frobenius-norm-preserving NorMuon row equalization.
   - Soft-Cautious gradient-update alignment gate (floor alpha=0.15).

2. `salt_ed`: **Self-Calibrated Token Learnability & Elastic Depth/Context Curriculum**
   - `SALT`: Reference-free online vocabulary-EMA excess-loss token weighting
     blended with InfoBatch unbiased importance sampling and WSD decay annealing.
   - `ED-Grow`: Zero-spike elastic active-depth bypass during Phase 1, followed
     by one-time predecessor weight copy and linear external residual ramp 0->1.
   - `EC-Ramp`: Constant-token elastic context curriculum (T/4 -> T/2 -> T with
     4x -> 2x -> 1x microbatch reshape so tokens/step stays strictly invariant).

3. `mhp_lite`: **Selective-Token Multi-Horizon & Latent Predictive Error Shaping**
   - Top-25% surprisal-subsampled horizon-2 MTP reusing `model.lm_head` via a
     lightweight bottleneck shift head (discarded at inference: 0 inference params).
   - Zero-vocab mid-to-final latent predictive-coding cosine consistency loss.
   - Cosine-squared annealing to 0.0 before WSD decay.

4. `genesis_spore`: **GENESIS-SPORE** (Spectral-Predictive Online Routed Estimation)
   - Unified flagship composing all three mechanisms with 10 independent boolean
     ablation toggles in `MechanismConfig.ablation_flags`.

Every hook execution is timed in `genesis/training/engine.py` (`mechanism_overhead_ms`)
and strictly included in total wall-clock training time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Set, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genesis.config import MechanismConfig, TrainConfig
from genesis.training.data import TokenBatch
from genesis.training.optimizers import partition_parameters, zeropower_via_newtonschulz5


# ---------------------------------------------------------------------------
# Exact Polar Express Minimax Quintic Coefficients
# ---------------------------------------------------------------------------
# Dedicated 3-step minimax quintic sequence on [0.02, 1.0] (safety=1.01):
# Maps [0.02, 1.0] -> [0.814, 1.199] (ratio 1.473, beating 5-step Jordan NS
# ratio 1.664 at 60% of the matmul cost, with zero truncation overshoot!).
POLAR_EXPRESS_COEFFS_3: Tuple[Tuple[float, float, float], ...] = (
    (5.42074374934486, -7.057282162253234, 1.6710452168995578),
    (3.4941530934657488, -2.6485285890953145, 0.5381900380040836),
    (2.4691063292561686, -1.8288053446146115, 0.44215971634382367),
)

# Exact 5-step Polar Express minimax quintic sequence (Amsel et al., 2025):
# Maps [0.02, 1.0] -> [0.876, 1.124] (ratio 1.283).
POLAR_EXPRESS_COEFFS_5: Tuple[Tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)

# Alias preserving backwards reference to the 5-step Amsel et al. table
POLAR_EXPRESS_COEFFS = POLAR_EXPRESS_COEFFS_5


def polar_express_orthogonalize(
    G: Tensor,
    steps: int = 3,
    safety: float = 1.01,
    eps: float = 1e-7,
) -> Tensor:
    """Compute approximate polar factor via dedicated Polar Express minimax quintic tables.

    - `steps == 3` uses the dedicated 3-step minimax table `POLAR_EXPRESS_COEFFS_3`
      (avoids raw `PE5[:3]` truncation overshoot; maps [0.02, 1.0] -> [0.814, 1.199]).
    - `steps >= 5` uses the exact 5-step Amsel et al. (2025) table `POLAR_EXPRESS_COEFFS_5`
      (maps [0.02, 1.0] -> [0.876, 1.124]).
    Runs in bfloat16 on CUDA devices with native bf16 support (L4/A100/H100) and
    in float32 on CPU or fp16-only GPUs (T4/V100) for numerical stability.
    """
    if G.ndim != 2:
        raise ValueError(f"polar_express_orthogonalize expects 2D tensor, got {G.ndim}D")

    if steps <= 3:
        table = POLAR_EXPRESS_COEFFS_3
        k_steps = max(1, min(int(steps), len(table)))
    else:
        table = POLAR_EXPRESS_COEFFS_5
        k_steps = max(1, min(int(steps), len(table)))

    use_bf16 = G.is_cuda and torch.cuda.is_bf16_supported()
    work_dtype = torch.bfloat16 if use_bf16 else torch.float32

    X = G.to(dtype=work_dtype)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T

    X = X / (X.norm() * safety + eps)

    s1 = safety
    s3 = safety ** 3
    s5 = safety ** 5
    for k in range(k_steps):
        a, b, c = table[k]
        if k < k_steps - 1:
            a, b, c = a / s1, b / s3, c / s5
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


# ---------------------------------------------------------------------------
# Candidate 1 Optimizer: CVR-PolarMuon (Cautious Variance-Reduced Polar-NorMuon)
# ---------------------------------------------------------------------------

class CVRPolarMuon(torch.optim.Optimizer):
    """Cautious Variance-Reduced Polar-NorMuon with unified auxiliary Cautious AdamW.

    Exact implementation of `research/hypotheses.md` §3.1.3 with independent
    per-component ablation switches (`use_polar_express`, `use_vr_mars`,
    `use_normuon_row_norm`, `use_cautious_mask`).
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        polar_steps: int = 3,
        adaptive_polar_steps: bool = True,
        tau_align: float = 0.02,
        vr_gamma: float = 0.25,
        vr_clip: float = 2.0,
        row_beta2: float = 0.95,
        cautious_alpha: float = 0.15,
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
        use_polar_express: bool = True,
        use_vr_mars: bool = True,
        use_normuon_row_norm: bool = True,
        use_cautious_mask: bool = True,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        if not 0.0 <= cautious_alpha <= 1.0:
            raise ValueError(f"cautious_alpha must be in [0, 1], got {cautious_alpha}")

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            polar_steps=polar_steps,
            adaptive_polar_steps=adaptive_polar_steps,
            tau_align=tau_align,
            vr_gamma=vr_gamma,
            vr_clip=vr_clip,
            row_beta2=row_beta2,
            cautious_alpha=cautious_alpha,
            betas=adamw_betas,
            eps=adamw_eps,
            use_polar_express=use_polar_express,
            use_vr_mars=use_vr_mars,
            use_normuon_row_norm=use_normuon_row_norm,
            use_cautious_mask=use_cautious_mask,
            use_muon=True,
        )
        super().__init__(params, defaults)
        self.last_diagnostics: Dict[str, float] = {}

    @torch.no_grad()
    def step(self, closure: Optional[Any] = None) -> Optional[Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        polar_steps_sum = 0.0
        align_cos_sum = 0.0
        muon_matrix_count = 0
        vr_clamped_count = 0

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", True))
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_cautious = bool(group.get("use_cautious_mask", True))
            cautious_alpha = float(group.get("cautious_alpha", 0.15))

            if use_muon:
                beta1 = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                base_polar_steps = int(group.get("polar_steps", 3))
                adaptive_polar = bool(group.get("adaptive_polar_steps", True))
                tau_align = float(group.get("tau_align", 0.02))
                vr_gamma = float(group.get("vr_gamma", 0.25))
                vr_clip = float(group.get("vr_clip", 2.0))
                row_beta2 = float(group.get("row_beta2", 0.95))
                use_polar = bool(group.get("use_polar_express", True))
                use_vr = bool(group.get("use_vr_mars", True))
                use_row_norm = bool(group.get("use_normuon_row_norm", True))

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("CVRPolarMuon does not support sparse gradients")

                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["momentum_buffer"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )
                        state["last_align_cos"] = 1.0

                    state["step"] += 1
                    t = int(state["step"])

                    # 1. Norm-clamped low-precision MARS variance reduction
                    if use_vr:
                        low_dtype = (
                            torch.bfloat16
                            if (not g.is_cuda or torch.cuda.is_bf16_supported())
                            else torch.float16
                        )
                        if "prev_grad" in state and t > 1:
                            g_prev = state["prev_grad"].to(dtype=g.dtype)
                            delta = g - g_prev
                            g_norm = g.float().norm()
                            d_norm = delta.float().norm()
                            clamp_ratio = (vr_clip * g_norm) / (d_norm + 1e-8)
                            if clamp_ratio.item() < 1.0:
                                vr_clamped_count += 1
                                delta = delta * clamp_ratio.to(dtype=g.dtype)
                            g_tilde = g + vr_gamma * delta
                        else:
                            g_tilde = g
                        state["prev_grad"] = g.detach().to(dtype=low_dtype)
                    else:
                        g_tilde = g

                    # 2. Nesterov momentum buffer:
                    # M_t = beta1 * M_{t-1} + (1 - beta1) * g_tilde
                    # B_t = beta1 * M_t + (1 - beta1) * g_tilde
                    buf = state["momentum_buffer"]
                    buf.mul_(beta1).add_(g_tilde, alpha=1.0 - beta1)
                    b_mat = (
                        buf.mul(beta1).add_(g_tilde, alpha=1.0 - beta1)
                        if nesterov
                        else buf
                    )

                    orig_shape = b_mat.shape
                    if b_mat.ndim == 2:
                        mat = b_mat
                    elif b_mat.ndim > 2:
                        mat = b_mat.reshape(orig_shape[0], -1)
                    else:
                        mat = None

                    if mat is not None:
                        rows, cols = mat.shape
                        # 3. Polar Express (adaptive 3 vs 5) or standard 5-step NS fallback
                        if use_polar:
                            k_t = base_polar_steps
                            if adaptive_polar and float(state.get("last_align_cos", 1.0)) < tau_align:
                                k_t = 5
                            orth = polar_express_orthogonalize(mat, steps=k_t)
                            polar_steps_sum += float(k_t)
                        else:
                            orth = zeropower_via_newtonschulz5(mat, steps=5)
                            polar_steps_sum += 5.0

                        # 4. Frobenius-preserving NorMuon row equalization
                        if use_row_norm:
                            orth_f = orth.float()
                            row_msq = orth_f.pow(2).mean(dim=1)  # (m,)
                            if "row_var" not in state:
                                state["row_var"] = torch.zeros_like(row_msq)
                            row_var = state["row_var"]
                            row_var.mul_(row_beta2).add_(row_msq, alpha=1.0 - row_beta2)
                            bias_corr = 1.0 - (row_beta2 ** t)
                            s_hat = row_var / max(bias_corr, 1e-8)
                            o_norm = orth_f.norm()
                            if o_norm.item() > 0.0:
                                o_tilde = orth_f / (s_hat.sqrt().unsqueeze(1) + 1e-8)
                                o_hat_f = o_tilde * (o_norm / (o_tilde.norm() + 1e-8))
                                o_hat = o_hat_f.to(dtype=orth.dtype)
                            else:
                                o_hat = orth
                        else:
                            o_hat = orth

                        # Update-gradient alignment cosine (tracked for adaptive 3/5 depth)
                        g_2d = g.reshape(rows, cols)
                        denom_cos = (o_hat.float().norm() * g_2d.float().norm()).item() + 1e-8
                        align_cos = float((o_hat.float() * g_2d.float()).sum().item() / denom_cos)
                        state["last_align_cos"] = align_cos
                        align_cos_sum += align_cos
                        muon_matrix_count += 1

                        # 5. Soft-Cautious alignment gate
                        if use_cautious:
                            agree = (o_hat * g_2d > 0).to(o_hat.dtype)
                            mask = cautious_alpha + (1.0 - cautious_alpha) * agree
                            u_mat = (mask * o_hat) / (mask.mean() + 1e-8)
                        else:
                            u_mat = o_hat

                        # 6. Aspect-ratio scaled decoupled update
                        scale = math.sqrt(max(1.0, float(rows) / float(cols)))
                        update = u_mat.reshape(orig_shape).mul_(scale)
                    else:
                        update = b_mat

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)
            else:
                # Auxiliary decoupled AdamW (with optional Soft-Cautious gate)
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    if g.is_sparse:
                        raise RuntimeError("CVRPolarMuon aux AdamW does not support sparse gradients")

                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )
                        state["exp_avg_sq"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )

                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] += 1
                    t = int(state["step"])

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    update = (exp_avg / bc1) / denom

                    if use_cautious:
                        agree = (update * g > 0).to(update.dtype)
                        mask = cautious_alpha + (1.0 - cautious_alpha) * agree
                        update = (mask * update) / (mask.mean() + 1e-8)

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr)

        if muon_matrix_count > 0:
            self.last_diagnostics = {
                "cvr_polar_steps_mean": polar_steps_sum / float(muon_matrix_count),
                "cvr_align_cos_mean": align_cos_sum / float(muon_matrix_count),
                "cvr_vr_clamp_rate": float(vr_clamped_count) / float(muon_matrix_count),
            }
        else:
            self.last_diagnostics = {}
        return loss


# ---------------------------------------------------------------------------
# Candidate 3 Auxiliary Training-Only Modules (0 Inference Parameters!)
# ---------------------------------------------------------------------------

class _AuxRMSNorm(nn.Module):
    """Lightweight fp32-stable RMSNorm for MHP-Lite auxiliary heads."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class _MTP2ShiftHead(nn.Module):
    """Bottleneck horizon-2 shift predictor reusing the model's `lm_head`."""

    def __init__(self, d_model: int, bottleneck_rank: Optional[int] = None) -> None:
        super().__init__()
        r = bottleneck_rank if bottleneck_rank is not None else max(32, d_model // 2)
        self.w_down = nn.Linear(2 * d_model, r, bias=False)
        self.w_up = nn.Linear(r, d_model, bias=False)
        self.norm = _AuxRMSNorm(d_model)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_up.weight)

    def forward(self, h_sel: Tensor, next_emb: Tensor) -> Tensor:
        joined = torch.cat([h_sel, next_emb], dim=-1)
        delta = self.w_up(F.silu(self.w_down(joined)))
        return self.norm(h_sel + delta)


class _LatentPredictor(nn.Module):
    """Zero-vocab low-rank latent predictive-coding predictor (d -> d/4 -> d)."""

    def __init__(self, d_model: int, rank: Optional[int] = None) -> None:
        super().__init__()
        r = rank if rank is not None else max(16, d_model // 4)
        self.w1 = nn.Linear(d_model, r, bias=False)
        self.w2 = nn.Linear(r, d_model, bias=False)
        nn.init.normal_(self.w1.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w2.weight, mean=0.0, std=0.02 / math.sqrt(2.0))

    def forward(self, h_mid: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(h_mid)))


# ---------------------------------------------------------------------------
# Base Hook Interface & StepContext
# ---------------------------------------------------------------------------

@dataclass
class StepContext:
    """Per-step execution context passed to `TrainingMechanism` hooks."""

    step: int
    max_steps: int
    tokens_seen: int
    elapsed_wall_sec: float
    micro_step: int = 0
    grad_accum_steps: int = 1
    lr: float = 0.0
    train_loss_ema: Optional[float] = None
    last_val_loss: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class TrainingMechanism:
    """Base interface for modular, ablatable training mechanisms in Project GENESIS."""

    name: str = "base"

    def __init__(self, config: Optional[MechanismConfig] = None) -> None:
        self.config = config or MechanismConfig(name=self.name, enabled=False)
        self.ablation_flags: Dict[str, bool] = dict(self.config.ablation_flags)
        self.params: Dict[str, Any] = dict(self.config.params)
        self._attached: bool = False

    @property
    def is_active(self) -> bool:
        """Return True if this mechanism performs non-trivial work during training."""
        return bool(self.config.enabled and self.name != "none")

    @property
    def needs_per_token_loss(self) -> bool:
        """Return True if this mechanism wants `aux['per_token_loss']` from model forward."""
        return False

    @property
    def needs_hidden_states(self) -> bool:
        """Return True if this mechanism wants `aux['hidden_states']` / `aux['final_hidden']`."""
        return False

    def flag(self, key: str, default: bool = True) -> bool:
        """Query an ablation flag (`True` = component enabled, `False` = ablated off)."""
        return bool(self.ablation_flags.get(key, default))

    def param(self, key: str, default: Any) -> Any:
        """Query a mechanism hyperparameter from `config.params`."""
        return self.params.get(key, default)

    def build_optimizer(
        self,
        model: nn.Module,
        train_cfg: TrainConfig,
    ) -> Optional[torch.optim.Optimizer]:
        """Optionally return a custom optimizer (e.g. `CVRPolarMuon`), or None for default."""
        return None

    def aux_optimizers(self) -> List[torch.optim.Optimizer]:
        """Return any training-only auxiliary optimizers (unscaled & stepped with GradScaler)."""
        return []

    def aux_parameters(self) -> List[nn.Parameter]:
        """Return any training-only auxiliary parameters (for gradient clipping)."""
        return []

    def attach(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_cfg: TrainConfig,
    ) -> None:
        """Bind mechanism to model, optimizer, and training config before step 0."""
        self._attached = True

    def detach(self, model: nn.Module) -> None:
        """Cleanly restore any temporary model hooks (e.g. ED-Grow layer wrappers)."""
        return None

    def get_step_schedule(
        self,
        step: int,
        max_steps: int,
        base_batch_size: int,
        base_seq_len: int,
    ) -> Dict[str, Any]:
        """Return step-level dynamic batch/seq/depth schedule."""
        return {
            "batch_size": base_batch_size,
            "seq_len": base_seq_len,
            "active_layers": None,
            "layer_scales": None,
        }

    def pre_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ctx: StepContext,
    ) -> Dict[str, float]:
        """Hook called once at the start of each optimizer step (before micro-batches)."""
        return {}

    def transform_batch(
        self,
        batch: TokenBatch,
        ctx: StepContext,
    ) -> TokenBatch:
        """Hook called on each micro-batch before forward pass."""
        return batch

    def compute_loss(
        self,
        model: nn.Module,
        input_ids: Tensor,
        targets: Tensor,
        logits: Tensor,
        base_loss: Tensor,
        aux_metrics: Dict[str, Any],
        ctx: StepContext,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """Hook called after forward pass to compute modified/weighted/auxiliary loss."""
        return base_loss, {}

    def modify_gradients(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ctx: StepContext,
    ) -> Dict[str, float]:
        """Hook called after backward + unscale and BEFORE gradient clipping & optimizer.step()."""
        return {}

    def post_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ctx: StepContext,
    ) -> Dict[str, float]:
        """Hook called immediately after optimizer.step()."""
        return {}

    def state_dict(self) -> Dict[str, Any]:
        """Return serializable mechanism state for exact checkpoint resumption."""
        return {
            "name": self.name,
            "ablation_flags": dict(self.ablation_flags),
            "params": dict(self.params),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore mechanism state from checkpoint."""
        if "ablation_flags" in state:
            self.ablation_flags = dict(state["ablation_flags"])
        if "params" in state:
            self.params = dict(state["params"])


class NullMechanism(TrainingMechanism):
    """Zero-overhead identity mechanism used for pure AdamW / Muon baselines."""

    name: str = "none"

    @property
    def is_active(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Preset Ablation Flag Defaults per Registered Mechanism Name
# ---------------------------------------------------------------------------

ALL_ABLATION_FLAGS: Tuple[str, ...] = (
    "use_cvr_polarmuon",
    "use_polar_express",
    "use_vr_mars",
    "use_normuon_row_norm",
    "use_cautious_mask",
    "use_salt",
    "use_ed_grow",
    "use_ec_ramp",
    "use_mhp_mtp2",
    "use_mhp_latent",
)

MECHANISM_FLAG_PRESETS: Dict[str, Dict[str, bool]] = {
    "none": {k: False for k in ALL_ABLATION_FLAGS},
    "cvr_polarmuon": {
        "use_cvr_polarmuon": True,
        "use_polar_express": True,
        "use_vr_mars": True,
        "use_normuon_row_norm": True,
        "use_cautious_mask": True,
        "use_salt": False,
        "use_ed_grow": False,
        "use_ec_ramp": False,
        "use_mhp_mtp2": False,
        "use_mhp_latent": False,
    },
    "salt_ed": {
        "use_cvr_polarmuon": False,
        "use_polar_express": False,
        "use_vr_mars": False,
        "use_normuon_row_norm": False,
        "use_cautious_mask": False,
        "use_salt": True,
        "use_ed_grow": True,
        "use_ec_ramp": True,
        "use_mhp_mtp2": False,
        "use_mhp_latent": False,
    },
    "mhp_lite": {
        "use_cvr_polarmuon": False,
        "use_polar_express": False,
        "use_vr_mars": False,
        "use_normuon_row_norm": False,
        "use_cautious_mask": False,
        "use_salt": False,
        "use_ed_grow": False,
        "use_ec_ramp": False,
        "use_mhp_mtp2": True,
        "use_mhp_latent": True,
    },
    "genesis_spore": {k: True for k in ALL_ABLATION_FLAGS},
}


# ---------------------------------------------------------------------------
# Unified Flagship & Standalone Implementation: GenesisTrainingMechanism
# ---------------------------------------------------------------------------

class GenesisTrainingMechanism(TrainingMechanism):
    """Unified implementation of `cvr_polarmuon`, `salt_ed`, `mhp_lite`, and `genesis_spore`.

    Every sub-component is controlled by its boolean entry in
    `MechanismConfig.ablation_flags`, overriding the named preset defaults.
    """

    def __init__(
        self,
        config: Optional[MechanismConfig] = None,
        model: Optional[nn.Module] = None,
        train_cfg: Optional[TrainConfig] = None,
    ) -> None:
        cfg = config or MechanismConfig(name="genesis_spore", enabled=True)
        self.name = cfg.name.strip().lower()
        if self.name not in MECHANISM_FLAG_PRESETS:
            raise ValueError(
                f"Unknown mechanism {cfg.name!r}. Expected one of {sorted(MECHANISM_FLAG_PRESETS)}"
            )
        super().__init__(cfg)

        # Resolve final ablation flags = preset defaults overridden by explicit user flags
        resolved = dict(MECHANISM_FLAG_PRESETS[self.name])
        for k, v in cfg.ablation_flags.items():
            resolved[k] = bool(v)
        self.ablation_flags = resolved

        # Attached references & runtime state
        self._model: Optional[nn.Module] = None
        self._optimizer: Optional[torch.optim.Optimizer] = None
        self._train_cfg: Optional[TrainConfig] = None
        self._device: torch.device = torch.device("cpu")
        self._vocab_size: int = 0
        self._d_model: int = 0
        self._n_layers: int = 0

        # SALT state
        self._vocab_loss_ema: Optional[Tensor] = None

        # ED-Grow state
        self._last_step: int = 0
        self._ed_phase1_active: Set[int] = set()
        self._ed_expanded: bool = False
        self._ed_grow_step: Optional[int] = None
        self._ed_loss_history: List[float] = []
        self._ed_current_active: Optional[Set[int]] = None
        self._ed_current_scales: Optional[Dict[int, float]] = None
        self._orig_layer_forwards: Dict[int, Callable[..., Any]] = {}

        # MHP-Lite training-only auxiliary modules & optimizer
        self._mtp_head: Optional[_MTP2ShiftHead] = None
        self._latent_pred: Optional[_LatentPredictor] = None
        self._aux_optimizer: Optional[torch.optim.AdamW] = None
        self._base_group0_lr: float = 0.0

        # Pending state if load_state_dict is called before attach()
        self._pending_state: Optional[Dict[str, Any]] = None

        if model is not None and train_cfg is not None:
            self.attach(model, None, train_cfg)  # type: ignore[arg-type]

    @property
    def is_active(self) -> bool:
        if not self.config.enabled or self.name == "none":
            return False
        return any(self.ablation_flags.values())

    @property
    def needs_per_token_loss(self) -> bool:
        return bool(self.is_active and (self.flag("use_salt", False) or self.flag("use_mhp_mtp2", False)))

    @property
    def needs_hidden_states(self) -> bool:
        return bool(
            self.is_active and (self.flag("use_mhp_mtp2", False) or self.flag("use_mhp_latent", False))
        )

    # ------------------------------------------------------------------
    # Optimizer Builder (Candidate 1: CVR-PolarMuon)
    # ------------------------------------------------------------------

    def build_optimizer(
        self,
        model: nn.Module,
        train_cfg: TrainConfig,
    ) -> Optional[torch.optim.Optimizer]:
        if not self.is_active or not self.flag("use_cvr_polarmuon", False):
            return None

        groups = partition_parameters(model, for_muon=True)
        muon_p = [p for _, p in groups["muon"]]
        adamw_decay_p = [p for _, p in groups["adamw_decay"]]
        adamw_no_decay_p = [p for _, p in groups["adamw_no_decay"]]

        muon_lr = float(self.param("muon_lr", train_cfg.muon_lr))
        adamw_lr = float(self.param("adamw_lr", train_cfg.lr))
        muon_wd = float(self.param("muon_weight_decay", min(train_cfg.weight_decay, 0.01)))
        polar_steps = int(self.param("polar_steps", 3))
        adaptive_polar = bool(self.param("adaptive_polar_steps", True))
        tau_align = float(self.param("tau_align", 0.02))
        vr_gamma = float(self.param("vr_gamma", 0.25))
        vr_clip = float(self.param("vr_clip", 2.0))
        row_beta2 = float(self.param("row_beta2", 0.95))
        cautious_alpha = float(self.param("cautious_alpha", 0.15))

        use_polar = self.flag("use_polar_express", True)
        use_vr = self.flag("use_vr_mars", True)
        use_row_norm = self.flag("use_normuon_row_norm", True)
        use_cautious = self.flag("use_cautious_mask", True)

        param_groups: List[Dict[str, Any]] = []
        if muon_p:
            param_groups.append(
                {
                    "params": muon_p,
                    "use_muon": True,
                    "lr": muon_lr,
                    "weight_decay": muon_wd,
                    "momentum": train_cfg.muon_momentum,
                    "nesterov": True,
                    "polar_steps": polar_steps,
                    "adaptive_polar_steps": adaptive_polar,
                    "tau_align": tau_align,
                    "vr_gamma": vr_gamma,
                    "vr_clip": vr_clip,
                    "row_beta2": row_beta2,
                    "cautious_alpha": cautious_alpha,
                    "use_polar_express": use_polar,
                    "use_vr_mars": use_vr,
                    "use_normuon_row_norm": use_row_norm,
                    "use_cautious_mask": use_cautious,
                    "group_name": "cvr_polarmuon",
                }
            )
        if adamw_decay_p:
            param_groups.append(
                {
                    "params": adamw_decay_p,
                    "use_muon": False,
                    "lr": adamw_lr,
                    "weight_decay": train_cfg.weight_decay,
                    "betas": train_cfg.betas,
                    "eps": train_cfg.eps,
                    "cautious_alpha": cautious_alpha,
                    "use_cautious_mask": use_cautious,
                    "group_name": "cvr_adamw_decay",
                }
            )
        if adamw_no_decay_p:
            param_groups.append(
                {
                    "params": adamw_no_decay_p,
                    "use_muon": False,
                    "lr": adamw_lr,
                    "weight_decay": 0.0,
                    "betas": train_cfg.betas,
                    "eps": train_cfg.eps,
                    "cautious_alpha": cautious_alpha,
                    "use_cautious_mask": use_cautious,
                    "group_name": "cvr_adamw_no_decay",
                }
            )

        return CVRPolarMuon(
            param_groups,
            lr=muon_lr,
            weight_decay=muon_wd,
            momentum=train_cfg.muon_momentum,
            nesterov=True,
            polar_steps=polar_steps,
            adaptive_polar_steps=adaptive_polar,
            tau_align=tau_align,
            vr_gamma=vr_gamma,
            vr_clip=vr_clip,
            row_beta2=row_beta2,
            cautious_alpha=cautious_alpha,
            adamw_betas=train_cfg.betas,
            adamw_eps=train_cfg.eps,
            use_polar_express=use_polar,
            use_vr_mars=use_vr,
            use_normuon_row_norm=use_row_norm,
            use_cautious_mask=use_cautious,
        )

    def aux_optimizers(self) -> List[torch.optim.Optimizer]:
        if self._aux_optimizer is not None:
            return [self._aux_optimizer]
        return []

    def aux_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        if self._mtp_head is not None:
            params.extend(self._mtp_head.parameters())
        if self._latent_pred is not None:
            params.extend(self._latent_pred.parameters())
        return params

    # ------------------------------------------------------------------
    # Attachment & Model Introspection
    # ------------------------------------------------------------------

    def _infer_model_dims(self, model: nn.Module) -> Tuple[int, int, int, torch.device]:
        device = next(model.parameters()).device
        cfg = getattr(model, "cfg", None)
        vocab_size = int(getattr(cfg, "vocab_size", 0)) if cfg is not None else 0
        d_model = int(getattr(cfg, "d_model", 0)) if cfg is not None else 0
        n_layers = int(getattr(cfg, "n_layers", 0)) if cfg is not None else 0

        if vocab_size == 0 and hasattr(model, "tok_emb") and isinstance(model.tok_emb, nn.Embedding):
            vocab_size = int(model.tok_emb.num_embeddings)
            d_model = d_model or int(model.tok_emb.embedding_dim)
        if vocab_size == 0 and hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
            vocab_size = int(model.lm_head.out_features)
            d_model = d_model or int(model.lm_head.in_features)
        if n_layers == 0 and hasattr(model, "layers") and isinstance(model.layers, nn.ModuleList):
            n_layers = len(model.layers)

        return vocab_size, d_model, n_layers, device

    def attach(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        train_cfg: TrainConfig,
    ) -> None:
        self._model = model
        self._optimizer = optimizer
        self._train_cfg = train_cfg
        self._attached = True
        if optimizer is not None and len(optimizer.param_groups) > 0:
            self._base_group0_lr = float(optimizer.param_groups[0]["lr"])
        else:
            self._base_group0_lr = float(train_cfg.lr)

        self._vocab_size, self._d_model, self._n_layers, self._device = self._infer_model_dims(model)

        # Initialize SALT vocabulary EMA buffer
        if self.flag("use_salt", False) and self._vocab_size > 0:
            init_val = math.log(max(2, self._vocab_size))
            self._vocab_loss_ema = torch.full(
                (self._vocab_size,), init_val, dtype=torch.float32, device=self._device
            )

        # Initialize ED-Grow phase-1 active layer set: {0, 2, 4, ...} U {L - 1}
        if self.flag("use_ed_grow", False) and self._n_layers > 2:
            self._ed_phase1_active = set(range(0, self._n_layers, 2)) | {self._n_layers - 1}
            self._ed_expanded = False
            self._ed_grow_step = None
        else:
            self._ed_phase1_active = set(range(self._n_layers))
            self._ed_expanded = True

        # Initialize MHP-Lite training-only heads & auxiliary AdamW
        aux_params: List[nn.Parameter] = []
        if self.flag("use_mhp_mtp2", False) and self._d_model > 0:
            rank = self.param("mtp_bottleneck_rank", None)
            self._mtp_head = _MTP2ShiftHead(self._d_model, bottleneck_rank=rank).to(self._device)
            aux_params.extend(self._mtp_head.parameters())
        if self.flag("use_mhp_latent", False) and self._d_model > 0:
            rank = self.param("latent_pred_rank", None)
            self._latent_pred = _LatentPredictor(self._d_model, rank=rank).to(self._device)
            aux_params.extend(self._latent_pred.parameters())

        if aux_params:
            aux_lr = float(self.param("mhp_aux_lr", train_cfg.lr))
            self._aux_optimizer = torch.optim.AdamW(
                aux_params,
                lr=aux_lr,
                betas=train_cfg.betas,
                eps=train_cfg.eps,
                weight_decay=0.0,
            )

        if self._pending_state is not None:
            pending = self._pending_state
            self._pending_state = None
            self.load_state_dict(pending)

    def detach(self, model: nn.Module) -> None:
        self._restore_layer_wrappers(model)
        if hasattr(model, "reset_elastic_depth"):
            model.reset_elastic_depth()
        elif hasattr(model, "set_elastic_depth"):
            model.set_elastic_depth(None, None)
        else:
            if hasattr(model, "active_layers"):
                setattr(model, "active_layers", None)
            if hasattr(model, "layer_scales"):
                setattr(model, "layer_scales", None)

    # ------------------------------------------------------------------
    # Dynamic Schedule: EC-Ramp & ED-Grow
    # ------------------------------------------------------------------

    def get_step_schedule(
        self,
        step: int,
        max_steps: int,
        base_batch_size: int,
        base_seq_len: int,
    ) -> Dict[str, Any]:
        # EC-Ramp: constant-token elastic context curriculum
        eff_bsz = int(base_batch_size)
        eff_seq = int(base_seq_len)
        ec_stage = 3

        if self.is_active and self.flag("use_ec_ramp", False):
            min_trigger_seq = int(self.param("ec_min_seq_len", 256))
            if base_seq_len >= min_trigger_seq:
                frac = float(step) / float(max(1, max_steps))
                s1_end = float(self.param("ec_stage1_frac", 0.10))
                s2_end = float(self.param("ec_stage2_frac", 0.25))
                if frac < s1_end and base_seq_len % 4 == 0:
                    cand = max(64 if min_trigger_seq >= 256 else 16, base_seq_len // 4)
                    if base_seq_len % cand == 0:
                        eff_seq = cand
                        eff_bsz = base_batch_size * (base_seq_len // eff_seq)
                        ec_stage = 1
                elif frac < s2_end and base_seq_len % 2 == 0:
                    cand = max(128 if min_trigger_seq >= 256 else 32, base_seq_len // 2)
                    if base_seq_len % cand == 0:
                        eff_seq = cand
                        eff_bsz = base_batch_size * (base_seq_len // eff_seq)
                        ec_stage = 2

        # ED-Grow: elastic active-depth schedule
        active_layers: Optional[Set[int]] = None
        layer_scales: Optional[Dict[int, float]] = None

        if self.is_active and self.flag("use_ed_grow", False) and self._n_layers > 2:
            if not self._ed_expanded:
                active_layers = set(self._ed_phase1_active)
                layer_scales = {
                    i: (1.0 if i in self._ed_phase1_active else 0.0)
                    for i in range(self._n_layers)
                }
            else:
                grow_step = self._ed_grow_step if self._ed_grow_step is not None else 0
                w_ramp = int(
                    self.param(
                        "ed_ramp_steps",
                        max(1, min(100, int(0.05 * max(1, max_steps)))),
                    )
                )
                elapsed_grow = max(0, step - grow_step)
                ramp_gamma = min(1.0, float(elapsed_grow) / float(max(1, w_ramp)))
                active_layers = set(range(self._n_layers))
                layer_scales = {
                    i: (1.0 if i in self._ed_phase1_active else ramp_gamma)
                    for i in range(self._n_layers)
                }

        return {
            "batch_size": eff_bsz,
            "seq_len": eff_seq,
            "ec_stage": ec_stage,
            "active_layers": active_layers,
            "layer_scales": layer_scales,
        }

    # ------------------------------------------------------------------
    # ED-Grow Helpers: Native Model Hook + BaselineTransformer Wrapper
    # ------------------------------------------------------------------

    def _restore_layer_wrappers(self, model: nn.Module) -> None:
        if not self._orig_layer_forwards:
            return
        layers = getattr(model, "layers", None)
        if isinstance(layers, nn.ModuleList):
            for idx, orig_fn in list(self._orig_layer_forwards.items()):
                if 0 <= idx < len(layers):
                    layers[idx].forward = orig_fn  # type: ignore[method-assign]
        self._orig_layer_forwards.clear()

    def _apply_elastic_depth(
        self,
        model: nn.Module,
        active_layers: Optional[Set[int]],
        layer_scales: Optional[Dict[int, float]],
    ) -> None:
        self._ed_current_active = active_layers
        self._ed_current_scales = layer_scales

        # Native GenesisModel hook (preferred — zero wrapper overhead)
        if hasattr(model, "set_elastic_depth"):
            model.set_elastic_depth(active_layers, layer_scales)
            return
        if hasattr(model, "active_layers") and hasattr(model, "layer_scales"):
            setattr(model, "active_layers", active_layers)
            setattr(model, "layer_scales", layer_scales)
            return

        # Fallback for BaselineTransformer or any standard ModuleList(layers) model:
        # Wrap dormant/ramping layers cleanly without modifying state_dict keys!
        layers = getattr(model, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            return

        if active_layers is None or (
            len(active_layers) == len(layers)
            and (layer_scales is None or all(v >= 1.0 - 1e-7 for v in layer_scales.values()))
        ):
            self._restore_layer_wrappers(model)
            return

        for idx, layer in enumerate(layers):
            if idx not in self._orig_layer_forwards:
                self._orig_layer_forwards[idx] = layer.forward

            orig_fn = self._orig_layer_forwards[idx]
            is_active = idx in active_layers
            scale = 1.0 if layer_scales is None else float(layer_scales.get(idx, 1.0))

            if not is_active:
                def _bypass_forward(x: Tensor, *args: Any, **kwargs: Any) -> Tensor:
                    return x

                layer.forward = _bypass_forward  # type: ignore[method-assign]
            elif scale < 1.0 - 1e-7:
                def _scaled_forward(
                    x: Tensor,
                    *args: Any,
                    _orig: Callable[..., Any] = orig_fn,
                    _s: float = scale,
                    **kwargs: Any,
                ) -> Any:
                    out = _orig(x, *args, **kwargs)
                    if isinstance(out, tuple):
                        return (x + _s * (out[0] - x),) + out[1:]
                    return x + _s * (out - x)

                layer.forward = _scaled_forward  # type: ignore[method-assign]
            else:
                layer.forward = orig_fn  # type: ignore[method-assign]

    @torch.no_grad()
    def _execute_ed_grow_copy(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
    ) -> int:
        """One-time zero-spike copy from active predecessor layers into dormant layers."""
        layers = getattr(model, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            return 0

        copied = 0
        for idx in range(len(layers)):
            if idx in self._ed_phase1_active:
                continue
            predecessors = [j for j in self._ed_phase1_active if j < idx]
            if not predecessors:
                continue
            src_idx = max(predecessors)
            src_sd = layers[src_idx].state_dict()
            dst_sd = layers[idx].state_dict()
            # Copy all matching-shape keys (handles Layer 0 -> Layer 1 in GenesisModel
            # where Layer 0 has no DVR `v_res_gate` while Layer 1 keeps its smooth init)
            compatible = {
                k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape
            }
            layers[idx].load_state_dict(compatible, strict=False)
            copied += 1

            # Reset optimizer state for newly activated layer params so they adapt cleanly
            if optimizer is not None:
                for p in layers[idx].parameters():
                    optimizer.state.pop(p, None)
        return copied

    def _should_trigger_ed_grow(self, step: int, max_steps: int, train_loss_ema: Optional[float]) -> bool:
        if self._ed_expanded or self._n_layers <= 2:
            return False

        grow_frac = float(self.param("ed_grow_fraction", 0.25))
        t_grow = max(1, int(round(grow_frac * max_steps)))
        if step >= t_grow:
            return True

        # Optional early plateau trigger after 0.15 * max_steps
        if train_loss_ema is not None:
            self._ed_loss_history.append(float(train_loss_ema))
            plateau_min_frac = float(self.param("ed_plateau_min_frac", 0.15))
            plateau_window = int(self.param("ed_plateau_window", 20))
            delta_plateau = float(self.param("ed_delta_plateau", 0.002))
            if (
                step >= max(2, int(plateau_min_frac * max_steps))
                and len(self._ed_loss_history) > plateau_window
            ):
                prev = self._ed_loss_history[-1 - plateau_window]
                curr = self._ed_loss_history[-1]
                rel_impr = (prev - curr) / max(abs(prev), 1e-8)
                if rel_impr < delta_plateau:
                    return True
        return False

    # ------------------------------------------------------------------
    # Hook 1: pre_step / on_step_start
    # ------------------------------------------------------------------

    def on_step_start(
        self,
        step: int,
        max_steps: int,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        train_loss_ema: Optional[float] = None,
    ) -> Dict[str, float]:
        """Step-start hook matching `research/hypotheses.md` §3.4."""
        self._last_step = int(step)
        metrics: Dict[str, float] = {}

        if self._aux_optimizer is not None:
            self._aux_optimizer.zero_grad(set_to_none=True)

        if self.flag("use_ed_grow", False) and self._n_layers > 2:
            if self._should_trigger_ed_grow(step, max_steps, train_loss_ema):
                copied = self._execute_ed_grow_copy(model, optimizer)
                self._ed_expanded = True
                self._ed_grow_step = int(step)
                metrics["ed_grow_copied_layers"] = float(copied)

            base_bsz = self._train_cfg.batch_size if self._train_cfg else 1
            base_seq = self._train_cfg.seq_len if self._train_cfg else 128
            sched = self.get_step_schedule(step, max_steps, base_bsz, base_seq)
            self._apply_elastic_depth(model, sched["active_layers"], sched["layer_scales"])

            active_n = len(sched["active_layers"]) if sched["active_layers"] is not None else self._n_layers
            scales = sched["layer_scales"] or {}
            dormant_scales = [
                v for i, v in scales.items() if i not in self._ed_phase1_active
            ]
            metrics["ed_active_layers"] = float(active_n)
            metrics["ed_dormant_scale"] = (
                sum(dormant_scales) / len(dormant_scales) if dormant_scales else 1.0
            )

        return metrics

    def pre_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ctx: StepContext,
    ) -> Dict[str, float]:
        return self.on_step_start(
            step=ctx.step,
            max_steps=ctx.max_steps,
            model=model,
            optimizer=optimizer,
            train_loss_ema=ctx.train_loss_ema,
        )

    # ------------------------------------------------------------------
    # Hook 2: transform_batch (EC-Ramp constant-token reshaping)
    # ------------------------------------------------------------------

    def transform_batch(
        self,
        batch: TokenBatch,
        ctx: StepContext,
    ) -> TokenBatch:
        if not self.flag("use_ec_ramp", False):
            return batch

        bsz, seq_len = batch.input_ids.shape
        sched = self.get_step_schedule(ctx.step, ctx.max_steps, bsz, seq_len)
        target_seq = int(sched["seq_len"])
        if target_seq < seq_len and seq_len % target_seq == 0:
            factor = seq_len // target_seq
            new_x = batch.input_ids.reshape(bsz * factor, target_seq)
            new_y = batch.targets.reshape(bsz * factor, target_seq)
            ctx.extra["ec_seq_len"] = float(target_seq)
            ctx.extra["ec_stage"] = float(sched["ec_stage"])
            return TokenBatch(
                input_ids=new_x,
                targets=new_y,
                sample_indices=batch.sample_indices,
                epoch=batch.epoch,
                cursor=batch.cursor,
            )
        ctx.extra["ec_seq_len"] = float(seq_len)
        ctx.extra["ec_stage"] = float(sched["ec_stage"])
        return batch

    # ------------------------------------------------------------------
    # Hook 3: compute_loss (SALT + MHP-Lite)
    # ------------------------------------------------------------------

    def _compute_salt_loss(
        self,
        per_token_loss: Tensor,
        targets: Tensor,
        step: int,
        max_steps: int,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """Reference-free vocabulary-EMA excess-loss token weighting (SALT)."""
        metrics: Dict[str, float] = {}
        flat_loss = per_token_loss.reshape(-1)
        flat_y = targets.reshape(-1)
        valid_mask = (flat_y >= 0) & (flat_y < self._vocab_size)
        valid_loss = flat_loss[valid_mask]
        valid_y = flat_y[valid_mask]

        if valid_loss.numel() == 0:
            return flat_loss.mean(), metrics

        if self._vocab_loss_ema is None or self._vocab_loss_ema.device != valid_loss.device:
            if self._vocab_loss_ema is None:
                init_val = math.log(max(2, self._vocab_size))
                self._vocab_loss_ema = torch.full(
                    (self._vocab_size,), init_val, dtype=torch.float32, device=valid_loss.device
                )
            else:
                self._vocab_loss_ema = self._vocab_loss_ema.to(valid_loss.device)

        salt_start = int(
            self.param("salt_start_step", min(20, max(1, max_steps // 10)))
        )
        gamma_ref = float(self.param("salt_gamma_ref", 0.5))
        base_p_keep = float(self.param("salt_p_keep", 0.5))
        q_low = float(self.param("salt_q", 0.25))
        beta_unbias = float(self.param("salt_beta_unbias", 0.25))
        rho_ema = float(self.param("salt_rho_ema", 0.02))
        decay_ratio = float(
            self.param("decay_ratio", self._train_cfg.decay_ratio if self._train_cfg else 0.2)
        )

        loss_det = valid_loss.detach().float()

        if step < salt_start:
            # Warm up vocab EMA without altering uniform loss
            out_loss = valid_loss.mean()
            metrics["salt_active"] = 0.0
            metrics["salt_p_keep"] = 1.0
        else:
            # Linearly anneal p_keep -> 1.0 during final WSD decay phase
            decay_start = int(round((1.0 - decay_ratio) * max_steps))
            if step >= decay_start and max_steps > decay_start:
                prog = min(1.0, float(step - decay_start) / float(max(1, max_steps - decay_start)))
                p_keep = base_p_keep + (1.0 - base_p_keep) * prog
            else:
                p_keep = base_p_keep
            p_keep = min(1.0, max(0.05, p_keep))

            ref_ema = self._vocab_loss_ema[valid_y]
            excess = loss_det - gamma_ref * ref_ema

            if p_keep >= 1.0 - 1e-6:
                weights = torch.ones_like(loss_det)
            else:
                tau = torch.quantile(excess, 1.0 - p_keep)
                high_mask = excess >= tau
                low_mask = ~high_mask

                # InfoBatch-blended unbiased Bernoulli sampling on low-learnability tokens
                bern = (torch.rand_like(loss_det) < q_low).float()
                low_scale = (1.0 - beta_unbias) * 0.5 + (beta_unbias / max(q_low, 1e-6))
                weights = torch.where(
                    high_mask,
                    torch.ones_like(loss_det),
                    bern * low_scale,
                )

            w_sum = weights.sum().clamp(min=1e-8)
            out_loss = (weights.to(valid_loss.dtype) * valid_loss).sum() / w_sum.to(valid_loss.dtype)
            metrics["salt_active"] = 1.0
            metrics["salt_p_keep"] = p_keep
            metrics["salt_nonzero_frac"] = float((weights > 0).float().mean().item())
            metrics["salt_excess_mean"] = float(excess.mean().item())

        # Vectorized online scatter-mean update of vocabulary EMA (detached)
        with torch.no_grad():
            counts = torch.bincount(valid_y, minlength=self._vocab_size).float()
            sums = torch.zeros(self._vocab_size, dtype=torch.float32, device=valid_loss.device)
            sums.scatter_add_(0, valid_y, loss_det)
            present = counts > 0
            if present.any():
                batch_mean = sums[present] / counts[present]
                self._vocab_loss_ema[present] = (
                    (1.0 - rho_ema) * self._vocab_loss_ema[present] + rho_ema * batch_mean
                )

        return out_loss, metrics

    def _compute_mhp_losses(
        self,
        model: nn.Module,
        targets: Tensor,
        per_token_loss: Optional[Tensor],
        aux_metrics: Dict[str, Any],
        step: int,
        max_steps: int,
    ) -> Tuple[Optional[Tensor], Dict[str, float]]:
        """Compute cosine-squared annealed MHP-Lite horizon-2 MTP + latent PC loss."""
        metrics: Dict[str, float] = {}
        anneal_horizon = float(self.param("mhp_anneal_frac", 0.85)) * float(max(1, max_steps))
        prog = min(1.0, float(step) / max(anneal_horizon, 1.0))
        w_aux = math.cos(0.5 * math.pi * prog) ** 2
        metrics["mhp_w_aux"] = w_aux

        if w_aux <= 1e-7:
            return None, metrics

        lambda_mtp = float(self.param("mhp_lambda_mtp", 0.20))
        lambda_lat = float(self.param("mhp_lambda_lat", 0.05))
        k_mtp_frac = float(self.param("mhp_top_frac", 0.25))

        final_hidden: Optional[Tensor] = aux_metrics.get("final_hidden")
        if final_hidden is None:
            return None, metrics

        total_aux: Optional[Tensor] = None
        B, T, D = final_hidden.shape

        # 1. Surprisal-subsampled Horizon-2 MTP reusing model.lm_head
        if (
            self.flag("use_mhp_mtp2", False)
            and self._mtp_head is not None
            and T >= 2
            and hasattr(model, "tok_emb")
            and hasattr(model, "lm_head")
        ):
            y_next = targets[:, :-1]  # y_{t+1}
            y_next2 = targets[:, 1:]  # y_{t+2}
            valid = (y_next >= 0) & (y_next2 >= 0)

            flat_valid = valid.reshape(-1)
            valid_idx = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
            if valid_idx.numel() > 0:
                if per_token_loss is not None:
                    scores = per_token_loss[:, :-1].detach().reshape(-1)[valid_idx]
                else:
                    scores = torch.ones(valid_idx.numel(), device=final_hidden.device)

                k_sel = max(1, int(math.ceil(k_mtp_frac * valid_idx.numel())))
                k_sel = min(k_sel, int(valid_idx.numel()))
                _, top_rel = torch.topk(scores, k=k_sel, largest=True, sorted=False)
                sel_idx = valid_idx[top_rel]

                h_flat = final_hidden[:, :-1, :].reshape(-1, D)[sel_idx]
                y1_sel = y_next.reshape(-1)[sel_idx]
                y2_sel = y_next2.reshape(-1)[sel_idx]

                with torch.no_grad():
                    e_next = model.tok_emb(y1_sel).detach().to(dtype=h_flat.dtype)

                z_mtp = self._mtp_head(h_flat, e_next)
                lm_weight = model.lm_head.weight.to(dtype=z_mtp.dtype)
                mtp_logits = F.linear(z_mtp, lm_weight)

                cfg = getattr(model, "cfg", None)
                softcap = getattr(cfg, "logit_softcap", None) if cfg is not None else None
                if softcap is not None:
                    cap = float(softcap)
                    mtp_logits = cap * torch.tanh(mtp_logits / cap)

                l_mtp2 = F.cross_entropy(mtp_logits.float(), y2_sel)
                metrics["mhp_mtp2_loss"] = float(l_mtp2.detach().item())
                total_aux = lambda_mtp * l_mtp2

        # 2. Zero-vocab mid-to-final latent predictive-coding consistency loss
        if self.flag("use_mhp_latent", False) and self._latent_pred is not None and T >= 2:
            mid_hidden: Optional[Tensor] = aux_metrics.get("mid_hidden")
            if mid_hidden is None:
                h_list = aux_metrics.get("hidden_states")
                if isinstance(h_list, list) and len(h_list) > 0:
                    mid_idx = max(0, (len(h_list) // 2) - 1)
                    mid_hidden = h_list[mid_idx]

            if mid_hidden is not None:
                pred_h = self._latent_pred(mid_hidden[:, :-1, :]).float()
                target_h = final_hidden[:, 1:, :].detach().float()
                dot = (pred_h * target_h).sum(dim=-1)
                denom = pred_h.norm(dim=-1) * target_h.norm(dim=-1) + 1e-8
                l_lat = (1.0 - dot / denom).mean()
                metrics["mhp_latent_loss"] = float(l_lat.detach().item())
                lat_term = lambda_lat * l_lat
                total_aux = lat_term if total_aux is None else (total_aux + lat_term)

        if total_aux is not None:
            return total_aux * w_aux, metrics
        return None, metrics

    def compute_loss(
        self,
        model: nn.Module,
        input_ids: Tensor,
        targets: Tensor,
        logits: Tensor,
        base_loss: Tensor,
        aux_metrics: Dict[str, Any],
        ctx: StepContext,
    ) -> Tuple[Tensor, Dict[str, float]]:
        metrics: Dict[str, float] = {}
        if "ec_seq_len" in ctx.extra:
            metrics["ec_seq_len"] = float(ctx.extra["ec_seq_len"])
            metrics["ec_stage"] = float(ctx.extra.get("ec_stage", 3.0))

        per_token_loss: Optional[Tensor] = aux_metrics.get("per_token_loss")
        if per_token_loss is None and self.needs_per_token_loss:
            per_token_loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(targets)

        # Main loss (SALT-reweighted or uniform base_loss)
        if self.flag("use_salt", False) and per_token_loss is not None:
            main_loss, salt_m = self._compute_salt_loss(
                per_token_loss, targets, ctx.step, ctx.max_steps
            )
            metrics.update(salt_m)
        else:
            main_loss = base_loss

        # MHP-Lite auxiliary loss (top-25% horizon-2 MTP + latent predictive coding)
        if self.flag("use_mhp_mtp2", False) or self.flag("use_mhp_latent", False):
            aux_loss, mhp_m = self._compute_mhp_losses(
                model, targets, per_token_loss, aux_metrics, ctx.step, ctx.max_steps
            )
            metrics.update(mhp_m)
            if aux_loss is not None:
                total_loss = main_loss + aux_loss
            else:
                total_loss = main_loss
        else:
            total_loss = main_loss

        return total_loss, metrics

    # ------------------------------------------------------------------
    # Hook 4 & 5: post_step / on_after_backward (Telemetry & Aux Sync)
    # ------------------------------------------------------------------

    def on_after_backward(
        self,
        step: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """Optional post-backward hook matching `research/hypotheses.md` §3.4."""
        return {}

    def post_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ctx: StepContext,
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        # Sync auxiliary optimizer LR to track main scheduler multiplier cleanly
        # (uses base group-0 LR so Muon/CVR-PolarMuon 0.02 lr never inflates aux AdamW lr)
        if self._aux_optimizer is not None and ctx.lr > 0.0 and self._train_cfg is not None:
            ref_lr = self._base_group0_lr if self._base_group0_lr > 0.0 else self._train_cfg.lr
            ratio = ctx.lr / max(ref_lr, 1e-12)
            aux_base = float(self.param("mhp_aux_lr", self._train_cfg.lr))
            for g in self._aux_optimizer.param_groups:
                g["lr"] = aux_base * ratio

        if isinstance(optimizer, CVRPolarMuon) and optimizer.last_diagnostics:
            metrics.update(optimizer.last_diagnostics)
        return metrics

    # ------------------------------------------------------------------
    # Exact Checkpoint Serialization & Resumption
    # ------------------------------------------------------------------

    def state_dict(self) -> Dict[str, Any]:
        state = super().state_dict()
        state.update(
            {
                "last_step": self._last_step,
                "base_group0_lr": self._base_group0_lr,
                "vocab_size": self._vocab_size,
                "vocab_loss_ema": (
                    self._vocab_loss_ema.detach().cpu()
                    if self._vocab_loss_ema is not None
                    else None
                ),
                "ed_phase1_active": sorted(self._ed_phase1_active),
                "ed_expanded": self._ed_expanded,
                "ed_grow_step": self._ed_grow_step,
                "ed_loss_history": list(self._ed_loss_history[-256:]),
                "mtp_head_state": (
                    self._mtp_head.state_dict() if self._mtp_head is not None else None
                ),
                "latent_pred_state": (
                    self._latent_pred.state_dict() if self._latent_pred is not None else None
                ),
                "aux_optimizer_state": (
                    self._aux_optimizer.state_dict() if self._aux_optimizer is not None else None
                ),
            }
        )
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        super().load_state_dict(state)
        if not self._attached:
            self._pending_state = dict(state)
            return

        if state.get("vocab_loss_ema") is not None:
            ema = state["vocab_loss_ema"]
            if isinstance(ema, torch.Tensor):
                self._vocab_loss_ema = ema.to(device=self._device, dtype=torch.float32)

        self._last_step = int(state.get("last_step", 0))
        if "base_group0_lr" in state and float(state["base_group0_lr"]) > 0.0:
            self._base_group0_lr = float(state["base_group0_lr"])
        if "ed_phase1_active" in state:
            self._ed_phase1_active = set(int(x) for x in state["ed_phase1_active"])
        self._ed_expanded = bool(state.get("ed_expanded", self._ed_expanded))
        self._ed_grow_step = state.get("ed_grow_step", self._ed_grow_step)
        self._ed_loss_history = [float(x) for x in state.get("ed_loss_history", [])]

        if self.flag("use_ed_grow", False) and self._model is not None and self._train_cfg is not None:
            sched = self.get_step_schedule(
                self._last_step,
                self._train_cfg.max_steps,
                self._train_cfg.batch_size,
                self._train_cfg.seq_len,
            )
            self._apply_elastic_depth(self._model, sched["active_layers"], sched["layer_scales"])

        if self._mtp_head is not None and state.get("mtp_head_state") is not None:
            self._mtp_head.load_state_dict(state["mtp_head_state"])
        if self._latent_pred is not None and state.get("latent_pred_state") is not None:
            self._latent_pred.load_state_dict(state["latent_pred_state"])
        if self._aux_optimizer is not None and state.get("aux_optimizer_state") is not None:
            self._aux_optimizer.load_state_dict(state["aux_optimizer_state"])


# ---------------------------------------------------------------------------
# Mechanism Registry & Factory
# ---------------------------------------------------------------------------

MECHANISM_REGISTRY: Dict[str, Type[TrainingMechanism]] = {
    "none": NullMechanism,
    "cvr_polarmuon": GenesisTrainingMechanism,
    "salt_ed": GenesisTrainingMechanism,
    "mhp_lite": GenesisTrainingMechanism,
    "genesis_spore": GenesisTrainingMechanism,
}


def register_mechanism(name: str, cls: Type[TrainingMechanism]) -> None:
    MECHANISM_REGISTRY[name.strip().lower()] = cls


def build_mechanism(config: Optional[MechanismConfig] = None) -> TrainingMechanism:
    """Instantiate a `TrainingMechanism` from `MechanismConfig`."""
    if config is None or not config.enabled or config.name.strip().lower() == "none":
        return NullMechanism(config)
    key = config.name.strip().lower()
    if key not in MECHANISM_REGISTRY:
        raise ValueError(
            f"Unknown mechanism {config.name!r}. Available: {sorted(MECHANISM_REGISTRY)}"
        )
    return MECHANISM_REGISTRY[key](config)


__all__ = [
    "POLAR_EXPRESS_COEFFS",
    "POLAR_EXPRESS_COEFFS_3",
    "POLAR_EXPRESS_COEFFS_5",
    "polar_express_orthogonalize",
    "CVRPolarMuon",
    "ALL_ABLATION_FLAGS",
    "MECHANISM_FLAG_PRESETS",
    "StepContext",
    "TrainingMechanism",
    "NullMechanism",
    "GenesisTrainingMechanism",
    "MECHANISM_REGISTRY",
    "register_mechanism",
    "build_mechanism",
]
