"""GENESIS-B2: Birkhoff-2 Dual-Stream Hybrid Transformer for Project GENESIS.

Original neural language model architecture specified in `research/hypotheses.md`:
1. ADSR (Analytic Birkhoff-2 Dual-Stream Residual Manifold):
   Closed-form K=0 exact 2x2 doubly-stochastic stream mixing guaranteeing
   ||H_res||_2 = 1 across arbitrary depth without Sinkhorn-Knopp overhead.
2. DVR-GQA (Dynamic Token-Conditioned Value-Residual GQA):
   Per-token, per-KV-head sigmoid gating mixing Layer-0 anchored values into
   deep layer values with zero extra KV-cache memory.
3. GC-Delta (Parallel Gated Causal Delta-Conv Mixer):
   Low-rank input-gated causal depthwise 1D convolution delta (SiLU(c) - u)
   running in parallel with DVR-GQA, backed by an exact (k-1)-step rolling
   conv state buffer in `GenesisStateCache` for bit-consistent cached decoding.
4. Native Elastic Depth hooks (`active_layers`, `layer_scales`) with exact
   zero-spike identity preservation at `layer_scale=0.0`, plus `mid_hidden` and
   `final_hidden` outputs for `MHP-Lite`.
5. Exact parameter parity (+/- 1.0%) against `BaselineTransformer` across all
   presets (`tiny`..`500m`) via `auto_match_params=True`.

100% pure PyTorch & ONNX-export friendly (no `einops` or custom CUDA kernels).
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genesis.config import ModelConfig
from genesis.models.baseline_transformer import (
    BaseLanguageModel,
    KVCache,
    RMSNorm,
    RotaryEmbedding,
    _build_causal_mask,
    apply_rotary_pos_emb,
    repeat_kv,
)


class GenesisStateCache(KVCache):
    """Unified KV + rolling causal conv state cache for GENESIS-B2.

    Maintains:
    - Per-layer KV tensors identical in size to `KVCache` (zero extra KV memory
      from DVR-GQA because V_0 mixing occurs prior to caching).
    - Per-layer (k-1)-step rolling conv state buffers of shape (B, d_model, k-1)
      guaranteeing exact equivalence between full prefill and incremental decode.
    """

    def __init__(self, n_layers: int) -> None:
        super().__init__(n_layers)
        self.conv_states: list[Optional[torch.Tensor]] = [None] * n_layers

    def get_conv_state(
        self,
        layer_idx: int,
        batch_size: int,
        d_model: int,
        kernel_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        pad_len = max(0, kernel_size - 1)
        state = self.conv_states[layer_idx]
        if state is None:
            return torch.zeros(batch_size, d_model, pad_len, device=device, dtype=dtype)
        return state

    def set_conv_state(self, layer_idx: int, state: torch.Tensor) -> None:
        self.conv_states[layer_idx] = state

    def reset(self) -> None:
        super().reset()
        for i in range(self.n_layers):
            self.conv_states[i] = None


class ADSRRouter(nn.Module):
    """Analytic Birkhoff-2 Doubly-Stochastic Dual-Stream Residual Router.

    Parameterized by a single fused linear projection (d -> 5) producing:
    - alpha = sigmoid(r_0) in (0, 1), defining H_res = [[1-alpha, alpha], [alpha, 1-alpha]]
    - h_pre = softmax([r_1, r_2]) in Delta^1
    - h_post = 2 * sigmoid([r_3, r_4]) in (0, 2)^2

    Initialized with W=0 and b=[-3.0, 0.0, 0.0, 0.0, 0.0] for smooth
    identity-preserving gradient flow from step 0.
    """

    def __init__(self, d_model: int, norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.route_norm = RMSNorm(d_model, eps=norm_eps)
        self.route_proj = nn.Linear(d_model, 5, bias=True)
        self.reset_router_parameters()

    def reset_router_parameters(self) -> None:
        nn.init.zeros_(self.route_proj.weight)
        with torch.no_grad():
            self.route_proj.bias.copy_(torch.tensor([-3.0, 0.0, 0.0, 0.0, 0.0]))

    def compute_routing(
        self, x0: torch.Tensor, x1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_bar = self.route_norm(0.5 * (x0 + x1))
        r = self.route_proj(x_bar)
        alpha = torch.sigmoid(r[..., 0:1])
        h_pre = F.softmax(r[..., 1:3], dim=-1)
        h_post = 2.0 * torch.sigmoid(r[..., 3:5])
        u_in = h_pre[..., 0:1] * x0 + h_pre[..., 1:2] * x1
        return u_in, alpha, h_post

    @staticmethod
    def apply_update(
        x0: torch.Tensor,
        x1: torch.Tensor,
        f_out: torch.Tensor,
        alpha: torch.Tensor,
        h_post: torch.Tensor,
        layer_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Scale alpha by layer_scale as well so layer_scale=0.0 is exact bit-for-bit
        # identity (zero loss spike on ED-Grow activation) while remaining in B_2.
        if layer_scale == 1.0:
            a = alpha
            s0 = h_post[..., 0:1]
            s1 = h_post[..., 1:2]
        else:
            a = alpha * layer_scale
            s0 = h_post[..., 0:1] * layer_scale
            s1 = h_post[..., 1:2] * layer_scale
        one_minus_a = 1.0 - a
        x0_next = one_minus_a * x0 + a * x1 + s0 * f_out
        x1_next = a * x0 + one_minus_a * x1 + s1 * f_out
        return x0_next, x1_next


class GenesisSequenceMixer(nn.Module):
    """Dual-Pathway Sequence Mixer: DVR-GQA (Path A) + GC-Delta (Path B)."""

    def __init__(
        self,
        cfg: ModelConfig,
        layer_idx: int,
        use_dvr: bool = True,
        use_gc_delta: bool = True,
        conv_kernel_size: int = 4,
        conv_gate_rank: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.attn_dropout = cfg.dropout
        self.attn_logit_softcap = cfg.attn_logit_softcap

        # Path A: GQA + QK-Norm + RoPE + Dynamic Value Residual
        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=cfg.bias)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()

        self.use_dvr = bool(use_dvr)
        if self.use_dvr and layer_idx > 0:
            self.v_res_gate: Optional[nn.Linear] = nn.Linear(cfg.d_model, self.n_kv_heads, bias=True)
        else:
            self.v_res_gate = None

        # Path B: Parallel Gated Causal Delta-Conv (GC-Delta)
        self.use_gc_delta = bool(use_gc_delta)
        self.conv_kernel_size = int(conv_kernel_size)
        if self.use_gc_delta:
            if self.conv_kernel_size < 2:
                raise ValueError(f"conv_kernel_size must be >= 2, got {self.conv_kernel_size}")
            rank = int(conv_gate_rank) if conv_gate_rank is not None else max(16, cfg.d_model // 8)
            self.conv_gate_rank = rank
            self.local_conv: Optional[nn.Conv1d] = nn.Conv1d(
                cfg.d_model,
                cfg.d_model,
                kernel_size=self.conv_kernel_size,
                groups=cfg.d_model,
                bias=False,
            )
            self.gate_down: Optional[nn.Linear] = nn.Linear(cfg.d_model, rank, bias=False)
            self.gate_up: Optional[nn.Linear] = nn.Linear(rank, cfg.d_model, bias=True)
        else:
            self.conv_gate_rank = 0
            self.local_conv = None
            self.gate_down = None
            self.gate_up = None

    def init_special_gates(self) -> None:
        """Apply spec-mandated smooth-start initializations for DVR and GC-Delta."""
        if self.v_res_gate is not None:
            nn.init.zeros_(self.v_res_gate.weight)
            nn.init.constant_(self.v_res_gate.bias, -2.2)
        if self.local_conv is not None:
            nn.init.normal_(
                self.local_conv.weight,
                mean=0.0,
                std=0.5 / math.sqrt(float(self.conv_kernel_size)),
            )
        if self.gate_up is not None:
            nn.init.zeros_(self.gate_up.weight)
            nn.init.constant_(self.gate_up.bias, -2.2)

    def _run_gc_delta(
        self,
        u: torch.Tensor,
        past_key_values: Optional[KVCache],
    ) -> torch.Tensor:
        assert self.local_conv is not None and self.gate_down is not None and self.gate_up is not None
        b, t, d = u.shape
        k = self.conv_kernel_size
        u_t = u.transpose(1, 2)  # (B, d, T)

        if past_key_values is not None and isinstance(past_key_values, GenesisStateCache):
            prev = past_key_values.get_conv_state(
                layer_idx=self.layer_idx,
                batch_size=b,
                d_model=d,
                kernel_size=k,
                device=u.device,
                dtype=u.dtype,
            )
            u_cat = torch.cat([prev, u_t], dim=-1)
            past_key_values.set_conv_state(self.layer_idx, u_cat[:, :, -(k - 1) :].contiguous())
        else:
            u_cat = F.pad(u_t, (k - 1, 0))

        c = F.conv1d(u_cat, self.local_conv.weight, bias=None, groups=d).transpose(1, 2)
        delta = F.silu(c) - u
        g = torch.sigmoid(self.gate_up(F.silu(self.gate_down(u))))
        return g * delta

    def forward(
        self,
        u: torch.Tensor,
        rope: RotaryEmbedding,
        v0: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Returns `(mixer_out, v0_for_next_layers, dvr_lambda_mean)`."""
        b, t, _ = u.shape
        past_len = past_key_values.layer_seq_len(self.layer_idx) if past_key_values is not None else 0
        rope_offset = past_key_values.layer_pos_offset(self.layer_idx) if past_key_values is not None else 0

        q = self.q_proj(u).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(u).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v_raw = self.v_proj(u).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = rope.get_cos_sin(seq_len=t, offset=rope_offset, device=u.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        dvr_lambda_mean: Optional[torch.Tensor] = None
        if self.layer_idx == 0:
            v = v_raw
            v0_out: Optional[torch.Tensor] = v_raw
        else:
            v0_out = v0
            if self.v_res_gate is not None and v0 is not None:
                lam = torch.sigmoid(self.v_res_gate(u))  # (B, T, H_kv)
                dvr_lambda_mean = lam.detach().mean()
                lam_4d = lam.transpose(1, 2).unsqueeze(-1)  # (B, H_kv, T, 1)
                v = (1.0 - lam_4d) * v_raw + lam_4d * v0
            else:
                v = v_raw

        if past_key_values is not None:
            k, v = past_key_values.update(self.layer_idx, k, v)

        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)
        kv_len = k_exp.shape[2]
        dropout_p = self.attn_dropout if self.training else 0.0

        if self.attn_logit_softcap is not None:
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale
            cap = float(self.attn_logit_softcap)
            scores = cap * torch.tanh(scores / cap)
            if (past_len == 0 and t > 1) or attention_mask is not None or (past_len > 0 and t > 1):
                mask = _build_causal_mask(t, kv_len, past_len, u.device, attention_mask)
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            if dropout_p > 0.0:
                probs = F.dropout(probs, p=dropout_p, training=self.training)
            attn_out = torch.matmul(probs, v_exp)
        else:
            if past_len == 0 and attention_mask is None:
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, is_causal=(t > 1), dropout_p=dropout_p
                )
            elif past_len > 0 and t == 1 and attention_mask is None:
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, is_causal=False, dropout_p=dropout_p
                )
            else:
                mask = _build_causal_mask(t, kv_len, past_len, u.device, attention_mask)
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=mask, is_causal=False, dropout_p=dropout_p
                )

        y_attn = self.o_proj(
            attn_out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        )

        if self.use_gc_delta:
            y_local = self._run_gc_delta(u, past_key_values=past_key_values)
            y = y_attn + y_local
        else:
            y = y_attn

        return y, v0_out, dvr_lambda_mean


class GenesisFFN(nn.Module):
    """Gated FFN supporting SwiGLU (default) or ReLU^2 (`relu_sq`) ablation."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        bias: bool = False,
        dropout: float = 0.0,
        activation: str = "swiglu",
    ) -> None:
        super().__init__()
        act = activation.lower()
        if act not in {"swiglu", "relu_sq"}:
            raise ValueError(f"Unsupported ffn_activation '{activation}'. Choose 'swiglu' or 'relu_sq'.")
        self.activation = act
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu_sq":
            gated = F.relu(self.gate_proj(x)).square() * self.up_proj(x)
        else:
            gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(self.dropout(gated))


class GenesisBlock(nn.Module):
    """Single GENESIS-B2 layer: ADSR-routed Sequence Mixer + ADSR-routed FFN."""

    def __init__(
        self,
        cfg: ModelConfig,
        layer_idx: int,
        effective_d_ff: int,
        use_adsr: bool = True,
        use_dvr: bool = True,
        use_gc_delta: bool = True,
        conv_kernel_size: int = 4,
        conv_gate_rank: Optional[int] = None,
        ffn_activation: str = "swiglu",
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.use_adsr = bool(use_adsr)

        if self.use_adsr:
            self.mix_router: Optional[ADSRRouter] = ADSRRouter(cfg.d_model, norm_eps=cfg.norm_eps)
            self.ffn_router: Optional[ADSRRouter] = ADSRRouter(cfg.d_model, norm_eps=cfg.norm_eps)
        else:
            self.mix_router = None
            self.ffn_router = None

        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mixer = GenesisSequenceMixer(
            cfg=cfg,
            layer_idx=layer_idx,
            use_dvr=use_dvr,
            use_gc_delta=use_gc_delta,
            conv_kernel_size=conv_kernel_size,
            conv_gate_rank=conv_gate_rank,
        )
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = GenesisFFN(
            d_model=cfg.d_model,
            d_ff=effective_d_ff,
            bias=cfg.bias,
            dropout=cfg.dropout,
            activation=ffn_activation,
        )
        self.resid_dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        rope: RotaryEmbedding,
        v0: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        layer_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Returns `(x0_next, x1_next, v0_next, alpha_mean, dvr_lambda_mean)`."""
        alpha_sum: Optional[torch.Tensor] = None

        # Sub-block 1: Sequence Mixing (DVR-GQA + GC-Delta)
        if self.use_adsr and self.mix_router is not None:
            u_mix_in, alpha_mix, h_post_mix = self.mix_router.compute_routing(x0, x1)
            u_mix = self.attn_norm(u_mix_in)
            f_mix, v0_next, dvr_lam = self.mixer(
                u_mix,
                rope=rope,
                v0=v0,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
            )
            f_mix = self.resid_dropout(f_mix)
            x0, x1 = ADSRRouter.apply_update(x0, x1, f_mix, alpha_mix, h_post_mix, layer_scale=layer_scale)
            alpha_sum = alpha_mix.detach().mean()
        else:
            u_mix = self.attn_norm(x0)
            f_mix, v0_next, dvr_lam = self.mixer(
                u_mix,
                rope=rope,
                v0=v0,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
            )
            x0 = x0 + layer_scale * self.resid_dropout(f_mix)
            x1 = x0

        # Sub-block 2: FFN
        if self.use_adsr and self.ffn_router is not None:
            u_ffn_in, alpha_ffn, h_post_ffn = self.ffn_router.compute_routing(x0, x1)
            u_ffn = self.mlp_norm(u_ffn_in)
            f_ffn = self.resid_dropout(self.mlp(u_ffn))
            x0, x1 = ADSRRouter.apply_update(x0, x1, f_ffn, alpha_ffn, h_post_ffn, layer_scale=layer_scale)
            alpha_mean = 0.5 * (alpha_sum + alpha_ffn.detach().mean()) if alpha_sum is not None else alpha_ffn.detach().mean()
        else:
            u_ffn = self.mlp_norm(x0)
            f_ffn = self.resid_dropout(self.mlp(u_ffn))
            x0 = x0 + layer_scale * f_ffn
            x1 = x0
            alpha_mean = None

        return x0, x1, v0_next, alpha_mean, dvr_lam


def compute_matched_d_ff(
    cfg: ModelConfig,
    use_adsr: bool,
    use_dvr: bool,
    use_gc_delta: bool,
    conv_kernel_size: int,
    conv_gate_rank: Optional[int],
) -> int:
    """Compute FFN hidden width compensating for GENESIS-B2 extra params within +/-1%."""
    assert cfg.d_ff is not None
    d = cfg.d_model
    extra_per_layer = 0.0
    if use_adsr:
        # 2 ADSR routers per layer: 2 * (route_norm d + route_proj 5*d + 5)
        extra_per_layer += 12.0 * d + 10.0 + (2.0 / max(1, cfg.n_layers))
    if use_dvr and cfg.n_layers > 1:
        # Layers 1..L-1 have v_res_gate: d * n_kv_heads + n_kv_heads
        extra_per_layer += ((cfg.n_layers - 1) / cfg.n_layers) * (d * cfg.n_kv_heads + cfg.n_kv_heads)
    if use_gc_delta:
        r = int(conv_gate_rank) if conv_gate_rank is not None else max(16, d // 8)
        # depthwise conv (k*d) + gate_down (d*r) + gate_up (r*d + d)
        extra_per_layer += conv_kernel_size * d + 2.0 * d * r + d

    params_per_ff_unit = 3.0 * d + (2.0 if cfg.bias else 0.0)
    reduction = int(round((extra_per_layer / params_per_ff_unit) / 16.0)) * 16
    return max(64, int(cfg.d_ff) - reduction)


class GenesisModel(BaseLanguageModel):
    """GENESIS-B2 original neural language model architecture."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        ak = cfg.arch_kwargs or {}
        self.use_adsr: bool = bool(ak.get("use_adsr", True))
        self.use_dvr: bool = bool(ak.get("use_dvr", True))
        self.use_gc_delta: bool = bool(ak.get("use_gc_delta", True))
        self.conv_kernel_size: int = int(ak.get("conv_kernel_size", 4))
        self.conv_gate_rank: Optional[int] = ak.get("conv_gate_rank", None)
        self.ffn_activation: str = str(ak.get("ffn_activation", "swiglu")).lower()
        self.auto_match_params: bool = bool(ak.get("auto_match_params", True))

        if self.auto_match_params:
            self.effective_d_ff = compute_matched_d_ff(
                cfg=cfg,
                use_adsr=self.use_adsr,
                use_dvr=self.use_dvr,
                use_gc_delta=self.use_gc_delta,
                conv_kernel_size=self.conv_kernel_size,
                conv_gate_rank=self.conv_gate_rank,
            )
        else:
            assert cfg.d_ff is not None
            self.effective_d_ff = int(cfg.d_ff)

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.layers = nn.ModuleList(
            [
                GenesisBlock(
                    cfg=cfg,
                    layer_idx=i,
                    effective_d_ff=self.effective_d_ff,
                    use_adsr=self.use_adsr,
                    use_dvr=self.use_dvr,
                    use_gc_delta=self.use_gc_delta,
                    conv_kernel_size=self.conv_kernel_size,
                    conv_gate_rank=self.conv_gate_rank,
                    ffn_activation=self.ffn_activation,
                )
                for i in range(cfg.n_layers)
            ]
        )

        if self.use_adsr:
            self.final_stream_logits: Optional[nn.Parameter] = nn.Parameter(torch.zeros(2))
        else:
            self.final_stream_logits = None

        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._active_layers: Optional[set[int]] = None
        self._layer_scales: dict[int, float] = {}

        self._init_weights()

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

    def create_cache(self) -> GenesisStateCache:
        return GenesisStateCache(self.cfg.n_layers)

    def _init_weights(self) -> None:
        std = self.cfg.init_std
        resid_std = std / math.sqrt(2.0 * self.cfg.n_layers)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                is_resid_out = name.endswith("o_proj") or name.endswith("down_proj")
                nn.init.normal_(module.weight, mean=0.0, std=resid_std if is_resid_out else std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        # Re-apply specialized router & gate initializations after generic pass
        for module in self.modules():
            if isinstance(module, ADSRRouter):
                module.reset_router_parameters()
            elif isinstance(module, GenesisSequenceMixer):
                module.init_special_gates()

        if self.final_stream_logits is not None:
            nn.init.zeros_(self.final_stream_logits)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_key_values: Optional[KVCache] = None,
        use_cache: bool = False,
        return_aux: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        return_per_token_loss: bool = False,
        return_hidden_states: bool = False,
        active_layers: Optional[Iterable[int]] = None,
        layer_scales: Optional[dict[int, float]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], dict[str, Any]]:
        """Forward pass matching unified `(logits, loss, aux_metrics)` contract."""
        if use_cache and past_key_values is None:
            past_key_values = self.create_cache()

        cache_arg = past_key_values if use_cache or past_key_values is not None else None
        active_set = set(active_layers) if active_layers is not None else self._active_layers
        scales = layer_scales if layer_scales is not None else self._layer_scales

        e = self.emb_dropout(self.tok_emb(input_ids))
        x0 = e
        x1 = e
        v0: Optional[torch.Tensor] = None

        hidden_states: list[torch.Tensor] = []
        mid_hidden: Optional[torch.Tensor] = None
        mid_layer_idx = max(0, (self.cfg.n_layers // 2) - 1)

        adsr_alphas: list[torch.Tensor] = []
        dvr_lambdas: list[torch.Tensor] = []

        use_ckpt = self.cfg.gradient_checkpointing and self.training and cache_arg is None

        for idx, layer in enumerate(self.layers):
            if active_set is not None and idx not in active_set:
                if idx == mid_layer_idx:
                    mid_hidden = 0.5 * (x0 + x1) if self.use_adsr else x0
                if return_hidden_states:
                    hidden_states.append(0.5 * (x0 + x1) if self.use_adsr else x0)
                continue

            l_scale = float(scales.get(idx, 1.0))

            if use_ckpt:
                # Checkpoint wrapper (v0 is passed when available; aux diagnostics computed outside grad)
                def _ckpt_fn(
                    h0: torch.Tensor,
                    h1: torch.Tensor,
                    v0_in: Optional[torch.Tensor],
                    _layer: GenesisBlock = layer,
                    _scale: float = l_scale,
                ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
                    o0, o1, v_out, _, _ = _layer(
                        h0,
                        h1,
                        rope=self.rope,
                        v0=v0_in,
                        past_key_values=None,
                        attention_mask=attention_mask,
                        layer_scale=_scale,
                    )
                    return o0, o1, v_out

                x0, x1, v0 = checkpoint(_ckpt_fn, x0, x1, v0, use_reentrant=False)
                alpha_m, dvr_m = None, None
            else:
                x0, x1, v0, alpha_m, dvr_m = layer(
                    x0,
                    x1,
                    rope=self.rope,
                    v0=v0,
                    past_key_values=cache_arg,
                    attention_mask=attention_mask,
                    layer_scale=l_scale,
                )

            if alpha_m is not None:
                adsr_alphas.append(alpha_m)
            if dvr_m is not None:
                dvr_lambdas.append(dvr_m)

            if idx == mid_layer_idx:
                mid_hidden = 0.5 * (x0 + x1) if self.use_adsr else x0
            if return_hidden_states:
                hidden_states.append(0.5 * (x0 + x1) if self.use_adsr else x0)

        if self.use_adsr and self.final_stream_logits is not None:
            w_out = F.softmax(self.final_stream_logits, dim=0)
            merged = w_out[0] * x0 + w_out[1] * x1
        else:
            merged = x0

        final_hidden = self.final_norm(merged)
        logits = self.lm_head(final_hidden)

        if self.cfg.logit_softcap is not None:
            cap = float(self.cfg.logit_softcap)
            logits = cap * torch.tanh(logits / cap)

        loss: Optional[torch.Tensor] = None
        aux: dict[str, Any] = {}

        if targets is not None:
            if return_per_token_loss:
                per_tok = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view_as(targets)
                valid_mask = targets != -100
                denom = valid_mask.sum().clamp(min=1)
                loss = (per_tok * valid_mask).sum() / denom
                aux["per_token_loss"] = per_tok
            else:
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
            if return_aux:
                aux["ce_loss"] = loss.detach()
                aux["aux_loss"] = torch.tensor(0.0, device=logits.device)

        if return_aux:
            if adsr_alphas:
                aux["adsr_alpha_mean"] = torch.stack(adsr_alphas).mean()
            if dvr_lambdas:
                aux["dvr_lambda_mean"] = torch.stack(dvr_lambdas).mean()

        if use_cache:
            aux["past_key_values"] = cache_arg
        if return_hidden_states:
            aux["hidden_states"] = hidden_states
            aux["mid_hidden"] = mid_hidden if mid_hidden is not None else final_hidden
            aux["final_hidden"] = final_hidden

        return logits, loss, aux
