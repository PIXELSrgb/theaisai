"""SOTA Baseline Modern Transformer for Project GENESIS.

Designed to be a genuinely strong, fair baseline (NOT a weak toy model):
- Pre-Norm RMSNorm (fp32-stable)
- Rotary Positional Embeddings (RoPE) with dynamic sequence extension
- Grouped-Query Attention (GQA / MHA) with QK-Norm
- PyTorch Flash / Memory-Efficient SDPA (or softcapped attention when configured)
- SwiGLU MLP with hardware-aligned hidden dimensions
- Optional Gemma-2 / modded-nanogpt style output logit softcapping
- Depth-scaled residual output projection initialization
- Exact KV-cache support for fast local inference (AMD RX 9070 XT / CPU / CUDA)
- Activation / gradient checkpointing toggle
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from genesis.config import ModelConfig


class KVCache:
    """Per-layer Key/Value cache supporting incremental decode and chunked prefill."""

    def __init__(self, n_layers: int) -> None:
        self.n_layers = n_layers
        self.keys: list[Optional[torch.Tensor]] = [None] * n_layers
        self.values: list[Optional[torch.Tensor]] = [None] * n_layers
        self.seen_tokens: list[int] = [0] * n_layers

    @property
    def seq_len(self) -> int:
        for k in self.keys:
            if k is not None:
                return int(k.shape[2])
        return 0

    def layer_seq_len(self, layer_idx: int) -> int:
        k = self.keys[layer_idx]
        return int(k.shape[2]) if k is not None else 0

    def layer_pos_offset(self, layer_idx: int) -> int:
        """Monotonic RoPE position offset for `layer_idx` (survives `crop()`)."""
        return self.seen_tokens[layer_idx]

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V tensors of shape (B, n_kv_heads, T_new, head_dim)."""
        self.seen_tokens[layer_idx] += int(k.shape[2])
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = k
            self.values[layer_idx] = v
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], k], dim=2)  # type: ignore[list-item]
            self.values[layer_idx] = torch.cat([self.values[layer_idx], v], dim=2)  # type: ignore[list-item]
        return self.keys[layer_idx], self.values[layer_idx]  # type: ignore[return-value]

    def crop(self, max_len: int) -> None:
        """Keep only the most recent `max_len` tokens in the cache."""
        for i in range(self.n_layers):
            if self.keys[i] is not None and self.keys[i].shape[2] > max_len:  # type: ignore[union-attr]
                self.keys[i] = self.keys[i][:, :, -max_len:, :].contiguous()  # type: ignore[index]
                self.values[i] = self.values[i][:, :, -max_len:, :].contiguous()  # type: ignore[index]

    def reset(self) -> None:
        for i in range(self.n_layers):
            self.keys[i] = None
            self.values[i] = None
            self.seen_tokens[i] = 0


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (fp32-upcast for bf16/fp16 stability)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE) with automatic sequence length extension."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (seq_len, head_dim // 2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()

    def get_cos_sin(
        self, seq_len: int, offset: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if self.cos_cached.numel() == 0 or self.cos_cached.shape[0] < needed or self.cos_cached.device != device:
            new_len = max(needed, max(1, int(self.cos_cached.shape[0])) * 2 if self.cos_cached.numel() else needed)
            self._build_cache(new_len, device=device)
        cos = self.cos_cached[offset : offset + seq_len].to(dtype=dtype)
        sin = self.sin_cached[offset : offset + seq_len].to(dtype=dtype)
        return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors of shape (B, n_heads, T, head_dim)."""
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads (B, n_kv_heads, T, head_dim) -> (B, n_heads, T, head_dim)."""
    if n_rep == 1:
        return x
    b, n_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, t, d).reshape(b, n_kv * n_rep, t, d)


def _build_causal_mask(
    q_len: int,
    kv_len: int,
    past_len: int,
    device: torch.device,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build boolean attention mask (B or 1, 1, q_len, kv_len) where True means attend."""
    q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
    causal = k_pos <= q_pos  # (q_len, kv_len)
    mask = causal.unsqueeze(0).unsqueeze(0)  # (1, 1, q_len, kv_len)
    if attention_mask is not None:
        # attention_mask: (B, kv_len) or (B, q_len) with 1=valid, 0=pad
        if attention_mask.shape[1] == kv_len:
            key_keep = attention_mask.bool().unsqueeze(1).unsqueeze(2)  # (B, 1, 1, kv_len)
            mask = mask & key_keep
            # Guard against all-False rows causing NaN in softmax
            all_masked = ~mask.any(dim=-1, keepdim=True)
            if all_masked.any():
                eye_fallback = torch.zeros_like(mask)
                eye_fallback[..., 0] = True
                mask = torch.where(all_masked, eye_fallback, mask)
    return mask


class GroupedQueryAttention(nn.Module):
    """Multi-Head / Grouped-Query Attention with QK-Norm, RoPE, SDPA, and KV cache."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim

        self.q_proj = nn.Linear(cfg.d_model, self.n_heads * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.d_model, self.n_kv_heads * self.head_dim, bias=cfg.bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.d_model, bias=cfg.bias)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps) if cfg.qk_norm else nn.Identity()
        self.attn_dropout = cfg.dropout
        self.attn_logit_softcap = cfg.attn_logit_softcap

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        past_key_values: Optional[KVCache] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        past_len = past_key_values.layer_seq_len(self.layer_idx) if past_key_values is not None else 0
        rope_offset = past_key_values.layer_pos_offset(self.layer_idx) if past_key_values is not None else 0

        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = rope.get_cos_sin(seq_len=t, offset=rope_offset, device=x.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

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
            if past_len == 0 and t > 1 or attention_mask is not None or (past_len > 0 and t > 1):
                mask = _build_causal_mask(t, kv_len, past_len, x.device, attention_mask)
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            if dropout_p > 0.0:
                probs = F.dropout(probs, p=dropout_p, training=self.training)
            out = torch.matmul(probs, v_exp)
        else:
            if past_len == 0 and attention_mask is None:
                out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, is_causal=(t > 1), dropout_p=dropout_p
                )
            elif past_len > 0 and t == 1 and attention_mask is None:
                out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, is_causal=False, dropout_p=dropout_p
                )
            else:
                mask = _build_causal_mask(t, kv_len, past_len, x.device, attention_mask)
                out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=mask, is_causal=False, dropout_p=dropout_p
                )

        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network: down_proj(SiLU(gate_proj(x)) * up_proj(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_ff is not None
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.dropout(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with GQA + SwiGLU."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx=layer_idx)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLUMLP(cfg)
        self.resid_dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        past_key_values: Optional[KVCache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        layer_scale: float = 1.0,
    ) -> torch.Tensor:
        x = x + layer_scale * self.resid_dropout(
            self.attn(self.attn_norm(x), rope=rope, past_key_values=past_key_values, attention_mask=attention_mask)
        )
        x = x + layer_scale * self.resid_dropout(self.mlp(self.mlp_norm(x)))
        return x


class BaseLanguageModel(nn.Module):
    """Common interface & autoregressive generation mixin for all GENESIS models."""

    cfg: ModelConfig

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.cfg.gradient_checkpointing = bool(enabled)

    def set_elastic_depth(
        self,
        active_layers: Optional[Iterable[int]] = None,
        layer_scales: Optional[dict[int, float]] = None,
    ) -> None:
        """Configure active layer subset and per-layer residual scales (for ED-Grow)."""
        self._active_layers: Optional[set[int]] = set(active_layers) if active_layers is not None else None
        self._layer_scales: dict[int, float] = (
            {int(k): float(v) for k, v in layer_scales.items()} if layer_scales is not None else {}
        )

    def reset_elastic_depth(self) -> None:
        self._active_layers = None
        self._layer_scales = {}

    def create_cache(self) -> Any:
        return KVCache(self.cfg.n_layers)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive text generation with KV/state caching."""
        if max_new_tokens <= 0:
            return input_ids

        was_training = self.training
        self.eval()
        try:
            generated = input_ids
            batch_size = generated.shape[0]
            finished = torch.zeros(batch_size, dtype=torch.bool, device=generated.device)
            past_key_values = self.create_cache() if use_cache else None

            for step in range(max_new_tokens):
                if use_cache and step > 0:
                    if past_key_values is not None and hasattr(past_key_values, "seq_len"):
                        if past_key_values.seq_len >= self.cfg.max_seq_len and hasattr(past_key_values, "crop"):
                            past_key_values.crop(self.cfg.max_seq_len - 1)
                    model_input = generated[:, -1:]
                else:
                    model_input = generated[:, -self.cfg.max_seq_len :]

                logits, _, aux = self(
                    model_input,
                    targets=None,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                )
                if use_cache:
                    past_key_values = aux.get("past_key_values", past_key_values)

                next_logits = logits[:, -1, :].float()

                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / float(temperature)
                    if top_k is not None and top_k > 0:
                        k_val = min(top_k, scaled.shape[-1])
                        top_vals, _ = torch.topk(scaled, k_val, dim=-1)
                        threshold = top_vals[:, -1:].expand_as(scaled)
                        scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        remove = cum_probs > top_p
                        remove[:, 1:] = remove[:, :-1].clone()
                        remove[:, 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                        scaled = torch.zeros_like(scaled).scatter(-1, sorted_idx, sorted_logits)
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                if eos_token_id is not None:
                    eos_fill = torch.full_like(next_token, eos_token_id)
                    next_token = torch.where(finished.unsqueeze(1), eos_fill, next_token)
                    finished = finished | (next_token.squeeze(1) == eos_token_id)

                generated = torch.cat([generated, next_token], dim=1)
                if eos_token_id is not None and bool(finished.all()):
                    break

            return generated
        finally:
            if was_training:
                self.train()


class BaselineTransformer(BaseLanguageModel):
    """Strong modern Decoder-Only Transformer baseline for Project GENESIS."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            theta=cfg.rope_theta,
        )
        self.layers = nn.ModuleList([TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self._active_layers: Optional[set[int]] = None
        self._layer_scales: dict[int, float] = {}

        self._init_weights()

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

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
        """Forward pass returning unified `(logits, loss, aux_metrics)` tuple."""
        if use_cache and past_key_values is None:
            past_key_values = self.create_cache()

        cache_arg = past_key_values if use_cache or past_key_values is not None else None
        active_set = set(active_layers) if active_layers is not None else self._active_layers
        scales = layer_scales if layer_scales is not None else self._layer_scales

        x = self.emb_dropout(self.tok_emb(input_ids))

        hidden_states: list[torch.Tensor] = []
        mid_hidden: Optional[torch.Tensor] = None
        mid_layer_idx = max(0, (self.cfg.n_layers // 2) - 1)
        use_ckpt = self.cfg.gradient_checkpointing and self.training and cache_arg is None

        for idx, layer in enumerate(self.layers):
            if active_set is not None and idx not in active_set:
                if idx == mid_layer_idx:
                    mid_hidden = x
                if return_hidden_states:
                    hidden_states.append(x)
                continue

            l_scale = float(scales.get(idx, 1.0))
            if use_ckpt:
                x = checkpoint(
                    lambda h, _layer=layer, _s=l_scale: _layer(
                        h, rope=self.rope, past_key_values=None, attention_mask=attention_mask, layer_scale=_s
                    ),
                    x,
                    use_reentrant=False,
                )
            else:
                x = layer(
                    x,
                    rope=self.rope,
                    past_key_values=cache_arg,
                    attention_mask=attention_mask,
                    layer_scale=l_scale,
                )
            if idx == mid_layer_idx:
                mid_hidden = x
            if return_hidden_states:
                hidden_states.append(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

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

        if use_cache:
            aux["past_key_values"] = cache_arg
        if return_hidden_states:
            aux["hidden_states"] = hidden_states
            aux["mid_hidden"] = mid_hidden if mid_hidden is not None else x
            aux["final_hidden"] = x

        return logits, loss, aux
