"""Model factory, parameter counter, and shared interfaces for Project GENESIS."""

from __future__ import annotations

from typing import Any, Callable

import torch.nn as nn

from genesis.config import MODEL_PRESETS, ModelConfig, get_model_config
from genesis.models.baseline_transformer import (
    BaseLanguageModel,
    BaselineTransformer,
    KVCache,
    RMSNorm,
    RotaryEmbedding,
)
from genesis.models.genesis_arch import GenesisModel, GenesisStateCache

MODEL_REGISTRY: dict[str, Callable[[ModelConfig], BaseLanguageModel]] = {
    "baseline_transformer": BaselineTransformer,
    "genesis": GenesisModel,
    "genesis_b2": GenesisModel,
}


def register_model(name: str, builder: Callable[[ModelConfig], BaseLanguageModel]) -> None:
    """Register a model architecture by name."""
    MODEL_REGISTRY[name.lower()] = builder


def build_model(cfg: ModelConfig) -> BaseLanguageModel:
    """Instantiate a Project GENESIS model from a ModelConfig."""
    arch = cfg.arch.lower()
    if arch not in MODEL_REGISTRY:
        available = sorted(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model arch '{cfg.arch}'. Registered architectures: {available}")
    return MODEL_REGISTRY[arch](cfg)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count exact unique parameters, separating embeddings from non-embeddings.

    Deduplicates tied/shared weights (e.g., tied `tok_emb.weight` and `lm_head.weight`)
    using tensor storage identity so counts are never double-counted.
    """
    seen_keys: set[tuple[Any, ...]] = set()
    total = 0
    trainable = 0
    token_embedding = 0
    lm_head = 0
    non_embedding = 0

    emb_param_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                emb_param_ids.add(id(p))

    for name, param in model.named_parameters():
        ptr = 0 if param.is_meta else param.data_ptr()
        if ptr != 0:
            key: tuple[Any, ...] = ("ptr", ptr, param.storage_offset(), tuple(param.shape))
        else:
            key = ("id", id(param))
        if key in seen_keys:
            continue
        seen_keys.add(key)

        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n

        is_tok_emb = id(param) in emb_param_ids or "tok_emb" in name or "wte" in name or "embed_tokens" in name
        is_lm_head = "lm_head" in name

        if is_tok_emb:
            token_embedding += n
        elif is_lm_head:
            lm_head += n
        else:
            non_embedding += n

    embedding_total = token_embedding + lm_head
    return {
        "total": total,
        "trainable": trainable,
        "embedding": embedding_total,
        "token_embedding": token_embedding,
        "lm_head": lm_head,
        "non_embedding": non_embedding,
    }


def format_param_report(model: nn.Module) -> str:
    """Return a concise human-readable summary of model parameter counts."""
    counts = count_parameters(model)
    return (
        f"total={counts['total']:,} ({counts['total'] / 1e6:.2f}M) | "
        f"non_emb={counts['non_embedding']:,} ({counts['non_embedding'] / 1e6:.2f}M) | "
        f"emb={counts['embedding']:,} ({counts['embedding'] / 1e6:.2f}M)"
    )


__all__ = [
    "MODEL_PRESETS",
    "MODEL_REGISTRY",
    "BaseLanguageModel",
    "BaselineTransformer",
    "GenesisModel",
    "GenesisStateCache",
    "KVCache",
    "RMSNorm",
    "RotaryEmbedding",
    "build_model",
    "count_parameters",
    "format_param_report",
    "get_model_config",
    "register_model",
]
