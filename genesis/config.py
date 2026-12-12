"""Shared serializable configuration system for Project GENESIS.

Provides strongly-typed dataclasses for model, tokenizer, training, novel
mechanism, evaluation, budget, and full experiment specifications with JSON/YAML
serialization and deterministic SHA-256 hashing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional, Type, TypeVar

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    yaml = None

T = TypeVar("T", bound="SerializableConfig")

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|thought|>",
)


def _normalize_for_json(obj: Any) -> Any:
    """Recursively convert Python objects into canonical JSON-compatible types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, tuple):
        return [_normalize_for_json(x) for x in obj]
    if isinstance(obj, list):
        return [_normalize_for_json(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _normalize_for_json(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    return obj


class SerializableConfig:
    """Mixin providing deterministic JSON/YAML serialization and SHA-256 hashing."""

    def to_dict(self) -> dict[str, Any]:
        return _normalize_for_json(asdict(self))  # type: ignore[arg-type]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def config_hash(self) -> str:
        """Return full deterministic SHA-256 hex digest of this config."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def short_hash(self, length: int = 12) -> str:
        return self.config_hash()[:length]

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            if yaml is None:
                raise ImportError(
                    "PyYAML is required to save YAML configs. Install pyyaml or use a .json path."
                )
            text = yaml.safe_dump(self.to_dict(), sort_keys=True, default_flow_style=False)
        else:
            text = self.to_json(indent=2) + "\n"
        out_path.write_text(text, encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls: Type[T], data: dict[str, Any]) -> T:
        valid_fields = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        unknown = set(data.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown config fields for {cls.__name__}: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def from_json(cls: Type[T], text: str) -> T:
        return cls.from_dict(json.loads(text))

    @classmethod
    def load(cls: Type[T], path: str | Path) -> T:
        in_path = Path(path)
        raw = in_path.read_text(encoding="utf-8")
        suffix = in_path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            if yaml is None:
                raise ImportError(
                    "PyYAML is required to load YAML configs. Install pyyaml or use a .json file."
                )
            data = yaml.safe_load(raw)
        else:
            data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in config file {in_path}, got {type(data).__name__}")
        return cls.from_dict(data)


@dataclass
class TokenizerConfig(SerializableConfig):
    """Configuration for the Project GENESIS byte-level BPE tokenizer."""

    vocab_size: int = 8192
    min_frequency: int = 2
    special_tokens: list[str] = field(default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS))
    backend: str = "auto"  # "auto" | "hf_tokenizers" | "pure_python"
    tokenizer_path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.vocab_size < 256 + len(self.special_tokens):
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be >= 256 + len(special_tokens) ({256 + len(self.special_tokens)})"
            )
        if self.backend not in {"auto", "hf_tokenizers", "pure_python"}:
            raise ValueError(f"Unsupported tokenizer backend: {self.backend}")


@dataclass
class ModelConfig(SerializableConfig):
    """Configuration for BaselineTransformer and GENESIS neural architectures."""

    arch: str = "baseline_transformer"  # "baseline_transformer" | "genesis"
    preset: Optional[str] = None  # "tiny" | "10m" | "30m" | "50m" | "100m" | "300m" | "500m"
    vocab_size: int = 8192
    max_seq_len: int = 1024
    d_model: int = 256
    n_layers: int = 10
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: Optional[int] = None
    norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    qk_norm: bool = True
    logit_softcap: Optional[float] = 30.0
    attn_logit_softcap: Optional[float] = None
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    bias: bool = False
    init_std: float = 0.02
    gradient_checkpointing: bool = False
    pad_token_id: int = 0
    arch_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.d_ff is None:
            # Standard SwiGLU 8/3 * d_model rounded up to nearest multiple of 64
            raw = int(round((8.0 / 3.0) * self.d_model))
            self.d_ff = ((raw + 63) // 64) * 64
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.n_layers <= 0:
            raise ValueError(f"n_layers must be positive, got {self.n_layers}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class MechanismConfig(SerializableConfig):
    """Configuration for novel training mechanisms with explicit ablation toggles."""

    name: str = "none"  # "none" for pure baseline, or mechanism identifier
    enabled: bool = False
    ablation_flags: dict[str, bool] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    track_overhead: bool = True


@dataclass
class TrainConfig(SerializableConfig):
    """Configuration for controlled training runs on Colab GPUs or local CPU/GPU."""

    optimizer: str = "adamw"  # "adamw" | "muon"
    lr: float = 6e-4
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    grad_clip: float = 1.0
    schedule: str = "wsd"  # "wsd" | "cosine" | "constant"
    warmup_steps: int = 200
    decay_ratio: float = 0.2
    min_lr_ratio: float = 0.1
    max_steps: int = 2000
    max_tokens: Optional[int] = None
    batch_size: int = 16
    grad_accum_steps: int = 4
    seq_len: int = 512
    precision: str = "auto"  # "auto" | "bf16" | "fp16" | "fp32"
    compile_model: bool = False
    seed: int = 42
    dataset: str = "synthetic"
    data_dir: str = "data"
    output_dir: str = "runs"
    eval_interval: int = 100
    eval_steps: int = 20
    log_interval: int = 10
    checkpoint_interval: int = 250
    target_val_loss: Optional[float] = None
    resume_from: Optional[str] = None
    stop_file: str = "STOP_TRAINING"
    num_workers: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.betas, list):
            self.betas = (float(self.betas[0]), float(self.betas[1]))
        if len(self.betas) != 2:
            raise ValueError(f"betas must have length 2, got {self.betas}")
        if self.batch_size <= 0 or self.grad_accum_steps <= 0 or self.seq_len <= 0:
            raise ValueError("batch_size, grad_accum_steps, and seq_len must be positive")
        if self.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError(f"Unsupported precision: {self.precision}")
        if self.schedule not in {"wsd", "cosine", "constant"}:
            raise ValueError(f"Unsupported LR schedule: {self.schedule}")

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.grad_accum_steps * self.seq_len


@dataclass
class EvalConfig(SerializableConfig):
    """Configuration for independent benchmark and reasoning evaluation."""

    split: str = "dev_val"  # "dev_val" | "locked_eval"
    max_batches: int = 50
    batch_size: int = 16
    seq_len: int = 512
    procedural_tasks: list[str] = field(
        default_factory=lambda: [
            "arithmetic",
            "symbolic_logic",
            "algorithmic",
            "code_execution",
            "pattern_induction",
            "memory_recall",
        ]
    )
    tasks_per_category: int = 20
    generation_max_new_tokens: int = 128
    generation_temperature: float = 0.0
    allow_locked_eval: bool = False
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.split not in {"dev_val", "locked_eval"}:
            raise ValueError(f"Eval split must be 'dev_val' or 'locked_eval', got {self.split}")
        if self.split == "locked_eval" and not self.allow_locked_eval:
            raise ValueError(
                "Accessing 'locked_eval' requires explicit allow_locked_eval=True "
                "and is prohibited inside autonomous search loops."
            )


@dataclass
class BudgetConfig(SerializableConfig):
    """Hard safety and compute budget boundaries."""

    max_gpu_hours: float = 2.0
    max_run_minutes: float = 30.0
    max_experiments: int = 10
    max_vram_gb: float = 14.0
    max_total_tokens: Optional[int] = None
    emergency_stop_file: str = "STOP_TRAINING"

    def __post_init__(self) -> None:
        if self.max_gpu_hours <= 0 or self.max_run_minutes <= 0 or self.max_experiments <= 0:
            raise ValueError("Budget limits (max_gpu_hours, max_run_minutes, max_experiments) must be positive")


@dataclass
class ExperimentSpec(SerializableConfig):
    """Complete, hashable specification for a single Project GENESIS experiment."""

    name: str = "genesis_experiment"
    description: str = ""
    hypothesis_id: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    mechanism: MechanismConfig = field(default_factory=MechanismConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)

    def __post_init__(self) -> None:
        # Keep tokenizer and model vocab sizes synchronized if not explicitly diverged
        if self.model.vocab_size != self.tokenizer.vocab_size:
            raise ValueError(
                f"Model vocab_size ({self.model.vocab_size}) does not match "
                f"tokenizer vocab_size ({self.tokenizer.vocab_size})"
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentSpec":
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(data.keys()) - valid_fields
        if unknown:
            raise ValueError(f"Unknown config fields for {cls.__name__}: {sorted(unknown)}")
        kwargs: dict[str, Any] = dict(data)
        nested_types: dict[str, Type[SerializableConfig]] = {
            "model": ModelConfig,
            "tokenizer": TokenizerConfig,
            "train": TrainConfig,
            "mechanism": MechanismConfig,
            "eval": EvalConfig,
            "budget": BudgetConfig,
        }
        for key, sub_cls in nested_types.items():
            if key in kwargs and isinstance(kwargs[key], dict):
                kwargs[key] = sub_cls.from_dict(kwargs[key])
        return cls(**kwargs)


# Exact parameter-matched model presets (calibrated for vocab_size=8192, tied embeddings, head_dim=64 for >=10m)
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "tiny": {
        "d_model": 128,
        "n_layers": 4,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 320,
        "max_seq_len": 256,
    },
    "10m": {
        "d_model": 256,
        "n_layers": 10,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_ff": 768,
        "max_seq_len": 1024,
    },
    "30m": {
        "d_model": 512,
        "n_layers": 9,
        "n_heads": 8,
        "n_kv_heads": 4,
        "d_ff": 1408,
        "max_seq_len": 1024,
    },
    "50m": {
        "d_model": 640,
        "n_layers": 10,
        "n_heads": 10,
        "n_kv_heads": 5,
        "d_ff": 1728,
        "max_seq_len": 1024,
    },
    "100m": {
        "d_model": 768,
        "n_layers": 15,
        "n_heads": 12,
        "n_kv_heads": 4,
        "d_ff": 2048,
        "max_seq_len": 2048,
    },
    "300m": {
        "d_model": 1024,
        "n_layers": 26,
        "n_heads": 16,
        "n_kv_heads": 4,
        "d_ff": 2816,
        "max_seq_len": 2048,
    },
    "500m": {
        "d_model": 1280,
        "n_layers": 29,
        "n_heads": 20,
        "n_kv_heads": 4,
        "d_ff": 3392,
        "max_seq_len": 2048,
    },
}


def get_model_config(
    preset: str = "10m",
    arch: str = "baseline_transformer",
    vocab_size: int = 8192,
    **overrides: Any,
) -> ModelConfig:
    """Build a ModelConfig from a named parameter preset."""
    key = preset.lower()
    if key not in MODEL_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {sorted(MODEL_PRESETS.keys())}")
    params = dict(MODEL_PRESETS[key])
    params.update(overrides)
    return ModelConfig(arch=arch, preset=key, vocab_size=vocab_size, **params)


def make_experiment_spec(
    name: str = "genesis_experiment",
    preset: str = "10m",
    arch: str = "baseline_transformer",
    vocab_size: int = 8192,
    optimizer: str = "adamw",
    mechanism_name: str = "none",
    **kwargs: Any,
) -> ExperimentSpec:
    """Convenience constructor for a synchronized ExperimentSpec."""
    model_overrides = kwargs.pop("model_overrides", {})
    train_overrides = kwargs.pop("train_overrides", {})
    mechanism_overrides = kwargs.pop("mechanism_overrides", {})
    eval_overrides = kwargs.pop("eval_overrides", {})
    budget_overrides = kwargs.pop("budget_overrides", {})
    tokenizer_overrides = kwargs.pop("tokenizer_overrides", {})

    model_cfg = get_model_config(preset=preset, arch=arch, vocab_size=vocab_size, **model_overrides)
    tok_cfg = TokenizerConfig(vocab_size=vocab_size, **tokenizer_overrides)
    default_seq = min(model_cfg.max_seq_len, 512 if preset != "tiny" else 128)
    train_params = {"optimizer": optimizer, "seq_len": default_seq}
    train_params.update(train_overrides)
    train_cfg = TrainConfig(**train_params)
    mech_cfg = MechanismConfig(
        name=mechanism_name,
        enabled=(mechanism_name != "none"),
        **mechanism_overrides,
    )
    eval_params = {"seq_len": train_cfg.seq_len}
    eval_params.update(eval_overrides)
    eval_cfg = EvalConfig(**eval_params)
    budget_cfg = BudgetConfig(**budget_overrides)

    return ExperimentSpec(
        name=name,
        model=model_cfg,
        tokenizer=tok_cfg,
        train=train_cfg,
        mechanism=mech_cfg,
        eval=eval_cfg,
        budget=budget_cfg,
        **kwargs,
    )
