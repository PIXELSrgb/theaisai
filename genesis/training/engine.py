"""Colab-ready, checkpoint-resumable training engine for Project GENESIS.

Key capabilities:
1. Automatic GPU/precision detection: CUDA (A100/H100/L4 bf16, T4/V100 fp16+GradScaler),
   ROCm/DirectML detection if present, clean CPU fp32 fallback for local smoke tests.
2. Fair mixed-precision training, gradient accumulation, gradient clipping,
   optional `torch.compile`, and optional activation checkpointing.
3. Exact atomic persistent checkpointing (model, optimizer, LR scheduler, GradScaler,
   novel mechanism state, RNG states, data loader cursor, step/tokens/wall-clock)
   supporting seamless resume after Colab disconnect.
4. Emergency stop & budget enforcement (sentinel file, `GENESIS_EMERGENCY_STOP` env,
   run wall-clock/GPU-hour/token caps, or external callback) with emergency checkpointing.
5. Honest, exact JSONL telemetry: total training wall-clock time INCLUDING ALL OVERHEAD
   (data loading, mechanism hooks, auxiliary steps), explicit `mechanism_overhead_ms`,
   validation time tracked separately, tokens/sec, peak VRAM MB, train/dev_val loss,
   perplexity, and time-to-target-val-loss milestones.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from genesis.config import BudgetConfig, ExperimentSpec, MechanismConfig, ModelConfig, TrainConfig
from genesis.training.data import DeterministicTokenLoader, TokenBatch
from genesis.training.novel_mechanism import StepContext, TrainingMechanism, build_mechanism
from genesis.training.optimizers import GenesisLRScheduler, build_optimizer


# ---------------------------------------------------------------------------
# Hardware & Precision Detection
# ---------------------------------------------------------------------------

@dataclass
class HardwareInfo:
    """Detected compute backend and resolved mixed-precision configuration."""

    device_type: str  # "cuda" | "directml" | "cpu"
    device_str: str
    device_name: str
    total_vram_gb: float
    bf16_supported: bool
    resolved_precision: str  # "bf16" | "fp16" | "fp32"
    use_grad_scaler: bool
    is_rocm: bool = False
    torch_version: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def detect_hardware(
    precision: str = "auto",
    prefer_directml: bool = False,
) -> Tuple[torch.device, HardwareInfo]:
    """Detect best available compute device and resolve safe mixed-precision settings."""
    req = precision.strip().lower()
    if req not in ("auto", "bf16", "fp16", "fp32"):
        raise ValueError(f"Unsupported precision={precision!r}")

    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        name = str(props.name)
        vram_gb = float(props.total_memory) / (1024.0 ** 3)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        is_rocm = bool(getattr(torch.version, "hip", None))

        if req == "auto":
            resolved = "bf16" if bf16_ok else "fp16"
        elif req == "bf16" and not bf16_ok:
            warnings.warn(
                f"bf16 requested on {name} which lacks native bf16 support; falling back to fp16."
            )
            resolved = "fp16"
        else:
            resolved = req

        use_scaler = resolved == "fp16"
        info = HardwareInfo(
            device_type="cuda",
            device_str=f"cuda:{idx}",
            device_name=name,
            total_vram_gb=round(vram_gb, 3),
            bf16_supported=bf16_ok,
            resolved_precision=resolved,
            use_grad_scaler=use_scaler,
            is_rocm=is_rocm,
            torch_version=torch.__version__,
        )
        return torch.device(info.device_str), info

    if prefer_directml:
        try:
            import torch_directml  # type: ignore

            dml_dev = torch_directml.device()
            info = HardwareInfo(
                device_type="directml",
                device_str=str(dml_dev),
                device_name="DirectML GPU",
                total_vram_gb=0.0,
                bf16_supported=False,
                resolved_precision="fp32",
                use_grad_scaler=False,
                is_rocm=False,
                torch_version=torch.__version__,
            )
            return dml_dev, info
        except ImportError:
            pass

    # CPU fallback (e.g. local smoke tests)
    resolved = "fp32" if req in ("auto", "fp16", "fp32") else "bf16"
    if req == "fp16":
        warnings.warn("fp16 autocast is not ideal on CPU; using fp32.")
        resolved = "fp32"
    info = HardwareInfo(
        device_type="cpu",
        device_str="cpu",
        device_name="CPU",
        total_vram_gb=0.0,
        bf16_supported=False,
        resolved_precision=resolved,
        use_grad_scaler=False,
        is_rocm=False,
        torch_version=torch.__version__,
    )
    return torch.device("cpu"), info


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_states() -> Dict[str, Any]:
    """Capture all RNG states for exact checkpoint resumption."""
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch RNG states from a checkpoint."""
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.to(dtype=torch.uint8, device="cpu"))
    if "torch_cuda" in states and torch.cuda.is_available():
        cuda_states = states["torch_cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(
                [s.to(dtype=torch.uint8, device="cpu") for s in cuda_states]
            )


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap `torch.compile` OptimizedModule if present."""
    return getattr(model, "_orig_mod", model)


def _model_forward_with_loss(
    model: nn.Module,
    input_ids: Tensor,
    targets: Tensor,
    return_per_token_loss: bool = False,
    return_hidden_states: bool = False,
) -> Tuple[Tensor, Tensor, Dict[str, Any]]:
    """Call model forward and normalize return format to `(logits, loss, aux_metrics)`.

    Supports:
    - Project GENESIS contract: `model(input_ids, targets=targets, return_per_token_loss=..., return_hidden_states=...) -> (logits, loss, aux_dict)`
    - 2-tuple `(logits, loss)`
    - Raw `logits` tensor (computes standard cross-entropy loss automatically)
    """
    try:
        if return_per_token_loss or return_hidden_states:
            out = model(
                input_ids,
                targets=targets,
                return_per_token_loss=return_per_token_loss,
                return_hidden_states=return_hidden_states,
            )
        else:
            out = model(input_ids, targets=targets)
    except TypeError:
        try:
            out = model(input_ids, targets=targets)
        except TypeError:
            out = model(input_ids)

    aux: Dict[str, Any] = {}
    loss: Optional[Tensor] = None
    if isinstance(out, tuple):
        logits = out[0]
        if len(out) >= 2:
            loss = out[1]
        if len(out) >= 3 and isinstance(out[2], dict):
            aux = out[2]
    elif isinstance(out, dict):
        logits = out["logits"]
        loss = out.get("loss")
        aux = {k: v for k, v in out.items() if k not in ("logits", "loss")}
    else:
        logits = out

    if loss is None:
        if return_per_token_loss:
            ptl = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            ).view_as(targets)
            aux.setdefault("per_token_loss", ptl)
            loss = ptl.mean()
        else:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )
    elif return_per_token_loss and "per_token_loss" not in aux:
        aux["per_token_loss"] = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction="none",
        ).view_as(targets)
    return logits, loss, aux


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    """Write checkpoint atomically so disconnects mid-write cannot corrupt checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)
    return 0.0


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# Run Summary Dataclass
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    """Structured summary returned at the end of `TrainingEngine.train()`."""

    run_dir: str
    hardware: Dict[str, Any]
    final_step: int
    tokens_seen: int
    elapsed_train_wall_sec: float
    elapsed_eval_wall_sec: float
    elapsed_total_wall_sec: float
    total_mechanism_overhead_sec: float
    final_train_loss: Optional[float]
    final_dev_val_loss: Optional[float]
    final_dev_val_ppl: Optional[float]
    best_dev_val_loss: Optional[float]
    best_dev_val_ppl: Optional[float]
    target_val_loss: Optional[float]
    target_val_loss_reached: bool
    time_to_target_loss_sec: Optional[float]
    tokens_to_target_loss: Optional[int]
    step_to_target_loss: Optional[int]
    avg_tokens_per_sec: float
    peak_vram_mb: float
    stopped_early: bool
    stop_reason: Optional[str]
    latest_checkpoint_path: Optional[str]
    best_checkpoint_path: Optional[str]
    metrics_jsonl_path: str
    optimizer_name: str
    mechanism_name: str
    elapsed_ckpt_wall_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Main Training Engine
# ---------------------------------------------------------------------------

class TrainingEngine:
    """Colab-ready, checkpoint-resumable training engine for Project GENESIS."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DeterministicTokenLoader,
        dev_val_loader: Optional[DeterministicTokenLoader] = None,
        train_cfg: Optional[TrainConfig] = None,
        mechanism_cfg: Optional[MechanismConfig] = None,
        budget_cfg: Optional[BudgetConfig] = None,
        model_cfg: Optional[ModelConfig] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[GenesisLRScheduler] = None,
        mechanism: Optional[TrainingMechanism] = None,
        device: Optional[Union[str, torch.device]] = None,
        on_log: Optional[Callable[[Dict[str, Any]], None]] = None,
        stop_callback: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        if train_loader.split == "locked_eval":
            raise PermissionError("TrainingEngine refuses to train on `locked_eval` split.")
        if dev_val_loader is not None and dev_val_loader.split == "locked_eval":
            raise PermissionError(
                "TrainingEngine refuses to evaluate on `locked_eval` during training; use `dev_val`."
            )

        self.train_cfg = train_cfg or TrainConfig()
        self.mechanism_cfg = mechanism_cfg or MechanismConfig()
        self.budget_cfg = budget_cfg or BudgetConfig()
        self.model_cfg = model_cfg
        self.on_log = on_log
        self.stop_callback = stop_callback

        # Resolve hardware & precision
        detected_device, self.hw = detect_hardware(self.train_cfg.precision)
        if device is not None:
            self.device = torch.device(device)
            if self.device.type == "cpu":
                self.hw.device_type = "cpu"
                self.hw.device_str = "cpu"
                self.hw.resolved_precision = "fp32"
                self.hw.use_grad_scaler = False
        else:
            self.device = detected_device

        self.output_dir = Path(self.train_cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"

        # Seed before moving/compiling if starting fresh (resume overrides RNG state later)
        seed_everything(self.train_cfg.seed)

        # Configure optional activation checkpointing
        if self.model_cfg is not None and self.model_cfg.gradient_checkpointing:
            if hasattr(model, "set_gradient_checkpointing"):
                model.set_gradient_checkpointing(True)
            elif hasattr(model, "gradient_checkpointing"):
                setattr(model, "gradient_checkpointing", True)

        self.raw_model = model.to(self.device)
        self.model: nn.Module = self.raw_model
        if self.train_cfg.compile_model:
            try:
                self.model = torch.compile(self.raw_model)  # type: ignore[assignment]
            except Exception as exc:  # pragma: no cover - platform dependent
                warnings.warn(f"torch.compile failed ({exc}); continuing in eager mode.")
                self.model = self.raw_model

        self.train_loader = train_loader
        self.dev_val_loader = dev_val_loader

        # Build novel training mechanism first so it may supply a custom optimizer (e.g. CVRPolarMuon)
        self.mechanism = mechanism if mechanism is not None else build_mechanism(self.mechanism_cfg)

        # Build optimizer (mechanism-supplied or fairly tuned AdamW / Muon)
        if optimizer is not None:
            self.optimizer = optimizer
        else:
            mech_opt = self.mechanism.build_optimizer(self.raw_model, self.train_cfg)
            if mech_opt is not None:
                self.optimizer = mech_opt
            else:
                self.optimizer = build_optimizer(
                    self.raw_model,
                    optimizer_name=self.train_cfg.optimizer,
                    lr=self.train_cfg.lr,
                    weight_decay=self.train_cfg.weight_decay,
                    betas=self.train_cfg.betas,
                    eps=self.train_cfg.eps,
                    muon_lr=self.train_cfg.muon_lr,
                    muon_momentum=self.train_cfg.muon_momentum,
                    muon_ns_steps=self.train_cfg.muon_ns_steps,
                )

        # Build LR scheduler
        if scheduler is not None:
            self.scheduler = scheduler
        else:
            self.scheduler = GenesisLRScheduler(
                self.optimizer,
                schedule=self.train_cfg.schedule,  # type: ignore[arg-type]
                total_steps=self.train_cfg.max_steps,
                warmup_steps=self.train_cfg.warmup_steps,
                min_lr_ratio=self.train_cfg.min_lr_ratio,
                wsd_decay_fraction=self.train_cfg.decay_ratio,
            )

        # Build GradScaler if fp16 on CUDA
        self.scaler: Optional[torch.amp.GradScaler] = None
        if self.hw.use_grad_scaler and self.device.type == "cuda":
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)

        # Attach novel training mechanism
        self.mechanism.attach(self.raw_model, self.optimizer, self.train_cfg)

        # Training state (persisted across checkpoints)
        self.step: int = 0
        self.tokens_seen: int = 0
        self.elapsed_train_wall_sec: float = 0.0
        self.elapsed_eval_wall_sec: float = 0.0
        self.elapsed_ckpt_wall_sec: float = 0.0
        self.total_mechanism_overhead_sec: float = 0.0
        self.train_loss_ema: Optional[float] = None
        self.last_train_loss: Optional[float] = None
        self.last_dev_val_loss: Optional[float] = None
        self.prev_eval_wall_sec: Optional[float] = None
        self.prev_eval_tokens: Optional[int] = None
        self.prev_eval_val_loss: Optional[float] = None
        self.best_dev_val_loss: Optional[float] = None
        self.time_to_target_loss_sec: Optional[float] = None
        self.tokens_to_target_loss: Optional[int] = None
        self.step_to_target_loss: Optional[int] = None
        self.latest_checkpoint_path: Optional[Path] = None
        self.best_checkpoint_path: Optional[Path] = None

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        if self.train_cfg.resume_from:
            self.load_checkpoint(self.train_cfg.resume_from)

    def close(self) -> None:
        """Close underlying dataset memory maps (releases file locks on Windows)."""
        self.train_loader.close()
        if self.dev_val_loader is not None:
            self.dev_val_loader.close()

    @classmethod
    def from_experiment_spec(
        cls,
        spec: ExperimentSpec,
        model: nn.Module,
        train_loader: DeterministicTokenLoader,
        dev_val_loader: Optional[DeterministicTokenLoader] = None,
        **kwargs: Any,
    ) -> "TrainingEngine":
        """Convenience constructor directly from an `ExperimentSpec`."""
        return cls(
            model=model,
            train_loader=train_loader,
            dev_val_loader=dev_val_loader,
            train_cfg=spec.train,
            mechanism_cfg=spec.mechanism,
            budget_cfg=spec.budget,
            model_cfg=spec.model,
            **kwargs,
        )

    def _autocast_context(self) -> Any:
        if self.hw.resolved_precision == "bf16":
            return torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        if self.hw.resolved_precision == "fp16" and self.device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _log_event(self, record: Dict[str, Any]) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
        if self.on_log is not None:
            self.on_log(record)

    def _check_stop_conditions(self, session_wall_sec: float) -> Optional[str]:
        """Return a non-empty stop reason if emergency stop or budget cap is triggered."""
        # 1. Environment variable emergency stop
        env_flag = os.environ.get("GENESIS_EMERGENCY_STOP", "").strip().lower()
        if env_flag in ("1", "true", "yes", "stop"):
            return "emergency_stop_env"

        # 2. Sentinel file check (CWD, output_dir, or explicit path)
        candidates = {self.train_cfg.stop_file, self.budget_cfg.emergency_stop_file}
        for name in candidates:
            if not name:
                continue
            p = Path(name)
            if p.exists():
                return f"emergency_stop_file:{p}"
            p_out = self.output_dir / p.name
            if p_out.exists():
                return f"emergency_stop_file:{p_out}"

        # 3. Wall-clock & GPU-hour budget caps
        total_wall = self.elapsed_train_wall_sec + self.elapsed_eval_wall_sec
        if self.budget_cfg.max_run_minutes > 0 and session_wall_sec >= self.budget_cfg.max_run_minutes * 60.0:
            return f"budget_max_run_minutes:{self.budget_cfg.max_run_minutes}"
        if self.budget_cfg.max_gpu_hours > 0 and total_wall >= self.budget_cfg.max_gpu_hours * 3600.0:
            return f"budget_max_gpu_hours:{self.budget_cfg.max_gpu_hours}"

        # 4. Token budget caps
        max_tok_caps = [
            x for x in (self.train_cfg.max_tokens, self.budget_cfg.max_total_tokens) if x is not None
        ]
        if max_tok_caps and self.tokens_seen >= min(max_tok_caps):
            return f"max_tokens_reached:{min(max_tok_caps)}"

        # 5. External guardrail callback
        if self.stop_callback is not None:
            reason = self.stop_callback()
            if reason:
                return str(reason)

        return None

    # ------------------------------------------------------------------
    # Persistent Checkpointing & Exact Resumption
    # ------------------------------------------------------------------

    def save_checkpoint(self, tag: Optional[str] = None, is_best: bool = False) -> Path:
        """Atomically persist complete training state for exact post-disconnect resumption."""
        ckpt_t0 = time.perf_counter()
        filename = f"checkpoint_{tag}.pt" if tag else f"checkpoint_step_{self.step:06d}.pt"
        ckpt_path = self.output_dir / filename

        payload: Dict[str, Any] = {
            "format_version": 1,
            "step": self.step,
            "tokens_seen": self.tokens_seen,
            "elapsed_train_wall_sec": self.elapsed_train_wall_sec,
            "elapsed_eval_wall_sec": self.elapsed_eval_wall_sec,
            "elapsed_ckpt_wall_sec": self.elapsed_ckpt_wall_sec,
            "total_mechanism_overhead_sec": self.total_mechanism_overhead_sec,
            "train_loss_ema": self.train_loss_ema,
            "last_train_loss": self.last_train_loss,
            "last_dev_val_loss": self.last_dev_val_loss,
            "prev_eval_wall_sec": self.prev_eval_wall_sec,
            "prev_eval_tokens": self.prev_eval_tokens,
            "prev_eval_val_loss": self.prev_eval_val_loss,
            "best_dev_val_loss": self.best_dev_val_loss,
            "time_to_target_loss_sec": self.time_to_target_loss_sec,
            "tokens_to_target_loss": self.tokens_to_target_loss,
            "step_to_target_loss": self.step_to_target_loss,
            "model_state_dict": unwrap_model(self.model).state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "mechanism_state_dict": self.mechanism.state_dict(),
            "data_loader_state_dict": self.train_loader.state_dict(),
            "rng_states": capture_rng_states(),
            "train_config": self.train_cfg.to_dict(),
            "mechanism_config": self.mechanism_cfg.to_dict(),
            "model_config": self.model_cfg.to_dict() if self.model_cfg is not None else None,
            "hardware": self.hw.to_dict(),
        }

        _atomic_torch_save(payload, ckpt_path)
        latest_path = self.output_dir / "checkpoint_latest.pt"
        if ckpt_path != latest_path:
            _atomic_torch_save(payload, latest_path)
        self.latest_checkpoint_path = latest_path

        if is_best:
            best_path = self.output_dir / "checkpoint_best.pt"
            _atomic_torch_save(payload, best_path)
            self.best_checkpoint_path = best_path

        self.elapsed_ckpt_wall_sec += time.perf_counter() - ckpt_t0
        return ckpt_path

    def load_checkpoint(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Restore complete training state (weights, optimizer, mechanism, RNG, loader, wall-clock)."""
        ckpt_path = Path(path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        # weights_only=False is required to restore Python/NumPy RNG tuples alongside tensors
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        unwrap_model(self.model).load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if self.scaler is not None and ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("mechanism_state_dict") is not None:
            self.mechanism.load_state_dict(ckpt["mechanism_state_dict"])
        if ckpt.get("data_loader_state_dict") is not None:
            self.train_loader.load_state_dict(ckpt["data_loader_state_dict"])

        self.step = int(ckpt.get("step", 0))
        self.tokens_seen = int(ckpt.get("tokens_seen", 0))
        self.elapsed_train_wall_sec = float(ckpt.get("elapsed_train_wall_sec", 0.0))
        self.elapsed_eval_wall_sec = float(ckpt.get("elapsed_eval_wall_sec", 0.0))
        self.elapsed_ckpt_wall_sec = float(ckpt.get("elapsed_ckpt_wall_sec", 0.0))
        self.total_mechanism_overhead_sec = float(ckpt.get("total_mechanism_overhead_sec", 0.0))
        self.train_loss_ema = ckpt.get("train_loss_ema")
        self.last_train_loss = ckpt.get("last_train_loss")
        self.last_dev_val_loss = ckpt.get("last_dev_val_loss")
        self.prev_eval_wall_sec = ckpt.get("prev_eval_wall_sec")
        self.prev_eval_tokens = ckpt.get("prev_eval_tokens")
        self.prev_eval_val_loss = ckpt.get("prev_eval_val_loss")
        self.best_dev_val_loss = ckpt.get("best_dev_val_loss")
        self.time_to_target_loss_sec = ckpt.get("time_to_target_loss_sec")
        self.tokens_to_target_loss = ckpt.get("tokens_to_target_loss")
        self.step_to_target_loss = ckpt.get("step_to_target_loss")

        if ckpt.get("rng_states") is not None:
            restore_rng_states(ckpt["rng_states"])

        self.latest_checkpoint_path = ckpt_path
        return ckpt

    # ------------------------------------------------------------------
    # Dev Validation Evaluation (Tracked Separately from Train Wall-Clock)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate_dev_val(self, max_batches: Optional[int] = None) -> Dict[str, float]:
        """Evaluate model on `dev_val` without mutating training loader state."""
        if self.dev_val_loader is None:
            raise RuntimeError("No dev_val_loader was provided to TrainingEngine.")

        was_training = self.model.training
        self.model.eval()
        _sync_if_cuda(self.device)
        t0 = time.perf_counter()

        total_loss = 0.0
        total_tokens = 0
        n_batches = 0
        limit = max_batches if max_batches is not None else self.train_cfg.eval_steps

        for batch in self.dev_val_loader.iter_eval(max_batches=limit):
            x = batch.input_ids.to(self.device, non_blocking=True)
            y = batch.targets.to(self.device, non_blocking=True)
            with self._autocast_context():
                _, loss, _ = _model_forward_with_loss(self.model, x, y)
            n_tok = int(y.numel())
            total_loss += float(loss.detach().item()) * n_tok
            total_tokens += n_tok
            n_batches += 1

        _sync_if_cuda(self.device)
        eval_wall = time.perf_counter() - t0
        self.elapsed_eval_wall_sec += eval_wall

        if was_training:
            self.model.train()

        mean_loss = total_loss / max(1, total_tokens)
        ppl = math.exp(min(mean_loss, 20.0))
        return {
            "dev_val_loss": mean_loss,
            "dev_val_ppl": ppl,
            "eval_batches": float(n_batches),
            "eval_tokens": float(total_tokens),
            "eval_wall_sec": eval_wall,
        }

    # ------------------------------------------------------------------
    # Core Training Loop
    # ------------------------------------------------------------------

    def train(self) -> TrainResult:
        """Run controlled training up to `max_steps` (or stop condition) and return `TrainResult`."""
        self.model.train()
        session_start = time.perf_counter()
        stopped_early = False
        stop_reason: Optional[str] = None
        mech_active = self.mechanism.is_active
        grad_accum = self.train_cfg.grad_accum_steps

        while self.step < self.train_cfg.max_steps:
            # Check stop conditions before starting a new optimizer step
            stop_reason = self._check_stop_conditions(time.perf_counter() - session_start)
            if stop_reason is not None:
                stopped_early = True
                self.save_checkpoint(tag="emergency")
                self._log_event(
                    {
                        "event": "emergency_stop",
                        "step": self.step,
                        "tokens_seen": self.tokens_seen,
                        "stop_reason": stop_reason,
                        "elapsed_train_wall_sec": round(self.elapsed_train_wall_sec, 6),
                    }
                )
                break

            _sync_if_cuda(self.device)
            step_t0 = time.perf_counter()
            mech_overhead_sec = 0.0
            mech_metrics: Dict[str, float] = {}
            aux_accum: Dict[str, float] = {}

            # Update LR schedule for this step
            lrs = self.scheduler.step(self.step)
            current_lr = lrs[0] if lrs else self.train_cfg.lr

            ctx = StepContext(
                step=self.step,
                max_steps=self.train_cfg.max_steps,
                tokens_seen=self.tokens_seen,
                elapsed_wall_sec=self.elapsed_train_wall_sec,
                grad_accum_steps=grad_accum,
                lr=current_lr,
                train_loss_ema=self.train_loss_ema,
                last_val_loss=self.last_dev_val_loss,
            )

            # Mechanism pre_step hook (overhead explicitly timed!)
            if mech_active:
                m0 = time.perf_counter()
                m_out = self.mechanism.pre_step(self.raw_model, self.optimizer, ctx)
                _sync_if_cuda(self.device)
                mech_overhead_sec += time.perf_counter() - m0
                mech_metrics.update(m_out)

            self.optimizer.zero_grad(set_to_none=True)

            step_loss_sum = 0.0
            step_tokens = 0

            for micro in range(grad_accum):
                ctx.micro_step = micro
                batch = self.train_loader.next_batch(wrap_epoch=True)

                if mech_active:
                    m0 = time.perf_counter()
                    batch = self.mechanism.transform_batch(batch, ctx)
                    mech_overhead_sec += time.perf_counter() - m0

                x = batch.input_ids.to(self.device, non_blocking=True)
                y = batch.targets.to(self.device, non_blocking=True)

                with self._autocast_context():
                    logits, base_loss, aux = _model_forward_with_loss(
                        self.model,
                        x,
                        y,
                        return_per_token_loss=mech_active and self.mechanism.needs_per_token_loss,
                        return_hidden_states=mech_active and self.mechanism.needs_hidden_states,
                    )
                    if mech_active:
                        m0 = time.perf_counter()
                        eff_loss, loss_metrics = self.mechanism.compute_loss(
                            self.raw_model, x, y, logits, base_loss, aux, ctx
                        )
                        _sync_if_cuda(self.device)
                        mech_overhead_sec += time.perf_counter() - m0
                        mech_metrics.update(loss_metrics)
                    else:
                        eff_loss = base_loss

                    scaled_loss = eff_loss / float(grad_accum)

                if self.scaler is not None:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                step_loss_sum += float(base_loss.detach().item())
                step_tokens += int(y.numel())
                for k, v in aux.items():
                    if isinstance(v, (int, float)):
                        aux_accum[k] = aux_accum.get(k, 0.0) + float(v) / float(grad_accum)
                    elif isinstance(v, torch.Tensor) and v.numel() == 1:
                        aux_accum[k] = aux_accum.get(k, 0.0) + float(v.detach().item()) / float(grad_accum)

            # Unscale before mechanism gradient modification and gradient clipping
            aux_opts = self.mechanism.aux_optimizers() if mech_active else []
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                for a_opt in aux_opts:
                    self.scaler.unscale_(a_opt)

            if mech_active:
                m0 = time.perf_counter()
                g_out = self.mechanism.modify_gradients(self.raw_model, self.optimizer, ctx)
                _sync_if_cuda(self.device)
                mech_overhead_sec += time.perf_counter() - m0
                mech_metrics.update(g_out)

            # Gradient clipping
            if self.train_cfg.grad_clip and self.train_cfg.grad_clip > 0.0:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    self.raw_model.parameters(), self.train_cfg.grad_clip
                )
                grad_norm = float(grad_norm_t.detach().item())
                if aux_opts:
                    aux_params = self.mechanism.aux_parameters()
                    if aux_params:
                        torch.nn.utils.clip_grad_norm_(aux_params, self.train_cfg.grad_clip)
            else:
                sq = 0.0
                for p in self.raw_model.parameters():
                    if p.grad is not None:
                        sq += float(p.grad.detach().float().norm().item()) ** 2
                grad_norm = math.sqrt(sq)

            # Optimizer step (main + any training-only auxiliary optimizers)
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                if aux_opts:
                    m0 = time.perf_counter()
                    for a_opt in aux_opts:
                        self.scaler.step(a_opt)
                    _sync_if_cuda(self.device)
                    mech_overhead_sec += time.perf_counter() - m0
                self.scaler.update()
            else:
                self.optimizer.step()
                if aux_opts:
                    m0 = time.perf_counter()
                    for a_opt in aux_opts:
                        a_opt.step()
                    _sync_if_cuda(self.device)
                    mech_overhead_sec += time.perf_counter() - m0

            if mech_active:
                m0 = time.perf_counter()
                p_out = self.mechanism.post_step(self.raw_model, self.optimizer, ctx)
                _sync_if_cuda(self.device)
                mech_overhead_sec += time.perf_counter() - m0
                mech_metrics.update(p_out)

            _sync_if_cuda(self.device)
            step_wall_sec = time.perf_counter() - step_t0

            # Advance counters (total wall-clock ALWAYS includes all step + mechanism overhead)
            self.step += 1
            self.tokens_seen += step_tokens
            self.elapsed_train_wall_sec += step_wall_sec
            self.total_mechanism_overhead_sec += mech_overhead_sec

            mean_step_loss = step_loss_sum / float(grad_accum)
            self.last_train_loss = mean_step_loss
            if self.train_loss_ema is None:
                self.train_loss_ema = mean_step_loss
            else:
                self.train_loss_ema = 0.95 * self.train_loss_ema + 0.05 * mean_step_loss

            # Telemetry logging
            if (
                self.step == 1
                or self.step % max(1, self.train_cfg.log_interval) == 0
                or self.step == self.train_cfg.max_steps
            ):
                tok_per_sec = float(step_tokens) / max(step_wall_sec, 1e-9)
                record: Dict[str, Any] = {
                    "event": "train_step",
                    "step": self.step,
                    "tokens_seen": self.tokens_seen,
                    "train_loss": round(mean_step_loss, 6),
                    "train_loss_ema": round(self.train_loss_ema, 6),
                    "grad_norm": round(grad_norm, 6),
                    "lr": current_lr,
                    "step_wall_ms": round(step_wall_sec * 1000.0, 3),
                    "mechanism_overhead_ms": round(mech_overhead_sec * 1000.0, 3),
                    "elapsed_train_wall_sec": round(self.elapsed_train_wall_sec, 6),
                    "tokens_per_sec": round(tok_per_sec, 2),
                    "peak_vram_mb": _peak_vram_mb(self.device),
                }
                if mech_metrics:
                    record["mechanism_metrics"] = {
                        k: round(float(v), 6) for k, v in mech_metrics.items()
                    }
                if aux_accum:
                    record["aux_metrics"] = {
                        k: round(float(v), 6) for k, v in aux_accum.items()
                    }
                self._log_event(record)

            # Periodic dev_val evaluation
            should_eval = (
                self.dev_val_loader is not None
                and self.train_cfg.eval_interval > 0
                and (
                    self.step % self.train_cfg.eval_interval == 0
                    or self.step == self.train_cfg.max_steps
                )
            )
            if should_eval:
                eval_metrics = self.evaluate_dev_val()
                val_loss = eval_metrics["dev_val_loss"]
                val_ppl = eval_metrics["dev_val_ppl"]
                self.last_dev_val_loss = val_loss

                is_best = self.best_dev_val_loss is None or val_loss < self.best_dev_val_loss
                if is_best:
                    self.best_dev_val_loss = val_loss

                # Record exact time-to-target-loss milestone on first crossing
                # (linearly interpolated between adjacent dev_val points per protocol)
                target = self.train_cfg.target_val_loss
                if (
                    target is not None
                    and self.time_to_target_loss_sec is None
                    and val_loss <= target
                ):
                    if (
                        self.prev_eval_val_loss is not None
                        and self.prev_eval_wall_sec is not None
                        and self.prev_eval_tokens is not None
                        and self.prev_eval_val_loss > target
                        and self.prev_eval_val_loss > val_loss
                    ):
                        frac = (self.prev_eval_val_loss - target) / (self.prev_eval_val_loss - val_loss)
                        frac = min(1.0, max(0.0, frac))
                        self.time_to_target_loss_sec = self.prev_eval_wall_sec + frac * (
                            self.elapsed_train_wall_sec - self.prev_eval_wall_sec
                        )
                        self.tokens_to_target_loss = int(
                            round(
                                self.prev_eval_tokens
                                + frac * (self.tokens_seen - self.prev_eval_tokens)
                            )
                        )
                    else:
                        self.time_to_target_loss_sec = self.elapsed_train_wall_sec
                        self.tokens_to_target_loss = self.tokens_seen
                    self.step_to_target_loss = self.step

                self.prev_eval_val_loss = val_loss
                self.prev_eval_wall_sec = self.elapsed_train_wall_sec
                self.prev_eval_tokens = self.tokens_seen

                self._log_event(
                    {
                        "event": "eval",
                        "step": self.step,
                        "tokens_seen": self.tokens_seen,
                        "dev_val_loss": round(val_loss, 6),
                        "dev_val_ppl": round(val_ppl, 4),
                        "eval_wall_sec": round(eval_metrics["eval_wall_sec"], 6),
                        "elapsed_train_wall_sec": round(self.elapsed_train_wall_sec, 6),
                        "elapsed_total_wall_sec": round(
                            self.elapsed_train_wall_sec + self.elapsed_eval_wall_sec, 6
                        ),
                        "is_best": is_best,
                        "target_val_loss_reached": self.time_to_target_loss_sec is not None,
                        "time_to_target_loss_sec": (
                            round(self.time_to_target_loss_sec, 6)
                            if self.time_to_target_loss_sec is not None
                            else None
                        ),
                    }
                )
                if is_best:
                    self.save_checkpoint(tag="best", is_best=True)

            # Periodic checkpointing
            if (
                self.train_cfg.checkpoint_interval > 0
                and self.step % self.train_cfg.checkpoint_interval == 0
                and self.step < self.train_cfg.max_steps
            ):
                self.save_checkpoint()

        # Save final checkpoint at clean completion
        if not stopped_early:
            self.save_checkpoint(tag="final")

        total_wall = self.elapsed_train_wall_sec + self.elapsed_eval_wall_sec
        avg_tps = float(self.tokens_seen) / max(self.elapsed_train_wall_sec, 1e-9)

        result = TrainResult(
            run_dir=str(self.output_dir),
            hardware=self.hw.to_dict(),
            final_step=self.step,
            tokens_seen=self.tokens_seen,
            elapsed_train_wall_sec=round(self.elapsed_train_wall_sec, 6),
            elapsed_eval_wall_sec=round(self.elapsed_eval_wall_sec, 6),
            elapsed_total_wall_sec=round(total_wall, 6),
            total_mechanism_overhead_sec=round(self.total_mechanism_overhead_sec, 6),
            elapsed_ckpt_wall_sec=round(self.elapsed_ckpt_wall_sec, 6),
            final_train_loss=(
                round(self.last_train_loss, 6) if self.last_train_loss is not None else None
            ),
            final_dev_val_loss=(
                round(self.last_dev_val_loss, 6) if self.last_dev_val_loss is not None else None
            ),
            final_dev_val_ppl=(
                round(math.exp(min(self.last_dev_val_loss, 20.0)), 4)
                if self.last_dev_val_loss is not None
                else None
            ),
            best_dev_val_loss=(
                round(self.best_dev_val_loss, 6) if self.best_dev_val_loss is not None else None
            ),
            best_dev_val_ppl=(
                round(math.exp(min(self.best_dev_val_loss, 20.0)), 4)
                if self.best_dev_val_loss is not None
                else None
            ),
            target_val_loss=self.train_cfg.target_val_loss,
            target_val_loss_reached=self.time_to_target_loss_sec is not None,
            time_to_target_loss_sec=(
                round(self.time_to_target_loss_sec, 6)
                if self.time_to_target_loss_sec is not None
                else None
            ),
            tokens_to_target_loss=self.tokens_to_target_loss,
            step_to_target_loss=self.step_to_target_loss,
            avg_tokens_per_sec=round(avg_tps, 2),
            peak_vram_mb=_peak_vram_mb(self.device),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            latest_checkpoint_path=(
                str(self.latest_checkpoint_path) if self.latest_checkpoint_path else None
            ),
            best_checkpoint_path=(
                str(self.best_checkpoint_path) if self.best_checkpoint_path else None
            ),
            metrics_jsonl_path=str(self.metrics_path),
            optimizer_name=self.train_cfg.optimizer,
            mechanism_name=self.mechanism.name,
        )
        self._log_event({"event": "run_summary", **result.to_dict()})
        return result


__all__ = [
    "HardwareInfo",
    "detect_hardware",
    "seed_everything",
    "capture_rng_states",
    "restore_rng_states",
    "unwrap_model",
    "TrainResult",
    "TrainingEngine",
]
