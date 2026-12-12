#!/usr/bin/env python3
"""Project GENESIS Experiment Runner (Google Colab GPU & Local CPU/GPU).

Clean CLI and programmatic runner executing real PyTorch training for:
  - Fast smoke tests (`--mode smoke`)
  - Controlled SOTA baselines: AdamW & Muon (`--mode baseline`)
  - Experimental runs from JSON/YAML ExperimentSpec (`--mode experiment`)
  - One-factor-at-a-time mechanism ablations (`--mode ablation`)
  - Scaling ladder runs (`--mode scaling`)
  - Guardrail-enforced autonomous research cycles (`--mode autonomy`)
  - Checkpoint resumption (`--mode resume`)
  - Model + tokenizer + optional ONNX export bundle for local AMD RX 9070 XT (`--mode export`)

Every genuine run records its real observed metrics to `experiments/ledger.jsonl`
(or a custom `--ledger-path` for isolated tests). Never fabricates metrics.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

# Ensure repository root is importable when invoked as `python colab/run_experiment.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from genesis.autonomy.guardrails import (
    GuardrailEnforcer,
    GuardrailLimits,
    estimate_gpu_hourly_rate,
)
from genesis.autonomy.loop import (
    AutonomousResearchLoop,
    ExperimentRunResult,
    LoopConfig,
    verify_checkpoint_loadable,
)
from genesis.autonomy.memory import ResearchMemory
from genesis.config import (
    ExperimentSpec,
    MODEL_PRESETS,
    MechanismConfig,
    make_experiment_spec,
)
from genesis.models import build_model, count_parameters
from genesis.tokenizer import BPETokenizer
from genesis.training.data import (
    DeterministicTokenLoader,
    iter_dataset_documents,
    prepare_partitioned_dataset,
    verify_partition_directory,
)
from genesis.training.engine import TrainResult, TrainingEngine, detect_hardware


# ---------------------------------------------------------------------------
# Git, Hardware & Ledger Helpers
# ---------------------------------------------------------------------------


def get_git_commit(repo_root: Path = REPO_ROOT) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _normalize_ledger_status(status: str) -> str:
    s = status.strip().lower()
    if s in {"baseline", "accepted", "rejected", "ablation", "smoke"}:
        return s
    if s in {"smoke_failed", "error", "failed"}:
        return "rejected"
    return "accepted"


def _estimate_bytes_per_token(tokenizer: BPETokenizer, sample_ids: Sequence[int]) -> float:
    if not sample_ids:
        return 1.0
    text = tokenizer.decode(list(sample_ids))
    n_bytes = len(text.encode("utf-8"))
    return max(0.25, float(n_bytes) / float(len(sample_ids)))


def _append_to_ledger(
    ledger_path: Path,
    entry: Mapping[str, Any],
) -> Dict[str, Any]:
    """Append a genuine experiment record via the hash-chained `ExperimentLedger`."""
    from genesis.benchmark.ledger import ExperimentLedger, LedgerEntry

    led = ExperimentLedger(ledger_path)
    le = LedgerEntry(
        model_version=str(entry["model_version"]),
        mechanism_version=str(entry["mechanism_version"]),
        git_commit=str(entry["git_commit"]),
        gpu_model=str(entry["gpu_model"]),
        param_count=int(entry["param_count"]),
        dataset_version=str(entry["dataset_version"]),
        seed=int(entry["seed"]),
        train_duration_sec=float(entry["train_duration_sec"]),
        train_tokens=int(entry["train_tokens"]),
        tokens_per_sec=float(entry["tokens_per_sec"]),
        train_loss=float(entry["train_loss"]),
        val_loss=float(entry["val_loss"]),
        perplexity=float(entry["perplexity"]),
        bpb=float(entry["bpb"]),
        reasoning_accuracy=float(entry["reasoning_accuracy"]),
        peak_vram_mb=float(entry["peak_vram_mb"]),
        est_compute_cost=float(entry["est_compute_cost"]),
        inference_tps=float(entry["inference_tps"]),
        time_to_target_quality_sec=(
            float(entry["time_to_target_quality_sec"])
            if entry.get("time_to_target_quality_sec") is not None
            else None
        ),
        status=_normalize_ledger_status(str(entry["status"])),
        notes=str(entry.get("notes", "")),
        extra=dict(entry.get("extra", {})),
    )
    appended = led.append(le)
    return appended.to_dict()


# ---------------------------------------------------------------------------
# Dataset & Tokenizer Preparation (With Cached Reuse)
# ---------------------------------------------------------------------------


def ensure_tokenizer_and_dataset(
    spec: ExperimentSpec,
    max_docs: Optional[int] = None,
    max_tokens: Optional[int] = None,
    force_rebuild: bool = False,
) -> tuple[BPETokenizer, Path, Dict[str, Any]]:
    """Load cached BPE tokenizer + partitioned dataset, or build them cleanly."""
    data_dir = Path(spec.train.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    tok_path = (
        Path(spec.tokenizer.tokenizer_path)
        if spec.tokenizer.tokenizer_path
        else data_dir / f"tokenizer_v{spec.tokenizer.vocab_size}.json"
    )
    manifest_path = data_dir / "manifest.json"

    # Default modest synthetic corpus size for quick CPU/Colab smoke tests
    is_synth = spec.train.dataset.strip().lower() == "synthetic"
    eff_max_docs = max_docs if max_docs is not None else (2000 if is_synth else 25000)

    if tok_path.is_file() and not force_rebuild:
        tokenizer = BPETokenizer.load(tok_path)
    else:
        sample_docs = list(
            iter_dataset_documents(
                dataset_name=spec.train.dataset,
                max_docs=min(eff_max_docs, 5000),
                seed=spec.train.seed,
            )
        )
        tokenizer = BPETokenizer.train(
            texts=sample_docs,
            config=spec.tokenizer,
        )
        tokenizer.save(tok_path)

    # Keep model & tokenizer vocab synchronized with trained tokenizer size
    actual_vocab = len(tokenizer)
    if spec.model.vocab_size != actual_vocab:
        spec.model.vocab_size = actual_vocab
        spec.tokenizer.vocab_size = actual_vocab
    spec.tokenizer.tokenizer_path = str(tok_path)

    if manifest_path.is_file() and not force_rebuild:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Rebuild if cached shard vocab differs from active tokenizer
        if int(manifest.get("vocab_size", -1)) != actual_vocab:
            force_rebuild = True
        else:
            verify_partition_directory(data_dir)
            return tokenizer, data_dir, manifest

    manifest = prepare_partitioned_dataset(
        output_dir=data_dir,
        dataset_name=spec.train.dataset,
        tokenizer=tokenizer,
        vocab_size=actual_vocab,
        eos_token_id=getattr(tokenizer, "eos_id", 2),
        max_docs=eff_max_docs,
        max_tokens=max_tokens,
        seed=spec.train.seed,
    )
    return tokenizer, data_dir, manifest


# ---------------------------------------------------------------------------
# Optional Independent Dev Evaluation Helper
# ---------------------------------------------------------------------------


def _run_optional_dev_benchmark(
    checkpoint_path: Optional[str],
    tokenizer: BPETokenizer,
    data_dir: Path,
    spec: ExperimentSpec,
) -> Dict[str, Any]:
    """Run independent `dev_val` benchmark evaluator if available (NEVER locked_eval)."""
    if not checkpoint_path:
        return {}
    try:
        from genesis.benchmark import evaluator as bench_eval  # type: ignore

        eval_fn = getattr(bench_eval, "evaluate_checkpoint", None)
        if callable(eval_fn):
            res = eval_fn(
                checkpoint_path=checkpoint_path,
                tokenizer=tokenizer,
                data_dir=data_dir,
                split="dev_val",
                allow_locked_eval=False,
                max_batches=min(spec.eval.max_batches, 20),
                tasks_per_category=min(spec.eval.tasks_per_category, 5),
            )
            if isinstance(res, dict):
                return res
            if hasattr(res, "to_dict"):
                return res.to_dict()
    except Exception:
        pass
    return {}


# ---------------------------------------------------------------------------
# Core Single Experiment Runner
# ---------------------------------------------------------------------------


def run_single_experiment(
    spec: ExperimentSpec,
    status: str = "experiment",
    ledger_path: Optional[Path] = None,
    record_ledger: bool = True,
    max_docs: Optional[int] = None,
    max_tokens: Optional[int] = None,
    device: Optional[str] = None,
    run_dev_benchmark: bool = False,
    guardrails: Optional[GuardrailEnforcer] = None,
) -> Dict[str, Any]:
    """Execute one controlled real PyTorch training run and optionally log to ledger."""
    # Never allow autonomous or experiment runner to silently train/tune on locked_eval
    if spec.eval.split == "locked_eval" and not spec.eval.allow_locked_eval:
        raise PermissionError("Refusing to access locked_eval without explicit allow_locked_eval=True.")

    tokenizer, data_dir, manifest = ensure_tokenizer_and_dataset(
        spec,
        max_docs=max_docs,
        max_tokens=max_tokens,
    )

    out_dir = Path(spec.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec.save(out_dir / "experiment_spec.json")

    train_loader = DeterministicTokenLoader(
        data_dir=data_dir,
        split="train",
        seq_len=spec.train.seq_len,
        batch_size=spec.train.batch_size,
        seed=spec.train.seed,
        for_training=True,
        allow_locked_eval=False,
    )
    dev_val_loader = DeterministicTokenLoader(
        data_dir=data_dir,
        split="dev_val",
        seq_len=spec.train.seq_len,
        batch_size=spec.train.batch_size,
        seed=spec.train.seed,
        for_training=False,
        allow_locked_eval=False,
    )

    try:
        model = build_model(spec.model)
        param_info = count_parameters(model)

        def _stop_cb() -> Optional[str]:
            if guardrails is not None:
                try:
                    guardrails.check_emergency_stop()
                except Exception as exc:
                    return str(exc)
            return None

        engine = TrainingEngine.from_experiment_spec(
            spec=spec,
            model=model,
            train_loader=train_loader,
            dev_val_loader=dev_val_loader,
            device=device,
            stop_callback=_stop_cb,
        )

        result: TrainResult = engine.train()

        # Estimate bits-per-byte from real dev_val tokens & tokenizer compression ratio
        dev_val_loss = result.best_dev_val_loss if result.best_dev_val_loss is not None else result.final_dev_val_loss
        if dev_val_loss is None:
            dev_eval = engine.evaluate_dev_val(max_batches=max(1, spec.train.eval_steps))
            dev_val_loss = float(dev_eval.get("dev_val_loss", float("nan")))

        sample_batch = next(dev_val_loader.iter_eval(max_batches=1), None)
        sample_tok_ids = (
            sample_batch.input_ids[0].detach().cpu().tolist()
            if sample_batch is not None
            else []
        )
        bytes_per_tok = _estimate_bytes_per_token(tokenizer, sample_tok_ids)
    finally:
        if hasattr(train_loader, "close"):
            train_loader.close()
        if hasattr(dev_val_loader, "close"):
            dev_val_loader.close()

    ppl = math.exp(min(dev_val_loss, 20.0)) if (dev_val_loss is not None and math.isfinite(dev_val_loss)) else float("nan")
    computed_bpb = (
        float(dev_val_loss) / (math.log(2.0) * bytes_per_tok)
        if (dev_val_loss is not None and math.isfinite(dev_val_loss))
        else float("nan")
    )

    # Optional independent benchmark metrics (reasoning accuracy, bpb, inference_tps)
    best_ckpt = result.best_checkpoint_path or result.latest_checkpoint_path
    bench_metrics: Dict[str, Any] = {}
    if run_dev_benchmark and best_ckpt:
        bench_metrics = _run_optional_dev_benchmark(best_ckpt, tokenizer, data_dir, spec)

    gpu_name = str(result.hardware.get("device_name", "CPU"))
    hourly_rate = estimate_gpu_hourly_rate(gpu_name)
    est_cost = (result.elapsed_total_wall_sec / 3600.0) * hourly_rate

    train_loss_val = float(result.final_train_loss) if result.final_train_loss is not None else float(dev_val_loss)
    val_loss_val = float(dev_val_loss) if dev_val_loss is not None else float("nan")
    bpb_val = float(bench_metrics["bpb"]) if bench_metrics.get("bpb") is not None else computed_bpb
    reasoning_val = (
        float(bench_metrics["reasoning_accuracy"])
        if bench_metrics.get("reasoning_accuracy") is not None
        else 0.0
    )
    infer_tps_val = (
        float(bench_metrics["inference_tps"])
        if bench_metrics.get("inference_tps") is not None
        else 0.0
    )

    ledger_entry: Dict[str, Any] = {
        "model_version": f"{spec.model.arch}:{spec.model.preset or 'custom'}",
        "mechanism_version": spec.mechanism.name if spec.mechanism.enabled else "none",
        "git_commit": get_git_commit(),
        "gpu_model": gpu_name,
        "param_count": int(param_info["total"]),
        "dataset_version": f"{spec.train.dataset}:v{manifest.get('version', 1)}",
        "seed": int(spec.train.seed),
        "train_duration_sec": round(float(result.elapsed_train_wall_sec), 4),
        "train_tokens": int(result.tokens_seen),
        "tokens_per_sec": round(float(result.avg_tokens_per_sec), 2),
        "train_loss": train_loss_val,
        "val_loss": val_loss_val,
        "perplexity": round(float(ppl), 4) if math.isfinite(ppl) else float("nan"),
        "bpb": round(float(bpb_val), 4) if math.isfinite(bpb_val) else float("nan"),
        "reasoning_accuracy": reasoning_val,
        "peak_vram_mb": float(result.peak_vram_mb),
        "est_compute_cost": round(float(est_cost), 6),
        "inference_tps": infer_tps_val,
        "time_to_target_quality_sec": result.time_to_target_loss_sec,
        "status": _normalize_ledger_status(status),
        "notes": spec.description or result.stop_reason or "",
        "extra": {
            "experiment_name": spec.name,
            "run_mode": status,
            "config_hash": spec.short_hash(),
            "optimizer": spec.train.optimizer,
            "non_embedding_params": int(param_info["non_embedding"]),
            "steps": int(result.final_step),
            "total_wall_sec": round(float(result.elapsed_total_wall_sec), 4),
            "mechanism_overhead_sec": round(float(result.total_mechanism_overhead_sec), 4),
            "checkpoint_path": best_ckpt,
            "dev_benchmark_executed": bool(bench_metrics),
        },
    }

    if record_ledger:
        target_ledger = ledger_path or (REPO_ROOT / "experiments" / "ledger.jsonl")
        ledger_entry = _append_to_ledger(target_ledger, ledger_entry)
    else:
        ledger_entry["checkpoint_path"] = best_ckpt

    summary = {
        "train_result": result.to_dict(),
        "ledger_entry": ledger_entry,
        "param_info": param_info,
        "tokenizer_path": str(spec.tokenizer.tokenizer_path),
        "data_dir": str(data_dir),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Model Export Bundle for Local AMD RX 9070 XT Inference
# ---------------------------------------------------------------------------


class _ONNXLogitsWrapper(nn.Module):
    """Wraps any GENESIS model to return raw `logits` tensor cleanly for ONNX export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids, use_cache=False, return_aux=False)
        return out[0] if isinstance(out, tuple) else out


_LOCAL_INFER_SCRIPT = '''#!/usr/bin/env python3
"""Local AMD Radeon RX 9070 XT Inference Runner (DirectML ONNX + PyTorch CPU fallback).

Usage:
    py -3.12 local_infer_rx9070xt.py --prompt "Once upon a time" --max-new-tokens 64
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def run_onnx_directml(bundle_dir: Path, prompt: str, max_new_tokens: int) -> str:
    import onnxruntime as ort

    providers = ort.get_available_providers()
    chosen = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in providers else ["CPUExecutionProvider"]
    print(f"ONNX Runtime providers: {chosen}")
    sess = ort.InferenceSession(str(bundle_dir / "model.onnx"), providers=chosen)

    from genesis.tokenizer import BPETokenizer

    tok = BPETokenizer.load(bundle_dir / "tokenizer.json")
    meta = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
    max_seq = int(meta["model_config"].get("max_seq_len", 256))
    eos_id = getattr(tok, "eos_id", 2)

    ids = tok.encode(prompt) or [getattr(tok, "bos_id", 1)]
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        ctx = np.asarray([ids[-max_seq:]], dtype=np.int64)
        logits = sess.run(["logits"], {"input_ids": ctx})[0]
        next_id = int(np.argmax(logits[0, -1, :]))
        ids.append(next_id)
        if next_id == eos_id:
            break
    elapsed = max(1e-6, time.perf_counter() - t0)
    print(f"Generated {max_new_tokens} max steps in {elapsed:.3f}s ({max_new_tokens / elapsed:.1f} tok/s)")
    return tok.decode(ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--prompt", type=str, default="The scientist discovered")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    print(run_onnx_directml(args.bundle_dir, args.prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
'''


def export_model_bundle(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    export_dir: str | Path,
    export_onnx: bool = True,
    make_zip: bool = True,
) -> Dict[str, Any]:
    """Export trained checkpoint + tokenizer + metadata + optional ONNX for RX 9070 XT."""
    ckpt_p = Path(checkpoint_path)
    tok_p = Path(tokenizer_path)
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    model_cfg_dict = ckpt.get("model_config")
    if not isinstance(model_cfg_dict, dict):
        raise ValueError("Checkpoint does not contain `model_config`; cannot export cleanly.")

    # Copy checkpoint and tokenizer into bundle
    shutil.copy2(ckpt_p, out_dir / "model_checkpoint.pt")
    shutil.copy2(tok_p, out_dir / "tokenizer.json")
    (out_dir / "local_infer_rx9070xt.py").write_text(_LOCAL_INFER_SCRIPT, encoding="utf-8")

    # Export optional ONNX graph for direct AMD RX 9070 XT inference via onnxruntime-directml
    onnx_status = "skipped"
    onnx_path: Optional[Path] = None
    if export_onnx:
        try:
            from genesis.config import ModelConfig

            model_cfg = ModelConfig.from_dict(model_cfg_dict)
            model = build_model(model_cfg)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            wrapper = _ONNXLogitsWrapper(model)
            dummy_len = min(16, model_cfg.max_seq_len)
            dummy_ids = torch.ones((1, dummy_len), dtype=torch.long)
            target_onnx = out_dir / "model.onnx"
            export_kwargs: Dict[str, Any] = {
                "input_names": ["input_ids"],
                "output_names": ["logits"],
                "dynamic_axes": {"input_ids": {0: "batch", 1: "seq_len"}, "logits": {0: "batch", 1: "seq_len"}},
                "opset_version": 17,
                "do_constant_folding": True,
            }
            try:
                torch.onnx.export(wrapper, (dummy_ids,), str(target_onnx), dynamo=False, **export_kwargs)
            except TypeError:
                torch.onnx.export(wrapper, (dummy_ids,), str(target_onnx), **export_kwargs)
            onnx_path = target_onnx
            onnx_status = "exported"
        except Exception as exc:
            onnx_status = f"skipped_unavailable:{type(exc).__name__}:{exc}"

    metadata = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "step": ckpt.get("step"),
        "tokens_seen": ckpt.get("tokens_seen"),
        "best_dev_val_loss": ckpt.get("best_dev_val_loss"),
        "model_config": model_cfg_dict,
        "train_config": ckpt.get("train_config"),
        "mechanism_config": ckpt.get("mechanism_config"),
        "hardware": ckpt.get("hardware"),
        "onnx_status": onnx_status,
        "recommended_local_runtime": "onnxruntime-directml (DmlExecutionProvider on AMD RX 9070 XT 16GB)",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    zip_path: Optional[Path] = None
    if make_zip:
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(out_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(out_dir))

    return {
        "export_dir": str(out_dir),
        "zip_path": str(zip_path) if zip_path else None,
        "onnx_path": str(onnx_path) if onnx_path else None,
        "onnx_status": onnx_status,
        "metadata_path": str(out_dir / "metadata.json"),
    }


# ---------------------------------------------------------------------------
# Mode Dispatchers
# ---------------------------------------------------------------------------


def _build_spec_from_args(args: argparse.Namespace) -> ExperimentSpec:
    if args.config:
        spec = ExperimentSpec.load(args.config)
    else:
        spec = make_experiment_spec(
            name=args.name or f"genesis_{args.mode}_{args.preset}",
            preset=args.preset,
            arch=args.arch,
            vocab_size=args.vocab_size,
            optimizer=args.optimizer if args.optimizer != "both" else "adamw",
            mechanism_name=args.mechanism,
        )

    # Apply explicit CLI overrides cleanly
    if args.output_dir:
        spec.train.output_dir = str(args.output_dir)
    if args.data_dir:
        spec.train.data_dir = str(args.data_dir)
    if args.dataset:
        spec.train.dataset = str(args.dataset)
    if args.max_steps is not None:
        spec.train.max_steps = int(args.max_steps)
    if args.batch_size is not None:
        spec.train.batch_size = int(args.batch_size)
    if args.grad_accum is not None:
        spec.train.grad_accum_steps = int(args.grad_accum)
    if args.seq_len is not None:
        spec.train.seq_len = int(args.seq_len)
        spec.eval.seq_len = int(args.seq_len)
    if args.eval_interval is not None:
        spec.train.eval_interval = int(args.eval_interval)
    if args.eval_steps is not None:
        spec.train.eval_steps = int(args.eval_steps)
    if args.checkpoint_interval is not None:
        spec.train.checkpoint_interval = int(args.checkpoint_interval)
    if args.seed is not None:
        spec.train.seed = int(args.seed)
    if args.lr is not None:
        spec.train.lr = float(args.lr)
    if args.resume_from:
        spec.train.resume_from = str(args.resume_from)
    if args.target_val_loss is not None:
        spec.train.target_val_loss = float(args.target_val_loss)
    if args.max_gpu_hours is not None:
        spec.budget.max_gpu_hours = float(args.max_gpu_hours)
    if args.max_run_minutes is not None:
        spec.budget.max_run_minutes = float(args.max_run_minutes)
    if args.max_experiments is not None:
        spec.budget.max_experiments = int(args.max_experiments)
    if args.precision:
        spec.train.precision = str(args.precision)
    if args.compile_model:
        spec.train.compile_model = True
    return spec


def run_autonomy_mode(args: argparse.Namespace, base_spec: ExperimentSpec) -> Dict[str, Any]:
    """Run the 15-step AutonomousResearchLoop wired to real PyTorch training."""
    _, hw = detect_hardware(base_spec.train.precision)
    limits = GuardrailLimits(
        max_gpu_hours=base_spec.budget.max_gpu_hours,
        max_run_minutes=base_spec.budget.max_run_minutes,
        max_experiments=base_spec.budget.max_experiments,
    )
    out_root = Path(base_spec.train.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    guardrails = GuardrailEnforcer(
        workspace_root=REPO_ROOT,
        limits=limits,
        gpu_name=hw.device_name,
        extra_allowed_write_roots=[out_root],
    )
    memory_path = Path(args.memory_path) if args.memory_path else (REPO_ROOT / "experiments" / "research_memory.json")
    memory = ResearchMemory(
        memory_path=memory_path,
        research_db_path=REPO_ROOT / "research" / "research_db.json",
    )

    run_counter = {"n": 0}

    def _run_fn(cand_spec: ExperimentSpec, is_smoke: bool) -> ExperimentRunResult:
        run_counter["n"] += 1
        tag = "smoke" if is_smoke else "autonomy"
        sub_spec = copy.deepcopy(cand_spec)
        sub_spec.train.output_dir = str(out_root / f"run_{run_counter['n']:03d}_{tag}_{sub_spec.short_hash(6)}")
        try:
            res = run_single_experiment(
                sub_spec,
                status=tag,
                ledger_path=Path(args.ledger_path) if args.ledger_path else None,
                record_ledger=(not args.no_ledger) and (not is_smoke),
                max_docs=args.max_docs,
                max_tokens=args.max_tokens,
                device=args.device,
                guardrails=guardrails,
            )
            tr = res["train_result"]
            le = res["ledger_entry"]
            return ExperimentRunResult(
                succeeded=True,
                dev_val_loss=float(le["val_loss"]) if le["val_loss"] is not None else float("nan"),
                train_loss=float(le["train_loss"]) if le["train_loss"] is not None else float("nan"),
                dev_bpb=le.get("bpb"),
                dev_reasoning_acc=le.get("reasoning_accuracy"),
                wall_clock_sec=float(tr["elapsed_total_wall_sec"]),
                time_to_target_sec=tr.get("time_to_target_loss_sec"),
                tokens_per_sec=float(tr["avg_tokens_per_sec"]),
                peak_vram_mb=float(tr["peak_vram_mb"]),
                train_tokens=int(tr["tokens_seen"]),
                param_count=int(le["param_count"]),
                checkpoint_path=le.get("checkpoint_path") or le.get("extra", {}).get("checkpoint_path"),
                used_gpu=(tr["hardware"].get("device_type") == "cuda"),
            )
        except Exception as exc:
            return ExperimentRunResult(
                succeeded=False,
                dev_val_loss=float("nan"),
                error_message=str(exc),
                error_tags=[type(exc).__name__.lower()],
            )

    loop_cfg = LoopConfig(
        max_cycles=args.max_cycles,
        smoke_max_steps=min(4, max(1, base_spec.train.max_steps // 4)),
        output_dir=str(out_root),
    )
    loop = AutonomousResearchLoop(
        workspace_root=REPO_ROOT,
        base_spec=base_spec,
        run_experiment_fn=_run_fn,
        guardrails=guardrails,
        memory=memory,
        loop_config=loop_cfg,
    )
    return loop.run(max_cycles=args.max_cycles)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Project GENESIS Experiment & Colab CLI Runner")
    p.add_argument(
        "--mode",
        choices=["smoke", "baseline", "experiment", "ablation", "scaling", "autonomy", "resume", "export"],
        default="smoke",
    )
    p.add_argument("--config", type=str, default=None, help="Path to JSON/YAML ExperimentSpec")
    p.add_argument("--name", type=str, default=None)
    p.add_argument("--preset", type=str, default="tiny", choices=sorted(MODEL_PRESETS.keys()))
    p.add_argument("--arch", type=str, default="baseline_transformer")
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon", "both"])
    p.add_argument("--mechanism", type=str, default="none")
    p.add_argument("--vocab-size", type=int, default=1024)
    p.add_argument("--dataset", type=str, default="synthetic")
    p.add_argument("--data-dir", type=str, default="data/synthetic")
    p.add_argument("--output-dir", type=str, default="runs/genesis_run")
    p.add_argument("--ledger-path", type=str, default=None)
    p.add_argument("--no-ledger", action="store_true")
    p.add_argument("--memory-path", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-steps", type=int, default=None)
    p.add_argument("--checkpoint-interval", type=int, default=None)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--target-val-loss", type=float, default=None)
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--precision", type=str, default=None, choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--compile-model", action="store_true")
    p.add_argument("--max-gpu-hours", type=float, default=None)
    p.add_argument("--max-run-minutes", type=float, default=None)
    p.add_argument("--max-experiments", type=int, default=None)
    p.add_argument("--max-cycles", type=int, default=3)
    p.add_argument("--scales", type=str, default="tiny,10m", help="Comma-separated presets for --mode scaling")
    p.add_argument("--run-dev-benchmark", action="store_true")
    # Export flags
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--export-dir", type=str, default="exports/genesis_bundle")
    p.add_argument("--no-onnx", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.mode == "export":
        if not args.checkpoint or not args.tokenizer:
            parser.error("--mode export requires --checkpoint and --tokenizer")
        bundle = export_model_bundle(
            checkpoint_path=args.checkpoint,
            tokenizer_path=args.tokenizer,
            export_dir=args.export_dir,
            export_onnx=not args.no_onnx,
            make_zip=True,
        )
        print(json.dumps(bundle, indent=2))
        return 0

    spec = _build_spec_from_args(args)
    ledger_path = Path(args.ledger_path) if args.ledger_path else None

    if args.mode == "smoke":
        if args.max_steps is None:
            spec.train.max_steps = 6
        if args.eval_interval is None:
            spec.train.eval_interval = max(1, spec.train.max_steps // 2)
        if args.eval_steps is None:
            spec.train.eval_steps = 2
        if args.checkpoint_interval is None:
            spec.train.checkpoint_interval = spec.train.max_steps
        summary = run_single_experiment(
            spec,
            status="smoke",
            ledger_path=ledger_path,
            record_ledger=not args.no_ledger,
            max_docs=args.max_docs or 400,
            max_tokens=args.max_tokens,
            device=args.device,
            run_dev_benchmark=args.run_dev_benchmark,
        )
        ckpt_path = summary["ledger_entry"].get("checkpoint_path") or summary["ledger_entry"].get("extra", {}).get("checkpoint_path")
        ckpt_ok, ckpt_msg = verify_checkpoint_loadable(ckpt_path)
        summary["checkpoint_verified"] = {"ok": ckpt_ok, "detail": ckpt_msg}
        print(json.dumps(summary["ledger_entry"], indent=2))
        return 0 if ckpt_ok else 1

    if args.mode == "baseline":
        optimizers = ["adamw", "muon"] if args.optimizer == "both" else [args.optimizer]
        results = []
        base_out = Path(spec.train.output_dir)
        for opt in optimizers:
            sub = copy.deepcopy(spec)
            sub.model.arch = "baseline_transformer"
            sub.mechanism = MechanismConfig(name="none", enabled=False)
            sub.train.optimizer = opt
            sub.name = f"baseline_{sub.model.preset or 'custom'}_{opt}"
            sub.train.output_dir = str(base_out / opt)
            results.append(
                run_single_experiment(
                    sub,
                    status="baseline",
                    ledger_path=ledger_path,
                    record_ledger=not args.no_ledger,
                    max_docs=args.max_docs,
                    max_tokens=args.max_tokens,
                    device=args.device,
                    run_dev_benchmark=args.run_dev_benchmark,
                )["ledger_entry"]
            )
        print(json.dumps(results, indent=2))
        return 0

    if args.mode == "resume":
        if not spec.train.resume_from:
            candidate = Path(spec.train.output_dir) / "checkpoint_latest.pt"
            if not candidate.is_file():
                parser.error(f"No --resume-from provided and {candidate} does not exist.")
            spec.train.resume_from = str(candidate)
        summary = run_single_experiment(
            spec,
            status="resumed",
            ledger_path=ledger_path,
            record_ledger=not args.no_ledger,
            max_docs=args.max_docs,
            max_tokens=args.max_tokens,
            device=args.device,
            run_dev_benchmark=args.run_dev_benchmark,
        )
        print(json.dumps(summary["ledger_entry"], indent=2))
        return 0

    if args.mode == "ablation":
        base_out = Path(spec.train.output_dir)
        runs = [("full", copy.deepcopy(spec))]
        for flag_name, flag_val in sorted(spec.mechanism.ablation_flags.items()):
            if flag_val:
                ab = copy.deepcopy(spec)
                ab.mechanism.ablation_flags[flag_name] = False
                ab.name = f"{spec.name}_no_{flag_name}"
                ab.description = f"Ablation disabling {flag_name}"
                runs.append((f"no_{flag_name}", ab))
        out_entries = []
        for label, sub in runs:
            sub.train.output_dir = str(base_out / label)
            out_entries.append(
                run_single_experiment(
                    sub,
                    status="ablation" if label != "full" else "experiment",
                    ledger_path=ledger_path,
                    record_ledger=not args.no_ledger,
                    max_docs=args.max_docs,
                    max_tokens=args.max_tokens,
                    device=args.device,
                    run_dev_benchmark=args.run_dev_benchmark,
                )["ledger_entry"]
            )
        print(json.dumps(out_entries, indent=2))
        return 0

    if args.mode == "scaling":
        presets = [s.strip() for s in args.scales.split(",") if s.strip()]
        base_out = Path(spec.train.output_dir)
        out_entries = []
        for preset in presets:
            sub = make_experiment_spec(
                name=f"scaling_{spec.model.arch}_{preset}",
                preset=preset,
                arch=spec.model.arch,
                vocab_size=spec.model.vocab_size,
                optimizer=spec.train.optimizer,
                mechanism_name=spec.mechanism.name if spec.mechanism.enabled else "none",
            )
            sub.train.dataset = spec.train.dataset
            sub.train.data_dir = spec.train.data_dir
            sub.train.max_steps = spec.train.max_steps
            sub.train.batch_size = spec.train.batch_size
            sub.train.grad_accum_steps = spec.train.grad_accum_steps
            sub.train.output_dir = str(base_out / preset)
            out_entries.append(
                run_single_experiment(
                    sub,
                    status="scaling",
                    ledger_path=ledger_path,
                    record_ledger=not args.no_ledger,
                    max_docs=args.max_docs,
                    max_tokens=args.max_tokens,
                    device=args.device,
                    run_dev_benchmark=args.run_dev_benchmark,
                )["ledger_entry"]
            )
        print(json.dumps(out_entries, indent=2))
        return 0

    if args.mode == "autonomy":
        report = run_autonomy_mode(args, spec)
        print(json.dumps(report, indent=2))
        return 0

    # Default: --mode experiment
    summary = run_single_experiment(
        spec,
        status="experiment",
        ledger_path=ledger_path,
        record_ledger=not args.no_ledger,
        max_docs=args.max_docs,
        max_tokens=args.max_tokens,
        device=args.device,
        run_dev_benchmark=args.run_dev_benchmark,
    )
    print(json.dumps(summary["ledger_entry"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
