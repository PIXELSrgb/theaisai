"""Independent checkpoint & intelligence evaluator for Project GENESIS.

Evaluates any saved checkpoint (or in-memory model + tokenizer) on either
``dev_val`` or ``locked_eval`` without coupling to training logic.

Safeguards:
- Accessing ``locked_eval`` raises ``LockedEvalAccessError`` unless
  ``allow_locked_eval=True`` is passed explicitly.
- Every ``locked_eval`` run appends an immutable audit record to
  ``experiments/locked_eval_audit.jsonl`` (configurable).
- Computes tokenizer-agnostic bits-per-byte (BPB), validation loss,
  perplexity, dual-mode procedural intelligence scores (log-likelihood
  multiple-choice AND free-form autoregressive generation), calibration ECE,
  diagnostic probes, inference throughput (tokens/sec), peak VRAM (MB), and
  exact parameter counts.
"""

from __future__ import annotations

import json
import math
import os
import struct
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from genesis.benchmark.ledger import (
    LedgerEntry,
    detect_git_commit,
    estimate_compute_cost,
)
from genesis.benchmark.procedural_tasks import (
    ALL_CATEGORIES,
    BENCHMARK_VERSION,
    BenchmarkTask,
    VerificationResult,
    check_benchmark_contamination,
    compute_calibration_metrics,
    compute_consistency_metrics,
    compute_hallucination_rate,
    compute_memorization_generalization_gap,
    compute_repetition_metrics,
    generate_benchmark_suite,
    resolve_categories,
    summarize_verification_results,
    verify_prediction,
)
from genesis.config import EvalConfig, ModelConfig
from genesis.models import build_model, count_parameters
from genesis.tokenizer import BPETokenizer


class LockedEvalAccessError(PermissionError):
    """Raised when ``locked_eval`` is requested without explicit safeguard opt-in."""


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _gpu_model_name(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        return str(torch.cuda.get_device_name(device))
    return "CPU"


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)
    return 0.0


def _reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _extract_logits_and_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Normalize forward output across BaselineTransformer, GenesisModel, or raw nn.Module."""
    if targets is not None:
        try:
            out = model(input_ids, targets=targets, return_aux=False)
        except TypeError:
            try:
                out = model(input_ids, targets=targets)
            except TypeError:
                out = model(input_ids)
    else:
        try:
            out = model(input_ids, return_aux=False)
        except TypeError:
            out = model(input_ids)

    if isinstance(out, tuple):
        logits = out[0]
        loss = out[1] if len(out) >= 2 else None
    elif isinstance(out, dict):
        logits = out["logits"]
        loss = out.get("loss")
    else:
        logits = out
        loss = None

    if targets is not None and loss is None:
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
        )
    return logits, loss


def _encode_text(tokenizer: Any, text: str) -> List[int]:
    try:
        return list(tokenizer.encode(text, add_bos=False, add_eos=False))
    except TypeError:
        return list(tokenizer.encode(text))


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    try:
        return str(tokenizer.decode(list(ids), skip_special_tokens=True))
    except TypeError:
        return str(tokenizer.decode(list(ids)))


def _get_eos_id(tokenizer: Any) -> Optional[int]:
    for attr in ("eos_id", "eos_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            return val
    return None


def _get_max_seq_len(model: nn.Module) -> int:
    cfg = getattr(model, "cfg", None) or getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "max_seq_len"):
        return int(cfg.max_seq_len)
    return 512


def _append_locked_eval_audit(
    audit_log_path: Union[str, Path],
    record: Dict[str, Any],
) -> None:
    """Append an immutable audit record whenever ``locked_eval`` is accessed."""
    path = Path(audit_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


@dataclass
class EvaluationReport:
    """Complete independent benchmark evaluation report."""

    timestamp_utc: str
    benchmark_version: str
    split: str
    procedural_namespace: str
    checkpoint_path: Optional[str]
    device: str
    gpu_model: str
    git_commit: str
    param_counts: Dict[str, int]
    val_loss: Optional[float]
    perplexity: Optional[float]
    bpb: Optional[float]
    lm_eval_tokens: int
    lm_eval_bytes: int
    bytes_per_token: Optional[float]
    reasoning_accuracy: float
    mc_accuracy: Optional[float]
    mc_mean_margin: Optional[float]
    gen_accuracy: Optional[float]
    gen_mean_score: Optional[float]
    calibration: Dict[str, float]
    per_category: Dict[str, Dict[str, Any]]
    diagnostics: Dict[str, Any]
    inference_tps: float
    peak_vram_mb: float
    eval_wall_sec: float
    checkpoint_metadata: Dict[str, Any] = field(default_factory=dict)
    contamination: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(indent=2) + "\n", encoding="utf-8")
        return out

    def format_markdown(self) -> str:
        lines = [
            f"## Project GENESIS Independent Evaluation Report (`{self.split}`)",
            "",
            f"- **Timestamp (UTC)**: `{self.timestamp_utc}`",
            f"- **Checkpoint**: `{self.checkpoint_path or 'in-memory'}`",
            f"- **Device / GPU**: `{self.device}` (`{self.gpu_model}`)",
            f"- **Parameters**: `{self.param_counts.get('total', 0):,}` total "
            f"(`{self.param_counts.get('non_embedding', 0):,}` non-embedding)",
            f"- **Validation Loss**: `{f'{self.val_loss:.4f}' if self.val_loss is not None else 'N/A'}`",
            f"- **Perplexity**: `{f'{self.perplexity:.2f}' if self.perplexity is not None else 'N/A'}`",
            f"- **Bits-per-Byte (BPB)**: `{f'{self.bpb:.4f}' if self.bpb is not None else 'N/A'}`",
            f"- **Reasoning Accuracy (Primary)**: `{self.reasoning_accuracy:.4f}` "
            f"(MC: `{f'{self.mc_accuracy:.4f}' if self.mc_accuracy is not None else 'N/A'}`, "
            f"Gen: `{f'{self.gen_accuracy:.4f}' if self.gen_accuracy is not None else 'N/A'}`)",
            f"- **Calibration ECE / Brier**: `{self.calibration.get('ece', 0.0):.4f}` / `{self.calibration.get('brier_score', 0.0):.4f}`",
            f"- **Inference Speed**: `{self.inference_tps:.2f}` tok/s | **Peak VRAM**: `{self.peak_vram_mb:.1f}` MB",
            "",
            "| Capability Category | Tasks | MC Acc | Gen Acc | Gen Score |",
            "|---------------------|-------|--------|---------|-----------|",
        ]
        for cat, stats in sorted(self.per_category.items()):
            mc_s = f"{stats['mc_accuracy']:.4f}" if stats.get("mc_accuracy") is not None else "-"
            ga_s = f"{stats['gen_accuracy']:.4f}" if stats.get("gen_accuracy") is not None else "-"
            gs_s = f"{stats['gen_mean_score']:.4f}" if stats.get("gen_mean_score") is not None else "-"
            lines.append(
                f"| {cat} | {stats.get('count', 0)} | {mc_s} | {ga_s} | {gs_s} |"
            )
        return "\n".join(lines)


def load_checkpoint_for_eval(
    checkpoint_path: Union[str, Path],
    model_config: Optional[ModelConfig] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[nn.Module, ModelConfig, Dict[str, Any]]:
    """Load a GENESIS checkpoint independently into eval mode on the target device."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    target_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    payload = torch.load(ckpt_path, map_location=target_device, weights_only=False)

    if not isinstance(payload, dict):
        raise ValueError(f"Unexpected checkpoint payload type: {type(payload).__name__}")

    cfg = model_config
    if cfg is None:
        raw_cfg = payload.get("model_config")
        if raw_cfg is None:
            # Check sibling config.json next to checkpoint
            sibling_cfg = ckpt_path.parent / "model_config.json"
            if sibling_cfg.exists():
                cfg = ModelConfig.load(sibling_cfg)
            else:
                raise ValueError(
                    "Checkpoint does not contain 'model_config' and no model_config was provided."
                )
        elif isinstance(raw_cfg, ModelConfig):
            cfg = raw_cfg
        elif isinstance(raw_cfg, dict):
            cfg = ModelConfig.from_dict(raw_cfg)
        else:
            raise ValueError(f"Unsupported model_config type in checkpoint: {type(raw_cfg).__name__}")

    model = build_model(cfg)
    state_dict = payload.get("model_state_dict", payload.get("state_dict", payload))
    # Strip torch.compile '_orig_mod.' prefix if present
    cleaned_sd = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }
    model.load_state_dict(cleaned_sd, strict=True)
    model.to(target_device)
    model.eval()

    meta: Dict[str, Any] = {}
    for k in (
        "step",
        "tokens_seen",
        "elapsed_train_wall_sec",
        "elapsed_eval_wall_sec",
        "total_mechanism_overhead_sec",
        "last_train_loss",
        "last_dev_val_loss",
        "best_dev_val_loss",
        "time_to_target_loss_sec",
        "train_config",
        "mechanism_config",
        "hardware",
    ):
        if k in payload:
            meta[k] = payload[k]
    meta["model_config"] = cfg.to_dict()
    return model, cfg, meta


class _StandaloneByteTokenizer:
    """Zero-dependency UTF-8 byte fallback tokenizer (no coupling to genesis.training)."""

    vocab_size: int = 259
    bos_id: int = 256
    eos_id: int = 257
    pad_id: int = 258

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytes(i for i in ids if 0 <= i < 256)
        return raw.decode("utf-8", errors="replace")


_SHARD_HEADER_STRUCT = struct.Struct("<8sIIQI36x")
_SHARD_MAGIC = b"GENESIS1"


def _load_split_tokens_from_shards(
    data_dir: Union[str, Path],
    split: str,
    max_tokens_needed: Optional[int] = None,
) -> np.ndarray:
    """Independently read GENESIS1 `.bin` shards for `split` via manifest.json."""
    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = manifest.get("splits", {})
    if split not in splits:
        raise KeyError(f"Split {split!r} not found in {manifest_path}; available: {list(splits.keys())}")

    chunks: List[np.ndarray] = []
    collected = 0
    for rel in splits[split].get("shards", []):
        shard_path = root / rel
        with shard_path.open("rb") as fh:
            hdr = fh.read(_SHARD_HEADER_STRUCT.size)
            magic, _ver, dtype_code, num_tokens, _vocab = _SHARD_HEADER_STRUCT.unpack(hdr)
            if magic != _SHARD_MAGIC:
                raise ValueError(f"Invalid shard magic in {shard_path}: {magic!r}")
            dtype = np.uint16 if dtype_code == 1 else np.uint32
            to_read = int(num_tokens)
            if max_tokens_needed is not None:
                to_read = min(to_read, max(0, max_tokens_needed - collected))
            if to_read <= 0:
                break
            arr = np.fromfile(fh, dtype=dtype, count=to_read).astype(np.int64)
            chunks.append(arr)
            collected += int(arr.size)
            if max_tokens_needed is not None and collected >= max_tokens_needed:
                break
    if not chunks:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(chunks, axis=0)


def load_tokenizer_for_eval(
    tokenizer_path: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> Any:
    """Load BPETokenizer from explicit path or sibling checkpoint directory."""
    candidates: List[Path] = []
    if tokenizer_path is not None:
        candidates.append(Path(tokenizer_path))
    if checkpoint_path is not None:
        cp = Path(checkpoint_path).parent
        candidates.extend(
            [
                cp / "tokenizer.json",
                cp.parent / "tokenizer.json",
            ]
        )

    for cand in candidates:
        if cand.exists():
            return BPETokenizer.load(cand)

    if tokenizer_path is not None:
        raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")

    return _StandaloneByteTokenizer()


@torch.no_grad()
def evaluate_language_modeling(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    *,
    data_dir: Optional[Union[str, Path]] = None,
    eval_texts: Optional[Sequence[str]] = None,
    split: str = "dev_val",
    allow_locked_eval: bool = False,
    batch_size: int = 8,
    seq_len: Optional[int] = None,
    max_batches: int = 50,
) -> Dict[str, Any]:
    """Compute exact validation loss, perplexity, and tokenizer-agnostic bits-per-byte (BPB)."""
    if split == "locked_eval" and not allow_locked_eval:
        raise LockedEvalAccessError(
            "Accessing 'locked_eval' requires allow_locked_eval=True."
        )

    model.eval()
    max_ctx = _get_max_seq_len(model)
    eff_seq_len = min(seq_len or max_ctx, max_ctx)

    total_nll_nats = 0.0
    total_tokens = 0
    total_utf8_bytes = 0

    if data_dir is not None:
        needed = max_batches * batch_size * eff_seq_len + eff_seq_len + 1
        stream = _load_split_tokens_from_shards(data_dir, split, max_tokens_needed=needed)
        if stream.size >= 2:
            # Build deterministic non-overlapping evaluation windows
            win_len = min(eff_seq_len, int(stream.size) - 1)
            starts = list(range(0, int(stream.size) - win_len, win_len))
            batches_done = 0
            for idx in range(0, len(starts), batch_size):
                if batches_done >= max_batches:
                    break
                b_starts = starts[idx : idx + batch_size]
                buf = np.stack([stream[s : s + win_len + 1] for s in b_starts], axis=0)
                x = torch.from_numpy(buf[:, :-1].copy()).to(device, non_blocking=True)
                y = torch.from_numpy(buf[:, 1:].copy()).to(device, non_blocking=True)
                _, loss = _extract_logits_and_loss(model, x, targets=y)
                assert loss is not None
                n_tok = int((y != -100).sum().item())
                total_nll_nats += float(loss.detach().item()) * n_tok
                total_tokens += n_tok
                for row in y.detach().cpu().tolist():
                    valid_ids = [tid for tid in row if tid >= 0]
                    decoded = _decode_ids(tokenizer, valid_ids)
                    total_utf8_bytes += len(decoded.encode("utf-8"))
                batches_done += 1
    elif eval_texts is not None and len(eval_texts) > 0:
        eos_id = _get_eos_id(tokenizer)
        token_stream: List[int] = []
        for doc in eval_texts:
            ids = _encode_text(tokenizer, doc)
            token_stream.extend(ids)
            if eos_id is not None:
                token_stream.append(eos_id)
        if len(token_stream) >= 2:
            stride = eff_seq_len
            batches_done = 0
            for start in range(0, len(token_stream) - 1, stride):
                if batches_done >= max_batches:
                    break
                chunk = token_stream[start : start + eff_seq_len + 1]
                if len(chunk) < 2:
                    break
                x = torch.tensor([chunk[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([chunk[1:]], dtype=torch.long, device=device)
                _, loss = _extract_logits_and_loss(model, x, targets=y)
                assert loss is not None
                n_tok = int(y.numel())
                total_nll_nats += float(loss.detach().item()) * n_tok
                total_tokens += n_tok
                decoded = _decode_ids(tokenizer, chunk[1:])
                total_utf8_bytes += len(decoded.encode("utf-8"))
                batches_done += 1
    else:
        return {
            "val_loss": None,
            "perplexity": None,
            "bpb": None,
            "lm_eval_tokens": 0,
            "lm_eval_bytes": 0,
            "bytes_per_token": None,
        }

    if total_tokens == 0:
        return {
            "val_loss": None,
            "perplexity": None,
            "bpb": None,
            "lm_eval_tokens": 0,
            "lm_eval_bytes": 0,
            "bytes_per_token": None,
        }

    val_loss = total_nll_nats / total_tokens
    perplexity = math.exp(min(val_loss, 50.0))
    eff_bytes = max(1, total_utf8_bytes) if total_utf8_bytes > 0 else total_tokens
    bpb = (total_nll_nats / math.log(2.0)) / eff_bytes
    bytes_per_token = eff_bytes / total_tokens

    return {
        "val_loss": round(val_loss, 6),
        "perplexity": round(perplexity, 4),
        "bpb": round(bpb, 6),
        "lm_eval_tokens": total_tokens,
        "lm_eval_bytes": total_utf8_bytes,
        "bytes_per_token": round(bytes_per_token, 4),
    }


@torch.no_grad()
def score_choice_loglikelihood(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    choice: str,
    device: torch.device,
) -> Tuple[float, float, int]:
    """Compute exact conditional log-likelihood of ``choice`` given ``prompt``.

    Returns ``(total_logprob, length_norm_logprob, num_choice_tokens)``.
    """
    sep = "" if (not prompt or prompt[-1].isspace() or choice.startswith((" ", "\n"))) else " "
    prompt_ids = _encode_text(tokenizer, prompt)
    full_ids = _encode_text(tokenizer, prompt + sep + choice)

    # Identify exact choice span; if BPE merged boundary tokens, encode choice separately
    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        choice_start = len(prompt_ids)
    else:
        choice_ids = _encode_text(tokenizer, sep + choice)
        if not choice_ids:
            return -1e9, -1e9, 0
        full_ids = prompt_ids + choice_ids
        choice_start = len(prompt_ids)

    max_ctx = _get_max_seq_len(model)
    if len(full_ids) > max_ctx:
        overflow = len(full_ids) - max_ctx
        full_ids = full_ids[overflow:]
        choice_start = max(1, choice_start - overflow)

    if len(full_ids) < 2 or choice_start >= len(full_ids):
        return -1e9, -1e9, 0

    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
    logits, _ = _extract_logits_and_loss(model, inp, targets=None)
    log_probs = F.log_softmax(logits[0].float(), dim=-1)  # (T, V)

    # Target at position i predicts full_ids[i + 1]; choice starts at full_ids[choice_start]
    start_pos = max(0, choice_start - 1)
    choice_targets = tgt[0, start_pos:]
    choice_lp = log_probs[start_pos : start_pos + choice_targets.numel()]
    gathered = choice_lp.gather(1, choice_targets.unsqueeze(-1)).squeeze(-1)
    total_lp = float(gathered.sum().item())
    n_tok = int(choice_targets.numel())
    norm_lp = total_lp / max(1, n_tok)
    return total_lp, norm_lp, n_tok


@torch.no_grad()
def _generate_completion(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
) -> str:
    prompt_ids = _encode_text(tokenizer, prompt)
    max_ctx = _get_max_seq_len(model)
    max_prompt = max(1, max_ctx - max_new_tokens)
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[-max_prompt:]
    if not prompt_ids:
        prompt_ids = [getattr(tokenizer, "bos_id", 1)]

    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = _get_eos_id(tokenizer)

    if hasattr(model, "generate") and callable(model.generate):
        out_ids = model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            eos_token_id=eos_id,
            use_cache=True,
        )
        gen_ids = out_ids[0, inp.size(1) :].detach().cpu().tolist()
    else:
        # Generic greedy autoregressive fallback for arbitrary nn.Module
        cur = inp
        gen_ids = []
        for _ in range(max_new_tokens):
            ctx = cur[:, -max_ctx:]
            logits, _ = _extract_logits_and_loss(model, ctx, targets=None)
            next_tok = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            gen_ids.append(next_tok)
            if eos_id is not None and next_tok == eos_id:
                break
            cur = torch.cat([cur, torch.tensor([[next_tok]], dtype=torch.long, device=device)], dim=1)

    text = _decode_ids(tokenizer, gen_ids).strip()
    return text


@torch.no_grad()
def evaluate_procedural_suite(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    *,
    namespace: str = "dev",
    allow_locked: bool = False,
    categories: Optional[Sequence[str]] = None,
    tasks_per_category: int = 6,
    difficulties: Sequence[int] = (1, 2, 3),
    scoring_mode: str = "both",  # "both" | "loglikelihood" | "generation"
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    base_seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate a model on the procedural intelligence benchmark suite."""
    if scoring_mode not in {"both", "loglikelihood", "generation"}:
        raise ValueError(f"Unsupported scoring_mode: {scoring_mode!r}")

    tasks = generate_benchmark_suite(
        namespace=namespace,
        tasks_per_category=tasks_per_category,
        difficulties=difficulties,
        categories=categories,
        base_seed=base_seed,
        allow_locked=allow_locked,
    )

    model.eval()
    run_mc = scoring_mode in {"both", "loglikelihood"}
    run_gen = scoring_mode in {"both", "generation"}

    mc_correct_list: List[bool] = []
    mc_conf_list: List[float] = []
    mc_margins: List[float] = []
    mc_by_cat: Dict[str, List[bool]] = defaultdict(list)

    gen_results: List[VerificationResult] = []
    gen_by_cat: Dict[str, List[VerificationResult]] = defaultdict(list)

    for task in tasks:
        if run_mc and task.choices is not None and task.correct_choice_idx is not None:
            norm_lps: List[float] = []
            for ch in task.choices:
                _, norm_lp, _ = score_choice_loglikelihood(
                    model, tokenizer, task.prompt, ch, device
                )
                norm_lps.append(norm_lp)

            # Softmax over normalized choice log-probs for calibrated confidence
            max_lp = max(norm_lps)
            exps = [math.exp(max(-50.0, lp - max_lp)) for lp in norm_lps]
            denom = sum(exps) or 1.0
            probs = [e / denom for e in exps]

            pred_idx = max(range(len(norm_lps)), key=lambda i: norm_lps[i])
            is_correct = pred_idx == task.correct_choice_idx
            mc_correct_list.append(is_correct)
            mc_conf_list.append(probs[pred_idx])
            mc_by_cat[task.category].append(is_correct)

            correct_lp = norm_lps[task.correct_choice_idx]
            wrong_lps = [lp for i, lp in enumerate(norm_lps) if i != task.correct_choice_idx]
            if wrong_lps:
                mc_margins.append(correct_lp - max(wrong_lps))

        if run_gen:
            gen_cap = max_new_tokens
            if task.category == "language_generation":
                gen_cap = max(max_new_tokens, 64)
            pred_text = _generate_completion(
                model,
                tokenizer,
                task.prompt,
                device,
                max_new_tokens=gen_cap,
                temperature=temperature,
            )
            # For single-line short answers, trim trailing fabricated follow-up questions
            if task.category not in {"instruction_following", "language_generation"}:
                first_line = pred_text.splitlines()[0].strip() if pred_text else ""
                if first_line:
                    pred_text = first_line
            vres = verify_prediction(task, pred_text)
            gen_results.append(vres)
            gen_by_cat[task.category].append(vres)

    mc_acc = (
        round(sum(1 for ok in mc_correct_list if ok) / len(mc_correct_list), 4)
        if mc_correct_list
        else None
    )
    mc_mean_margin = (
        round(sum(mc_margins) / len(mc_margins), 4) if mc_margins else None
    )
    calibration = compute_calibration_metrics(mc_conf_list, mc_correct_list)

    gen_summary = summarize_verification_results(gen_results, tasks) if gen_results else None
    gen_acc = gen_summary["overall_accuracy"] if gen_summary is not None else None
    gen_score = gen_summary["overall_score"] if gen_summary is not None else None

    # Primary reasoning_accuracy: average of MC and Gen when both run (smooth early signal + exact verification)
    if mc_acc is not None and gen_acc is not None:
        reasoning_accuracy = round(0.5 * (mc_acc + gen_acc), 4)
    elif mc_acc is not None:
        reasoning_accuracy = mc_acc
    elif gen_acc is not None:
        reasoning_accuracy = gen_acc
    else:
        reasoning_accuracy = 0.0

    per_category: Dict[str, Dict[str, Any]] = {}
    all_cats = sorted(set(t.category for t in tasks))
    for cat in all_cats:
        c_mc = mc_by_cat.get(cat, [])
        c_gen = gen_by_cat.get(cat, [])
        per_category[cat] = {
            "count": max(len(c_mc), len(c_gen)),
            "mc_accuracy": round(sum(1 for ok in c_mc if ok) / len(c_mc), 4) if c_mc else None,
            "gen_accuracy": round(sum(1 for r in c_gen if r.passed) / len(c_gen), 4) if c_gen else None,
            "gen_mean_score": round(sum(r.score for r in c_gen) / len(c_gen), 4) if c_gen else None,
        }

    diagnostics: Dict[str, Any] = {}
    if gen_summary is not None:
        diagnostics = dict(gen_summary.get("diagnostics", {}))
    diagnostics["calibration"] = calibration

    return {
        "tasks": tasks,
        "reasoning_accuracy": reasoning_accuracy,
        "mc_accuracy": mc_acc,
        "mc_mean_margin": mc_mean_margin,
        "gen_accuracy": gen_acc,
        "gen_mean_score": gen_score,
        "calibration": calibration,
        "per_category": per_category,
        "diagnostics": diagnostics,
        "verification_results": gen_results,
    }


@torch.no_grad()
def benchmark_inference_speed(
    model: nn.Module,
    tokenizer: Any,
    device: torch.device,
    *,
    prompt: str = "The quick brown fox jumps over the lazy dog.",
    gen_tokens: int = 64,
    warmup_tokens: int = 8,
    trials: int = 2,
) -> float:
    """Measure real autoregressive inference throughput in tokens/sec."""
    model.eval()
    max_ctx = _get_max_seq_len(model)
    eff_gen = max(4, min(gen_tokens, max_ctx - 8))
    prompt_ids = _encode_text(tokenizer, prompt) or [1, 2, 3, 4]
    prompt_ids = prompt_ids[: max(1, max_ctx - eff_gen)]
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    # Warmup
    if hasattr(model, "generate") and callable(model.generate):
        _ = model.generate(inp, max_new_tokens=min(warmup_tokens, eff_gen), temperature=0.0, use_cache=True)
    else:
        _ = _extract_logits_and_loss(model, inp)

    _sync_cuda(device)
    total_generated = 0
    t0 = time.perf_counter()
    for _ in range(max(1, trials)):
        if hasattr(model, "generate") and callable(model.generate):
            out = model.generate(inp, max_new_tokens=eff_gen, temperature=0.0, use_cache=True)
            total_generated += max(1, int(out.size(1) - inp.size(1)))
        else:
            cur = inp
            for _step in range(eff_gen):
                logits, _ = _extract_logits_and_loss(model, cur[:, -max_ctx:])
                nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                cur = torch.cat([cur, nxt], dim=1)
            total_generated += eff_gen
    _sync_cuda(device)
    elapsed = max(1e-6, time.perf_counter() - t0)
    return round(total_generated / elapsed, 2)


class IndependentEvaluator:
    """High-level independent evaluator enforcing partition safeguards and audit logs."""

    def __init__(
        self,
        *,
        device: Optional[Union[str, torch.device]] = None,
        audit_log_path: Union[str, Path] = "experiments/locked_eval_audit.jsonl",
    ) -> None:
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.audit_log_path = Path(audit_log_path)

    def evaluate(
        self,
        *,
        checkpoint_path: Optional[Union[str, Path]] = None,
        model: Optional[nn.Module] = None,
        model_config: Optional[ModelConfig] = None,
        tokenizer: Optional[Any] = None,
        tokenizer_path: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        eval_texts: Optional[Sequence[str]] = None,
        eval_config: Optional[EvalConfig] = None,
        split: Optional[str] = None,
        allow_locked_eval: bool = False,
        categories: Optional[Sequence[str]] = None,
        tasks_per_category: Optional[int] = None,
        difficulties: Sequence[int] = (1, 2, 3),
        scoring_mode: str = "both",
        max_batches: Optional[int] = None,
        batch_size: Optional[int] = None,
        seq_len: Optional[int] = None,
        generation_max_new_tokens: Optional[int] = None,
        benchmark_speed_tokens: int = 48,
        training_texts_for_contamination: Optional[Sequence[str]] = None,
        audit_reason: str = "",
    ) -> EvaluationReport:
        """Run a full independent evaluation on ``dev_val`` or audited ``locked_eval``."""
        eff_split = split or (eval_config.split if eval_config is not None else "dev_val")
        eff_allow_locked = allow_locked_eval or (
            eval_config.allow_locked_eval if eval_config is not None else False
        )
        if eff_split not in {"dev_val", "locked_eval"}:
            raise ValueError(f"split must be 'dev_val' or 'locked_eval', got {eff_split!r}")
        if eff_split == "locked_eval" and not eff_allow_locked:
            raise LockedEvalAccessError(
                "Evaluation on 'locked_eval' is blocked unless allow_locked_eval=True is explicitly set."
            )

        proc_ns = "locked" if eff_split == "locked_eval" else "dev"
        t_start = time.perf_counter()
        _reset_peak_vram(self.device)

        ckpt_meta: Dict[str, Any] = {}
        if model is None:
            if checkpoint_path is None:
                raise ValueError("Provide either 'checkpoint_path' or an in-memory 'model'.")
            model, _, ckpt_meta = load_checkpoint_for_eval(
                checkpoint_path, model_config=model_config, device=self.device
            )
        else:
            model = model.to(self.device)
            model.eval()

        if tokenizer is None:
            tokenizer = load_tokenizer_for_eval(
                tokenizer_path=tokenizer_path, checkpoint_path=checkpoint_path
            )

        param_counts = count_parameters(model)

        eff_batch_size = batch_size or (eval_config.batch_size if eval_config is not None else 8)
        eff_max_batches = max_batches if max_batches is not None else (
            eval_config.max_batches if eval_config is not None else 50
        )
        eff_seq_len = seq_len or (eval_config.seq_len if eval_config is not None else None)
        eff_tasks_per_cat = tasks_per_category if tasks_per_category is not None else (
            eval_config.tasks_per_category if eval_config is not None else 6
        )
        eff_gen_tokens = generation_max_new_tokens if generation_max_new_tokens is not None else (
            eval_config.generation_max_new_tokens if eval_config is not None else 32
        )
        eff_seed = eval_config.seed if eval_config is not None else 0

        if categories is not None:
            eff_cats: Optional[Sequence[str]] = resolve_categories(categories)
        elif eval_config is not None and eval_config.procedural_tasks:
            eff_cats = resolve_categories(eval_config.procedural_tasks)
        else:
            eff_cats = ALL_CATEGORIES

        lm_metrics = evaluate_language_modeling(
            model,
            tokenizer,
            self.device,
            data_dir=data_dir,
            eval_texts=eval_texts,
            split=eff_split,
            allow_locked_eval=eff_allow_locked,
            batch_size=eff_batch_size,
            seq_len=eff_seq_len,
            max_batches=eff_max_batches,
        )

        proc = evaluate_procedural_suite(
            model,
            tokenizer,
            self.device,
            namespace=proc_ns,
            allow_locked=(proc_ns == "locked" and eff_allow_locked),
            categories=eff_cats,
            tasks_per_category=eff_tasks_per_cat,
            difficulties=difficulties,
            scoring_mode=scoring_mode,
            max_new_tokens=eff_gen_tokens,
            temperature=(eval_config.generation_temperature if eval_config is not None else 0.0),
            base_seed=eff_seed,
        )

        contamination = None
        if training_texts_for_contamination is not None:
            contamination = check_benchmark_contamination(
                proc["tasks"], training_texts_for_contamination
            )

        inf_tps = benchmark_inference_speed(
            model,
            tokenizer,
            self.device,
            gen_tokens=benchmark_speed_tokens,
        )
        peak_vram = _peak_vram_mb(self.device)
        eval_wall = round(time.perf_counter() - t_start, 4)
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        git_commit = detect_git_commit()

        report = EvaluationReport(
            timestamp_utc=now_utc,
            benchmark_version=BENCHMARK_VERSION,
            split=eff_split,
            procedural_namespace=proc_ns,
            checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
            device=str(self.device),
            gpu_model=_gpu_model_name(self.device),
            git_commit=git_commit,
            param_counts=param_counts,
            val_loss=lm_metrics["val_loss"],
            perplexity=lm_metrics["perplexity"],
            bpb=lm_metrics["bpb"],
            lm_eval_tokens=int(lm_metrics["lm_eval_tokens"]),
            lm_eval_bytes=int(lm_metrics["lm_eval_bytes"]),
            bytes_per_token=lm_metrics["bytes_per_token"],
            reasoning_accuracy=float(proc["reasoning_accuracy"]),
            mc_accuracy=proc["mc_accuracy"],
            mc_mean_margin=proc["mc_mean_margin"],
            gen_accuracy=proc["gen_accuracy"],
            gen_mean_score=proc["gen_mean_score"],
            calibration=proc["calibration"],
            per_category=proc["per_category"],
            diagnostics=proc["diagnostics"],
            inference_tps=inf_tps,
            peak_vram_mb=peak_vram,
            eval_wall_sec=eval_wall,
            checkpoint_metadata=ckpt_meta,
            contamination=contamination,
        )

        if eff_split == "locked_eval":
            _append_locked_eval_audit(
                self.audit_log_path,
                {
                    "timestamp_utc": now_utc,
                    "split": eff_split,
                    "procedural_namespace": proc_ns,
                    "checkpoint_path": report.checkpoint_path,
                    "git_commit": git_commit,
                    "gpu_model": report.gpu_model,
                    "param_count": param_counts.get("total", 0),
                    "val_loss": report.val_loss,
                    "bpb": report.bpb,
                    "reasoning_accuracy": report.reasoning_accuracy,
                    "audit_reason": audit_reason or "explicit_locked_eval",
                },
            )

        return report


def build_ledger_entry_from_eval(
    report: EvaluationReport,
    *,
    model_version: Optional[str] = None,
    mechanism_version: Optional[str] = None,
    dataset_version: str = "unknown",
    seed: Optional[int] = None,
    train_duration_sec: Optional[float] = None,
    train_tokens: Optional[int] = None,
    train_loss: Optional[float] = None,
    peak_vram_mb: Optional[float] = None,
    time_to_target_quality_sec: Optional[float] = None,
    status: str = "baseline",
    notes: str = "",
) -> LedgerEntry:
    """Create a genuine LedgerEntry from an EvaluationReport and checkpoint metadata."""
    meta = report.checkpoint_metadata or {}
    m_cfg = meta.get("model_config") or {}
    t_cfg = meta.get("train_config") or {}
    mech_cfg = meta.get("mechanism_config") or {}
    hw = meta.get("hardware") or {}

    resolved_model = model_version or f"{m_cfg.get('arch', 'model')}:{m_cfg.get('preset') or 'custom'}"
    if mechanism_version is not None:
        resolved_mech = mechanism_version
    else:
        opt = t_cfg.get("optimizer", "adamw")
        mname = mech_cfg.get("name", "none") if mech_cfg.get("enabled") else "none"
        resolved_mech = f"{opt}+{mname}" if mname != "none" else opt

    resolved_seed = seed if seed is not None else int(t_cfg.get("seed", 0))
    resolved_dur = (
        float(train_duration_sec)
        if train_duration_sec is not None
        else float(meta.get("elapsed_train_wall_sec", 0.0))
    )
    resolved_tokens = (
        int(train_tokens)
        if train_tokens is not None
        else int(meta.get("tokens_seen", 0))
    )
    tps = round(resolved_tokens / max(resolved_dur, 1e-6), 2) if resolved_tokens > 0 else 0.0
    resolved_train_loss = (
        float(train_loss)
        if train_loss is not None
        else float(meta.get("last_train_loss") or 0.0)
    )
    resolved_val_loss = (
        float(report.val_loss)
        if report.val_loss is not None
        else float(meta.get("last_dev_val_loss") or 0.0)
    )
    resolved_ppl = (
        float(report.perplexity)
        if report.perplexity is not None
        else round(math.exp(min(resolved_val_loss, 50.0)), 4)
    )
    resolved_bpb = (
        float(report.bpb)
        if report.bpb is not None
        else round(resolved_val_loss / math.log(2.0), 6)
    )
    resolved_gpu = str(hw.get("device_name") or report.gpu_model)
    resolved_vram = (
        float(peak_vram_mb)
        if peak_vram_mb is not None
        else float(report.peak_vram_mb)
    )
    resolved_tttq = (
        time_to_target_quality_sec
        if time_to_target_quality_sec is not None
        else meta.get("time_to_target_loss_sec")
    )
    cost = estimate_compute_cost(resolved_gpu, resolved_dur)

    return LedgerEntry(
        model_version=resolved_model,
        mechanism_version=resolved_mech,
        git_commit=report.git_commit,
        gpu_model=resolved_gpu,
        param_count=int(report.param_counts.get("total", 0)),
        dataset_version=dataset_version or str(t_cfg.get("dataset", "unknown")),
        seed=resolved_seed,
        train_duration_sec=round(resolved_dur, 4),
        train_tokens=resolved_tokens,
        tokens_per_sec=tps,
        train_loss=round(resolved_train_loss, 6),
        val_loss=round(resolved_val_loss, 6),
        perplexity=round(resolved_ppl, 4),
        bpb=round(resolved_bpb, 6),
        reasoning_accuracy=round(report.reasoning_accuracy, 4),
        peak_vram_mb=round(resolved_vram, 2),
        est_compute_cost=cost,
        inference_tps=round(report.inference_tps, 2),
        time_to_target_quality_sec=float(resolved_tttq) if resolved_tttq is not None else None,
        status=status,
        notes=notes,
        extra={
            "eval_split": report.split,
            "mc_accuracy": report.mc_accuracy,
            "gen_accuracy": report.gen_accuracy,
            "calibration_ece": report.calibration.get("ece"),
            "checkpoint_path": report.checkpoint_path,
        },
    )
