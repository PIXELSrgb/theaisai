"""Immutable append-only experiment ledger and statistical comparison engine.

Records every genuine Project GENESIS experiment into an append-only JSONL file
(default: ``experiments/ledger.jsonl``) with SHA-256 hash-chain tamper detection
and provides statistically rigorous multi-seed comparisons across all five
controlled evaluation axes:
  1. Quality at equal wall-clock time
  2. Quality at equal token count
  3. Wall-clock time to equal target quality (speedup ratio vs best baseline)
  4. Quality at equal estimated compute cost
  5. Peak VRAM at comparable quality

Integrity rule: this module NEVER fabricates or injects mock entries.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    from scipy import stats as _scipy_stats  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    _scipy_stats = None


VALID_STATUSES: Tuple[str, ...] = (
    "baseline",
    "accepted",
    "rejected",
    "ablation",
    "smoke",
)

REQUIRED_LEDGER_FIELDS: Tuple[str, ...] = (
    "model_version",
    "mechanism_version",
    "git_commit",
    "gpu_model",
    "param_count",
    "dataset_version",
    "seed",
    "train_duration_sec",
    "train_tokens",
    "tokens_per_sec",
    "train_loss",
    "val_loss",
    "perplexity",
    "bpb",
    "reasoning_accuracy",
    "peak_vram_mb",
    "est_compute_cost",
    "inference_tps",
    "time_to_target_quality_sec",
    "status",
    "notes",
)

# Transparent reference hourly GPU pricing (USD/hr) for reproducible cost estimates.
GPU_HOURLY_USD_RATES: Dict[str, float] = {
    "a100": 1.30,
    "h100": 2.50,
    "l4": 0.45,
    "v100": 0.60,
    "t4": 0.20,
    "rx 9070 xt": 0.05,  # local electricity amortized
    "cpu": 0.02,
}


class LedgerIntegrityError(RuntimeError):
    """Raised when the append-only ledger fails schema or hash-chain verification."""


def detect_git_commit(cwd: Optional[str | Path] = None) -> str:
    """Return short HEAD commit hash if inside a git repo, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def estimate_compute_cost(gpu_model: str, duration_sec: float) -> float:
    """Estimate USD compute cost transparently from GPU model and wall-clock duration."""
    if duration_sec <= 0:
        return 0.0
    name = (gpu_model or "cpu").lower()
    rate = GPU_HOURLY_USD_RATES["cpu"]
    for key, r in GPU_HOURLY_USD_RATES.items():
        if key in name:
            rate = r
            break
    return round((duration_sec / 3600.0) * rate, 6)


def _canonical_json(data: Dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _compute_entry_hash(payload: Dict[str, Any], prev_hash: str) -> str:
    body = {k: v for k, v in payload.items() if k not in {"entry_hash", "prev_hash"}}
    raw = f"{prev_hash}|{_canonical_json(body)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class LedgerEntry:
    """Single immutable experiment record in ``experiments/ledger.jsonl``."""

    model_version: str
    mechanism_version: str
    git_commit: str
    gpu_model: str
    param_count: int
    dataset_version: str
    seed: int
    train_duration_sec: float
    train_tokens: int
    tokens_per_sec: float
    train_loss: float
    val_loss: float
    perplexity: float
    bpb: float
    reasoning_accuracy: float
    peak_vram_mb: float
    est_compute_cost: float
    inference_tps: float
    time_to_target_quality_sec: Optional[float]
    status: str
    notes: str = ""
    experiment_id: str = ""
    timestamp_utc: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
    prev_hash: str = ""
    entry_hash: str = ""

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status {self.status!r}; must be one of {VALID_STATUSES}."
            )
        if self.param_count < 0 or self.train_tokens < 0:
            raise ValueError("param_count and train_tokens must be non-negative.")
        if self.train_duration_sec < 0 or self.peak_vram_mb < 0 or self.est_compute_cost < 0:
            raise ValueError("train_duration_sec, peak_vram_mb, and est_compute_cost must be >= 0.")
        if not self.timestamp_utc:
            self.timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if not self.git_commit:
            self.git_commit = detect_git_commit()
        if not self.experiment_id:
            tag = hashlib.sha256(
                f"{self.timestamp_utc}:{self.model_version}:{self.mechanism_version}:{self.seed}:{self.val_loss}".encode()
            ).hexdigest()[:10]
            self.experiment_id = f"exp_{tag}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LedgerEntry":
        missing = [f for f in REQUIRED_LEDGER_FIELDS if f not in data]
        if missing:
            raise LedgerIntegrityError(f"Ledger entry missing required fields: {missing}")
        known = {
            *REQUIRED_LEDGER_FIELDS,
            "experiment_id",
            "timestamp_utc",
            "extra",
            "prev_hash",
            "entry_hash",
        }
        kwargs = {k: data[k] for k in known if k in data}
        return cls(**kwargs)


class ExperimentLedger:
    """Append-only, hash-chained experiment ledger stored as JSONL."""

    GENESIS_HASH = "0" * 64

    def __init__(self, path: str | Path = "experiments/ledger.jsonl") -> None:
        self.path = Path(path)

    def _read_raw_lines(self) -> List[Tuple[int, str]]:
        if not self.path.exists():
            return []
        lines: List[Tuple[int, str]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh, start=1):
                stripped = line.strip()
                if stripped:
                    lines.append((idx, stripped))
        return lines

    def _last_hash(self) -> str:
        raw = self._read_raw_lines()
        if not raw:
            return self.GENESIS_HASH
        _, last_line = raw[-1]
        data = json.loads(last_line)
        return str(data.get("entry_hash", "")) or _compute_entry_hash(
            data, str(data.get("prev_hash", self.GENESIS_HASH))
        )

    def append(self, entry: LedgerEntry) -> LedgerEntry:
        """Validate and append a single entry atomically to the end of the ledger."""
        if not isinstance(entry, LedgerEntry):
            raise TypeError(f"Expected LedgerEntry, got {type(entry).__name__}")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        prev_hash = self._last_hash()
        payload = entry.to_dict()
        payload["prev_hash"] = prev_hash
        payload["entry_hash"] = _compute_entry_hash(payload, prev_hash)

        entry.prev_hash = prev_hash
        entry.entry_hash = payload["entry_hash"]

        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        return entry

    def load_all(self, verify: bool = False) -> List[LedgerEntry]:
        """Load all entries in append order. Optionally verify hash-chain integrity."""
        if verify:
            ok, errors = self.verify_integrity()
            if not ok:
                raise LedgerIntegrityError("; ".join(errors))
        entries: List[LedgerEntry] = []
        for lineno, raw in self._read_raw_lines():
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise LedgerIntegrityError(f"Corrupt JSON at line {lineno}: {exc}") from exc
            entries.append(LedgerEntry.from_dict(data))
        return entries

    def verify_integrity(self) -> Tuple[bool, List[str]]:
        """Verify JSON validity, required schema fields, and SHA-256 hash chain."""
        errors: List[str] = []
        expected_prev = self.GENESIS_HASH
        for lineno, raw in self._read_raw_lines():
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {lineno}: invalid JSON ({exc})")
                continue
            if not isinstance(data, dict):
                errors.append(f"Line {lineno}: expected JSON object")
                continue
            missing = [f for f in REQUIRED_LEDGER_FIELDS if f not in data]
            if missing:
                errors.append(f"Line {lineno}: missing fields {missing}")
                continue
            if data.get("status") not in VALID_STATUSES:
                errors.append(f"Line {lineno}: invalid status {data.get('status')!r}")
            prev_hash = str(data.get("prev_hash", ""))
            entry_hash = str(data.get("entry_hash", ""))
            if prev_hash != expected_prev:
                errors.append(
                    f"Line {lineno}: prev_hash mismatch (expected {expected_prev[:12]}, got {prev_hash[:12]})"
                )
            recomputed = _compute_entry_hash(data, prev_hash)
            if entry_hash != recomputed:
                errors.append(
                    f"Line {lineno}: entry_hash mismatch (tampering detected: expected {recomputed[:12]}, got {entry_hash[:12]})"
                )
            expected_prev = entry_hash or recomputed
        return len(errors) == 0, errors

    def filter_entries(
        self,
        *,
        status: Optional[Sequence[str]] = None,
        model_version: Optional[str] = None,
        mechanism_version: Optional[str] = None,
        dataset_version: Optional[str] = None,
        gpu_model: Optional[str] = None,
        exclude_smoke: bool = False,
    ) -> List[LedgerEntry]:
        """Filter ledger entries by metadata criteria."""
        entries = self.load_all()
        out: List[LedgerEntry] = []
        for e in entries:
            if exclude_smoke and e.status == "smoke":
                continue
            if status is not None and e.status not in status:
                continue
            if model_version is not None and e.model_version != model_version:
                continue
            if mechanism_version is not None and e.mechanism_version != mechanism_version:
                continue
            if dataset_version is not None and e.dataset_version != dataset_version:
                continue
            if gpu_model is not None and gpu_model.lower() not in e.gpu_model.lower():
                continue
            out.append(e)
        return out


# ---------------------------------------------------------------------------
# Statistical Comparison Engine (Pure-Python + Optional SciPy Acceleration)
# ---------------------------------------------------------------------------

# Two-sided 95% Student-t critical values for df = 1..30
_T_CRIT_95: Dict[int, float] = {
    1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
    6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
    11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
    16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860,
    21: 2.0796, 22: 2.0739, 23: 2.0687, 24: 2.0639, 25: 2.0595,
    26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423,
}


def _t_critical_95(df: float) -> float:
    if df <= 0:
        return float("nan")
    if _scipy_stats is not None:
        return float(_scipy_stats.t.ppf(0.975, df))
    idf = max(1, int(round(df)))
    if idf in _T_CRIT_95:
        return _T_CRIT_95[idf]
    # Cornish-Fisher approximation for large df
    z = 1.959963984540054
    return z + (z**3 + z) / (4.0 * df) + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df**2)


def _student_t_two_sided_pvalue(t_stat: float, df: float) -> float:
    if math.isnan(t_stat) or math.isnan(df) or df <= 0:
        return 1.0
    if _scipy_stats is not None:
        return float(2.0 * _scipy_stats.t.sf(abs(t_stat), df))
    # Accurate pure-Python fallback using numerical Simpson integration of Student-t PDF
    # or exact closed-form for df=1,2 and normal tail for df>=120.
    x = abs(t_stat)
    if df >= 120:
        return math.erfc(x / math.sqrt(2.0))
    # Regularized incomplete beta I_{df/(df+x^2)}(df/2, 1/2) via Lentz continued fraction
    z = df / (df + x * x)
    return min(1.0, max(0.0, _regularized_incomplete_beta(df / 2.0, 0.5, z)))


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta I_x(a, b) via Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def summarize_samples(values: Sequence[float]) -> Dict[str, Any]:
    """Compute multi-seed mean, sample std, median, min/max, and 95% CI."""
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    n = len(clean)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "sem": None,
            "median": None,
            "min": None,
            "max": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    mean = sum(clean) / n
    s_sorted = sorted(clean)
    mid = n // 2
    median = s_sorted[mid] if n % 2 == 1 else 0.5 * (s_sorted[mid - 1] + s_sorted[mid])

    if n == 1:
        return {
            "n": 1,
            "mean": round(mean, 6),
            "std": 0.0,
            "sem": 0.0,
            "median": round(median, 6),
            "min": round(s_sorted[0], 6),
            "max": round(s_sorted[-1], 6),
            "ci95_low": round(mean, 6),
            "ci95_high": round(mean, 6),
        }

    var = sum((x - mean) ** 2 for x in clean) / (n - 1)
    std = math.sqrt(var)
    sem = std / math.sqrt(n)
    margin = _t_critical_95(n - 1) * sem
    return {
        "n": n,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "sem": round(sem, 6),
        "median": round(median, 6),
        "min": round(s_sorted[0], 6),
        "max": round(s_sorted[-1], 6),
        "ci95_low": round(mean - margin, 6),
        "ci95_high": round(mean + margin, 6),
    }


def welch_t_test(sample_a: Sequence[float], sample_b: Sequence[float]) -> Dict[str, Any]:
    """Two-sided Welch's t-test comparing sample_b minus sample_a."""
    a = [float(x) for x in sample_a if x is not None and not math.isnan(float(x))]
    b = [float(x) for x in sample_b if x is not None and not math.isnan(float(x))]
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return {
            "n_a": n_a,
            "n_b": n_b,
            "mean_diff": None,
            "t_stat": None,
            "df": None,
            "p_value": None,
            "cohens_d": None,
            "ci95_diff": None,
            "significant_p05": False,
        }

    mean_a = sum(a) / n_a
    mean_b = sum(b) / n_b
    diff = mean_b - mean_a

    if n_a < 2 or n_b < 2:
        return {
            "n_a": n_a,
            "n_b": n_b,
            "mean_diff": round(diff, 6),
            "t_stat": None,
            "df": None,
            "p_value": None,
            "cohens_d": None,
            "ci95_diff": None,
            "significant_p05": False,
        }

    var_a = sum((x - mean_a) ** 2 for x in a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / (n_b - 1)
    se2 = var_a / n_a + var_b / n_b
    pooled_sd = math.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    cohens_d = (diff / pooled_sd) if pooled_sd > 1e-15 else 0.0

    if se2 <= 1e-30:
        p_val = 1.0 if abs(diff) <= 1e-15 else 0.0
        return {
            "n_a": n_a,
            "n_b": n_b,
            "mean_diff": round(diff, 6),
            "t_stat": 0.0 if abs(diff) <= 1e-15 else math.copysign(float("inf"), diff),
            "df": float(n_a + n_b - 2),
            "p_value": p_val,
            "cohens_d": round(cohens_d, 6),
            "ci95_diff": [round(diff, 6), round(diff, 6)],
            "significant_p05": p_val < 0.05,
        }

    se = math.sqrt(se2)
    t_stat = diff / se
    denom = ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
    df = (se2 ** 2) / denom if denom > 0 else float(n_a + n_b - 2)
    p_val = _student_t_two_sided_pvalue(t_stat, df)
    margin = _t_critical_95(df) * se

    return {
        "n_a": n_a,
        "n_b": n_b,
        "mean_diff": round(diff, 6),
        "t_stat": round(t_stat, 6),
        "df": round(df, 4),
        "p_value": round(p_val, 6),
        "cohens_d": round(cohens_d, 6),
        "ci95_diff": [round(diff - margin, 6), round(diff + margin, 6)],
        "significant_p05": p_val < 0.05,
    }


def bootstrap_p_value(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Optional[float]:
    """Two-sided bootstrap test for equality of means (shift-centered null)."""
    a = [float(x) for x in sample_a if x is not None and not math.isnan(float(x))]
    b = [float(x) for x in sample_b if x is not None and not math.isnan(float(x))]
    if len(a) < 2 or len(b) < 2:
        return None

    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    obs_diff = abs(mean_b - mean_a)
    combined_mean = (sum(a) + sum(b)) / (len(a) + len(b))

    # Shift both samples to share the null mean
    a_null = [x - mean_a + combined_mean for x in a]
    b_null = [x - mean_b + combined_mean for x in b]

    rng = random.Random(seed)
    n_a, n_b = len(a_null), len(b_null)
    extreme = 0
    for _ in range(n_resamples):
        ba = sum(a_null[rng.randrange(n_a)] for _ in range(n_a)) / n_a
        bb = sum(b_null[rng.randrange(n_b)] for _ in range(n_b)) / n_b
        if abs(bb - ba) >= obs_diff - 1e-12:
            extreme += 1
    return round((extreme + 1) / (n_resamples + 1), 6)


def _metric_value(entry: LedgerEntry, metric: str) -> Optional[float]:
    val = getattr(entry, metric, None)
    if val is None:
        return None
    return float(val)


def _group_key(entry: LedgerEntry) -> str:
    return f"{entry.model_version} | {entry.mechanism_version}"


def compare_groups(
    baseline_entries: Sequence[LedgerEntry],
    candidate_entries: Sequence[LedgerEntry],
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    metrics: Sequence[str] = (
        "val_loss",
        "bpb",
        "perplexity",
        "reasoning_accuracy",
        "train_duration_sec",
        "tokens_per_sec",
        "peak_vram_mb",
        "est_compute_cost",
        "inference_tps",
        "time_to_target_quality_sec",
    ),
    bootstrap_resamples: int = 2000,
) -> Dict[str, Any]:
    """Full multi-seed statistical comparison between baseline and candidate groups."""
    lower_is_better = {
        "val_loss",
        "train_loss",
        "bpb",
        "perplexity",
        "train_duration_sec",
        "peak_vram_mb",
        "est_compute_cost",
        "time_to_target_quality_sec",
    }

    report: Dict[str, Any] = {
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "baseline_n": len(baseline_entries),
        "candidate_n": len(candidate_entries),
        "metrics": {},
    }

    for m in metrics:
        b_vals = [v for e in baseline_entries if (v := _metric_value(e, m)) is not None]
        c_vals = [v for e in candidate_entries if (v := _metric_value(e, m)) is not None]
        b_stats = summarize_samples(b_vals)
        c_stats = summarize_samples(c_vals)
        welch = welch_t_test(b_vals, c_vals)
        boot_p = bootstrap_p_value(b_vals, c_vals, n_resamples=bootstrap_resamples)

        rel_change_pct: Optional[float] = None
        speedup_ratio: Optional[float] = None
        improved: Optional[bool] = None
        if b_stats["mean"] is not None and c_stats["mean"] is not None:
            bm, cm = float(b_stats["mean"]), float(c_stats["mean"])
            if abs(bm) > 1e-12:
                rel_change_pct = round(((cm - bm) / abs(bm)) * 100.0, 3)
            if m in lower_is_better:
                improved = cm < bm
                if cm > 1e-12:
                    speedup_ratio = round(bm / cm, 4)
            else:
                improved = cm > bm
                if bm > 1e-12:
                    speedup_ratio = round(cm / bm, 4)

        report["metrics"][m] = {
            "direction": "lower_is_better" if m in lower_is_better else "higher_is_better",
            "baseline": b_stats,
            "candidate": c_stats,
            "mean_diff": welch["mean_diff"],
            "rel_change_pct": rel_change_pct,
            "speedup_ratio": speedup_ratio,
            "improved": improved,
            "welch_t_test": welch,
            "bootstrap_p_value": boot_p,
        }

    return report


def _cluster_by_budget(
    entries: Sequence[LedgerEntry],
    budget_fn: Callable[[LedgerEntry], float],
    tolerance_ratio: float,
) -> List[Tuple[float, List[LedgerEntry]]]:
    """Group runs whose budget metric falls within +/- tolerance_ratio of a cluster anchor."""
    valid = sorted(
        [(budget_fn(e), e) for e in entries if budget_fn(e) > 0],
        key=lambda x: x[0],
    )
    clusters: List[Tuple[float, List[LedgerEntry]]] = []
    for val, entry in valid:
        placed = False
        for idx, (anchor, members) in enumerate(clusters):
            if abs(val - anchor) / max(anchor, 1e-9) <= tolerance_ratio:
                members.append(entry)
                new_anchor = sum(budget_fn(m) for m in members) / len(members)
                clusters[idx] = (new_anchor, members)
                placed = True
                break
        if not placed:
            clusters.append((val, [entry]))
    return clusters


def compare_at_equal_wall_clock(
    entries: Sequence[LedgerEntry],
    tolerance_ratio: float = 0.10,
    quality_metric: str = "val_loss",
) -> List[Dict[str, Any]]:
    """Compare quality across model/mechanism groups within matched wall-clock budgets."""
    clusters = _cluster_by_budget(entries, lambda e: e.train_duration_sec, tolerance_ratio)
    buckets: List[Dict[str, Any]] = []
    for anchor_sec, members in clusters:
        by_group: Dict[str, List[LedgerEntry]] = defaultdict(list)
        for m in members:
            by_group[_group_key(m)].append(m)
        ranked = []
        for gname, gentries in by_group.items():
            q_stats = summarize_samples([getattr(e, quality_metric) for e in gentries])
            t_stats = summarize_samples([e.train_duration_sec for e in gentries])
            ranked.append(
                {
                    "group": gname,
                    "n": len(gentries),
                    "quality_metric": quality_metric,
                    "quality": q_stats,
                    "wall_clock_sec": t_stats,
                }
            )
        reverse = quality_metric in {"reasoning_accuracy", "tokens_per_sec", "inference_tps"}
        ranked.sort(
            key=lambda x: (
                x["quality"]["mean"] is None,
                -(x["quality"]["mean"] or 0.0) if reverse else (x["quality"]["mean"] or 0.0),
            )
        )
        buckets.append(
            {
                "wall_clock_bucket_sec": round(anchor_sec, 2),
                "tolerance_ratio": tolerance_ratio,
                "groups": ranked,
            }
        )
    return buckets


def compare_at_equal_tokens(
    entries: Sequence[LedgerEntry],
    tolerance_ratio: float = 0.05,
    quality_metric: str = "val_loss",
) -> List[Dict[str, Any]]:
    """Compare quality across model/mechanism groups at equal token counts."""
    clusters = _cluster_by_budget(entries, lambda e: float(e.train_tokens), tolerance_ratio)
    buckets: List[Dict[str, Any]] = []
    for anchor_toks, members in clusters:
        by_group: Dict[str, List[LedgerEntry]] = defaultdict(list)
        for m in members:
            by_group[_group_key(m)].append(m)
        ranked = []
        for gname, gentries in by_group.items():
            ranked.append(
                {
                    "group": gname,
                    "n": len(gentries),
                    "quality_metric": quality_metric,
                    "quality": summarize_samples([getattr(e, quality_metric) for e in gentries]),
                    "train_tokens": summarize_samples([float(e.train_tokens) for e in gentries]),
                }
            )
        reverse = quality_metric in {"reasoning_accuracy", "tokens_per_sec", "inference_tps"}
        ranked.sort(
            key=lambda x: (
                x["quality"]["mean"] is None,
                -(x["quality"]["mean"] or 0.0) if reverse else (x["quality"]["mean"] or 0.0),
            )
        )
        buckets.append(
            {
                "token_bucket": int(round(anchor_toks)),
                "tolerance_ratio": tolerance_ratio,
                "groups": ranked,
            }
        )
    return buckets


def compare_time_to_target_quality(
    entries: Sequence[LedgerEntry],
    baseline_statuses: Sequence[str] = ("baseline",),
) -> Dict[str, Any]:
    """Compare wall-clock time to target quality and compute speedup ratio vs best baseline."""
    reached = [e for e in entries if e.time_to_target_quality_sec is not None and e.time_to_target_quality_sec > 0]
    by_group: Dict[str, List[LedgerEntry]] = defaultdict(list)
    for e in reached:
        by_group[_group_key(e)].append(e)

    group_summaries: List[Dict[str, Any]] = []
    best_baseline_group: Optional[str] = None
    best_baseline_mean: Optional[float] = None

    for gname, gentries in by_group.items():
        times = [float(e.time_to_target_quality_sec) for e in gentries if e.time_to_target_quality_sec is not None]
        stats = summarize_samples(times)
        is_baseline = any(e.status in baseline_statuses for e in gentries)
        if is_baseline and stats["mean"] is not None:
            if best_baseline_mean is None or stats["mean"] < best_baseline_mean:
                best_baseline_mean = float(stats["mean"])
                best_baseline_group = gname
        group_summaries.append(
            {
                "group": gname,
                "is_baseline": is_baseline,
                "n": len(times),
                "time_to_target_sec": stats,
                "raw_times": times,
            }
        )

    best_baseline_times: List[float] = []
    for gs in group_summaries:
        if gs["group"] == best_baseline_group:
            best_baseline_times = gs["raw_times"]
            break

    for gs in group_summaries:
        mean_t = gs["time_to_target_sec"]["mean"]
        if best_baseline_mean is not None and mean_t is not None and mean_t > 0:
            gs["speedup_vs_best_baseline"] = round(best_baseline_mean / mean_t, 4)
            gs["welch_vs_best_baseline"] = welch_t_test(best_baseline_times, gs["raw_times"])
            gs["bootstrap_p_vs_best_baseline"] = bootstrap_p_value(
                best_baseline_times, gs["raw_times"]
            )
        else:
            gs["speedup_vs_best_baseline"] = None
            gs["welch_vs_best_baseline"] = None
            gs["bootstrap_p_vs_best_baseline"] = None
        del gs["raw_times"]

    group_summaries.sort(
        key=lambda x: (
            x["time_to_target_sec"]["mean"] is None,
            x["time_to_target_sec"]["mean"] or float("inf"),
        )
    )
    return {
        "best_baseline_group": best_baseline_group,
        "best_baseline_mean_sec": best_baseline_mean,
        "groups": group_summaries,
    }


def compare_at_equal_compute_cost(
    entries: Sequence[LedgerEntry],
    tolerance_ratio: float = 0.15,
    quality_metric: str = "val_loss",
) -> List[Dict[str, Any]]:
    """Compare quality at matched estimated compute cost."""
    clusters = _cluster_by_budget(entries, lambda e: e.est_compute_cost, tolerance_ratio)
    buckets: List[Dict[str, Any]] = []
    for anchor_cost, members in clusters:
        by_group: Dict[str, List[LedgerEntry]] = defaultdict(list)
        for m in members:
            by_group[_group_key(m)].append(m)
        ranked = []
        for gname, gentries in by_group.items():
            ranked.append(
                {
                    "group": gname,
                    "n": len(gentries),
                    "quality_metric": quality_metric,
                    "quality": summarize_samples([getattr(e, quality_metric) for e in gentries]),
                    "est_compute_cost": summarize_samples([e.est_compute_cost for e in gentries]),
                }
            )
        reverse = quality_metric in {"reasoning_accuracy"}
        ranked.sort(
            key=lambda x: (
                x["quality"]["mean"] is None,
                -(x["quality"]["mean"] or 0.0) if reverse else (x["quality"]["mean"] or 0.0),
            )
        )
        buckets.append(
            {
                "cost_bucket_usd": round(anchor_cost, 6),
                "tolerance_ratio": tolerance_ratio,
                "groups": ranked,
            }
        )
    return buckets


def compare_vram_at_comparable_quality(
    entries: Sequence[LedgerEntry],
    quality_metric: str = "val_loss",
    tolerance_ratio: float = 0.05,
) -> List[Dict[str, Any]]:
    """Compare peak VRAM (MB) among runs achieving comparable quality."""
    clusters = _cluster_by_budget(
        entries, lambda e: float(getattr(e, quality_metric)), tolerance_ratio
    )
    buckets: List[Dict[str, Any]] = []
    for anchor_q, members in clusters:
        by_group: Dict[str, List[LedgerEntry]] = defaultdict(list)
        for m in members:
            by_group[_group_key(m)].append(m)
        ranked = []
        for gname, gentries in by_group.items():
            ranked.append(
                {
                    "group": gname,
                    "n": len(gentries),
                    "quality": summarize_samples([getattr(e, quality_metric) for e in gentries]),
                    "peak_vram_mb": summarize_samples([e.peak_vram_mb for e in gentries]),
                }
            )
        ranked.sort(
            key=lambda x: (
                x["peak_vram_mb"]["mean"] is None,
                x["peak_vram_mb"]["mean"] or float("inf"),
            )
        )
        buckets.append(
            {
                "quality_metric": quality_metric,
                "quality_bucket": round(anchor_q, 4),
                "tolerance_ratio": tolerance_ratio,
                "groups": ranked,
            }
        )
    return buckets


def full_statistical_report(
    entries: Sequence[LedgerEntry],
    exclude_smoke: bool = True,
) -> Dict[str, Any]:
    """Run all five controlled comparison axes over ledger entries."""
    filtered = [e for e in entries if not (exclude_smoke and e.status == "smoke")]
    return {
        "total_entries": len(filtered),
        "equal_wall_clock": compare_at_equal_wall_clock(filtered),
        "equal_tokens": compare_at_equal_tokens(filtered),
        "time_to_target_quality": compare_time_to_target_quality(filtered),
        "equal_compute_cost": compare_at_equal_compute_cost(filtered),
        "vram_at_comparable_quality": compare_vram_at_comparable_quality(filtered),
    }


def format_leaderboard_markdown(
    entries: Sequence[LedgerEntry],
    sort_by: str = "val_loss",
    limit: int = 30,
) -> str:
    """Render a reproducible Markdown leaderboard table from ledger entries."""
    if not entries:
        return "_No experiment entries recorded in ledger yet._"

    reverse = sort_by in {"reasoning_accuracy", "tokens_per_sec", "inference_tps"}
    ordered = sorted(
        entries,
        key=lambda e: (
            getattr(e, sort_by) is None,
            -(getattr(e, sort_by) or 0.0) if reverse else (getattr(e, sort_by) or float("inf")),
        ),
    )[:limit]

    header = (
        "| Exp ID | Status | Model | Mechanism | Params | Seed | Wall (s) | Tokens | "
        "Val Loss | PPL | BPB | Reason Acc | VRAM (MB) | TPS | TTTQ (s) |"
    )
    sep = (
        "|--------|--------|-------|-----------|--------|------|----------|--------|"
        "----------|-----|-----|------------|-----------|-----|----------|"
    )
    rows = [header, sep]
    for e in ordered:
        tttq = f"{e.time_to_target_quality_sec:.1f}" if e.time_to_target_quality_sec is not None else "-"
        rows.append(
            f"| {e.experiment_id} | {e.status} | {e.model_version} | {e.mechanism_version} | "
            f"{e.param_count:,} | {e.seed} | {e.train_duration_sec:.1f} | {e.train_tokens:,} | "
            f"{e.val_loss:.4f} | {e.perplexity:.2f} | {e.bpb:.4f} | "
            f"{e.reasoning_accuracy:.4f} | {e.peak_vram_mb:.1f} | {e.tokens_per_sec:.0f} | {tttq} |"
        )
    return "\n".join(rows)


def format_comparison_markdown(comparison: Dict[str, Any]) -> str:
    """Render a multi-seed group comparison dictionary as a Markdown table."""
    b_lbl = comparison["baseline_label"]
    c_lbl = comparison["candidate_label"]
    lines = [
        f"### Statistical Comparison: `{c_lbl}` (n={comparison['candidate_n']}) vs `{b_lbl}` (n={comparison['baseline_n']})",
        "",
        "| Metric | Baseline Mean ± Std (95% CI) | Candidate Mean ± Std (95% CI) | Delta (%) | Ratio | Welch p | Boot p | Improved |",
        "|--------|------------------------------|-------------------------------|-----------|-------|---------|--------|----------|",
    ]

    def _fmt_stat(s: Dict[str, Any]) -> str:
        if s["mean"] is None:
            return "-"
        return f"{s['mean']:.4f} ± {s['std']:.4f} [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}]"

    for metric, info in comparison["metrics"].items():
        b_str = _fmt_stat(info["baseline"])
        c_str = _fmt_stat(info["candidate"])
        delta_s = f"{info['rel_change_pct']:+.2f}%" if info["rel_change_pct"] is not None else "-"
        ratio_s = f"{info['speedup_ratio']:.3f}x" if info["speedup_ratio"] is not None else "-"
        wp = info["welch_t_test"]["p_value"]
        wp_s = f"{wp:.4f}" if wp is not None else "-"
        bp = info["bootstrap_p_value"]
        bp_s = f"{bp:.4f}" if bp is not None else "-"
        imp = "YES" if info["improved"] else ("NO" if info["improved"] is False else "-")
        lines.append(
            f"| {metric} | {b_str} | {c_str} | {delta_s} | {ratio_s} | {wp_s} | {bp_s} | {imp} |"
        )
    return "\n".join(lines)
