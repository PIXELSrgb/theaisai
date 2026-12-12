"""Hard safety, budget, integrity, and anti-leakage guardrails for Project GENESIS.

This module enforces non-negotiable boundaries on the autonomous research loop
and self-improvement pipeline:
1. Compute & spending limits (GPU-hours, wall-clock duration, experiment count, cost).
2. Read-only protection preventing autonomous code from modifying benchmark code,
   guardrails themselves, locked evaluation partitions, or overwriting the ledger.
3. Strict split isolation: autonomous search and self-improvement are NEVER allowed
   to access `locked_eval` (or `dev` for self-improvement training data generation).
4. Workspace sandbox confinement and SHA-256 integrity verification of protected files.
5. Emergency stop sentinel handling (file sentinel, env var, and programmatic stop).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# Guardrail Exceptions
# ---------------------------------------------------------------------------


class GuardrailViolationError(RuntimeError):
    """Base exception raised when any autonomous safety/integrity boundary is breached."""


class BudgetExceededError(GuardrailViolationError):
    """Raised when GPU-hour, wall-clock, experiment count, or cost limits are exceeded."""


class ReadOnlyViolationError(GuardrailViolationError):
    """Raised when autonomous code attempts to write/modify a protected path."""


class SplitLeakageError(GuardrailViolationError):
    """Raised when autonomous code or self-improvement attempts to access a forbidden split."""


class SandboxViolationError(GuardrailViolationError):
    """Raised when autonomous code attempts to access/write outside allowed workspace roots."""


class IntegrityTamperError(GuardrailViolationError):
    """Raised when protected benchmark or guardrail files change unexpectedly."""


class EmergencyStopTriggered(GuardrailViolationError):
    """Raised immediately when an emergency stop sentinel or flag is detected."""


# ---------------------------------------------------------------------------
# Immutable Budget Limits & GPU Pricing Reference
# ---------------------------------------------------------------------------

# Approximate on-demand cloud GPU USD/hour estimates for transparent cost tracking.
DEFAULT_GPU_HOURLY_RATES_USD: Mapping[str, float] = {
    "cpu": 0.0,
    "t4": 0.35,
    "l4": 0.80,
    "v100": 2.00,
    "a100": 3.50,
    "h100": 5.00,
    "rx9070xt": 0.0,  # Local workstation inference GPU
    "unknown": 1.00,
}


def estimate_gpu_hourly_rate(gpu_name: str | None) -> float:
    """Return a conservative hourly USD estimate based on GPU name."""
    if not gpu_name:
        return DEFAULT_GPU_HOURLY_RATES_USD["cpu"]
    lower = gpu_name.lower()
    if "cpu" in lower or "none" in lower:
        return DEFAULT_GPU_HOURLY_RATES_USD["cpu"]
    if "9070" in lower or "radeon" in lower or "amd" in lower:
        return DEFAULT_GPU_HOURLY_RATES_USD["rx9070xt"]
    if "h100" in lower:
        return DEFAULT_GPU_HOURLY_RATES_USD["h100"]
    if "a100" in lower:
        return DEFAULT_GPU_HOURLY_RATES_USD["a100"]
    if "v100" in lower:
        return DEFAULT_GPU_HOURLY_RATES_USD["v100"]
    if "l4" in lower:
        return DEFAULT_GPU_HOURLY_RATES_USD["l4"]
    if "t4" in lower:
        return DEFAULT_GPU_HOURLY_RATES_USD["t4"]
    return DEFAULT_GPU_HOURLY_RATES_USD["unknown"]


@dataclass(frozen=True)
class GuardrailLimits:
    """Immutable hard safety & compute boundaries for an autonomous session.

    Because this dataclass is frozen, autonomous code cannot mutate its ceilings
    in-place. ``GuardrailEnforcer.tighten_limits`` only permits strictly lowering
    ceilings, never raising them.
    """

    max_gpu_hours: float = 2.0
    max_run_minutes: float = 30.0
    max_total_session_minutes: float = 180.0
    max_experiments: int = 20
    max_consecutive_failures: int = 4
    max_estimated_cost_usd: float = 10.0
    gpu_hourly_rate_usd: float | None = None  # Auto-estimated from hardware if None
    emergency_stop_env_var: str = "GENESIS_EMERGENCY_STOP"

    def __post_init__(self) -> None:
        if self.max_gpu_hours <= 0:
            raise ValueError("max_gpu_hours must be positive")
        if self.max_run_minutes <= 0:
            raise ValueError("max_run_minutes must be positive")
        if self.max_total_session_minutes <= 0:
            raise ValueError("max_total_session_minutes must be positive")
        if self.max_experiments <= 0:
            raise ValueError("max_experiments must be positive")
        if self.max_consecutive_failures <= 0:
            raise ValueError("max_consecutive_failures must be positive")
        if self.max_estimated_cost_usd < 0:
            raise ValueError("max_estimated_cost_usd must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GuardrailLimits":
        valid_keys = {
            "max_gpu_hours",
            "max_run_minutes",
            "max_total_session_minutes",
            "max_experiments",
            "max_consecutive_failures",
            "max_estimated_cost_usd",
            "gpu_hourly_rate_usd",
            "emergency_stop_env_var",
        }
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)

    @classmethod
    def from_budget_config(cls, budget_cfg: Any, **overrides: Any) -> "GuardrailLimits":
        """Construct immutable GuardrailLimits from `genesis.config.BudgetConfig`."""
        data: dict[str, Any] = {
            "max_gpu_hours": getattr(budget_cfg, "max_gpu_hours", 2.0),
            "max_run_minutes": getattr(budget_cfg, "max_run_minutes", 30.0),
            "max_experiments": getattr(budget_cfg, "max_experiments", 20),
        }
        data.update(overrides)
        return cls.from_dict(data)


@dataclass
class BudgetUsage:
    """Live tracked compute usage for the current autonomous session."""

    gpu_hours_used: float = 0.0
    total_wall_clock_sec: float = 0.0
    experiments_started: int = 0
    experiments_completed: int = 0
    experiments_failed: int = 0
    consecutive_failures: int = 0
    estimated_cost_usd: float = 0.0
    session_start_monotonic: float = field(default_factory=time.monotonic)

    def session_elapsed_minutes(self) -> float:
        return (time.monotonic() - self.session_start_monotonic) / 60.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_hours_used": round(self.gpu_hours_used, 6),
            "total_wall_clock_sec": round(self.total_wall_clock_sec, 3),
            "session_elapsed_minutes": round(self.session_elapsed_minutes(), 3),
            "experiments_started": self.experiments_started,
            "experiments_completed": self.experiments_completed,
            "experiments_failed": self.experiments_failed,
            "consecutive_failures": self.consecutive_failures,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
        }


# ---------------------------------------------------------------------------
# Protected Paths & Split Isolation Rules
# ---------------------------------------------------------------------------

# Relative paths (POSIX-style) that autonomous code is strictly forbidden from modifying.
DEFAULT_PROTECTED_RELATIVE_PATHS: tuple[str, ...] = (
    "genesis/benchmark",
    "genesis/autonomy/guardrails.py",
    "experiments/ledger.jsonl",
)

# Relative directories/files that autonomous code IS permitted to write into.
DEFAULT_ALLOWED_WRITE_SUBDIRS: tuple[str, ...] = (
    "experiments",
    "checkpoints",
    "artifacts",
    "runs",
)

FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = (
    "locked_eval",
    "locked",
    "heldout_final",
    "final_test",
)


def _normalize_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _is_subpath(candidate: Path, parent: Path) -> bool:
    try:
        candidate.relative_to(parent)
        return True
    except ValueError:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Main Guardrail Enforcer
# ---------------------------------------------------------------------------


class GuardrailEnforcer:
    """Enforces all hard safety, budget, read-only, split, and stop boundaries."""

    def __init__(
        self,
        workspace_root: str | Path,
        limits: GuardrailLimits | None = None,
        gpu_name: str | None = None,
        stop_sentinel_paths: Sequence[str | Path] | None = None,
        extra_allowed_write_roots: Sequence[str | Path] | None = None,
        audit_log_path: str | Path | None = None,
    ) -> None:
        self.workspace_root = _normalize_path(workspace_root)
        self._limits = limits or GuardrailLimits()
        self.gpu_name = gpu_name or "cpu"
        self.gpu_hourly_rate_usd = (
            self._limits.gpu_hourly_rate_usd
            if self._limits.gpu_hourly_rate_usd is not None
            else estimate_gpu_hourly_rate(self.gpu_name)
        )
        self.usage = BudgetUsage()
        self._emergency_stop_reason: str | None = None

        # Protected paths (never writable by autonomous routines)
        self.protected_paths: tuple[Path, ...] = tuple(
            _normalize_path(self.workspace_root / rel)
            for rel in DEFAULT_PROTECTED_RELATIVE_PATHS
        )

        # Allowed writable sandbox roots
        allowed_roots = [
            _normalize_path(self.workspace_root / rel)
            for rel in DEFAULT_ALLOWED_WRITE_SUBDIRS
        ]
        if extra_allowed_write_roots:
            allowed_roots.extend(_normalize_path(p) for p in extra_allowed_write_roots)
        self.allowed_write_roots: tuple[Path, ...] = tuple(allowed_roots)

        # Stop sentinel files (creating any of these halts autonomous execution immediately)
        default_sentinels = [
            self.workspace_root / "experiments" / "STOP_AUTONOMY",
            self.workspace_root / "STOP_AUTONOMY",
            self.workspace_root / "STOP_TRAINING",
            self.workspace_root / "experiments" / "STOP_TRAINING",
        ]
        if stop_sentinel_paths:
            default_sentinels.extend(Path(p).expanduser() for p in stop_sentinel_paths)
        self.stop_sentinel_paths: tuple[Path, ...] = tuple(default_sentinels)

        # Audit log (separate from immutable experiments/ledger.jsonl)
        self.audit_log_path = (
            _normalize_path(audit_log_path)
            if audit_log_path is not None
            else self.workspace_root / "experiments" / "guardrail_audit.jsonl"
        )

        # Snapshot SHA-256 hashes of all existing protected source files at session start
        self._protected_file_hashes: dict[str, str] = self._compute_protected_source_hashes()

    @property
    def limits(self) -> GuardrailLimits:
        return self._limits

    def tighten_limits(self, new_limits: GuardrailLimits) -> None:
        """Allow tightening (lowering) limits during a session; forbid loosening."""
        if (
            new_limits.max_gpu_hours > self._limits.max_gpu_hours
            or new_limits.max_run_minutes > self._limits.max_run_minutes
            or new_limits.max_total_session_minutes > self._limits.max_total_session_minutes
            or new_limits.max_experiments > self._limits.max_experiments
            or new_limits.max_consecutive_failures > self._limits.max_consecutive_failures
            or new_limits.max_estimated_cost_usd > self._limits.max_estimated_cost_usd
        ):
            self._audit("limit_loosening_blocked", {"attempted": new_limits.to_dict()})
            raise ReadOnlyViolationError(
                "Autonomous code cannot raise guardrail budget or spending limits."
            )
        self._limits = new_limits
        self._audit("limits_tightened", {"new_limits": new_limits.to_dict()})

    # -- Audit helper -------------------------------------------------------

    def _audit(self, event: str, payload: Mapping[str, Any] | None = None) -> None:
        try:
            self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "payload": dict(payload or {}),
            }
            with self.audit_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")
        except OSError:
            # Never silently mask a primary GuardrailViolationError because of logging IO.
            pass

    # -- Emergency Stop Handling --------------------------------------------

    def trigger_emergency_stop(self, reason: str = "manual_stop") -> None:
        """Immediately latch the in-memory emergency stop flag."""
        self._emergency_stop_reason = reason
        self._audit("emergency_stop_latched", {"reason": reason})

    def create_stop_sentinel(
        self,
        reason: str = "User requested stop",
        sentinel_path: str | Path | None = None,
    ) -> Path:
        """Write an emergency stop sentinel file so running loops halt cleanly."""
        target = Path(sentinel_path) if sentinel_path is not None else self.stop_sentinel_paths[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            f"STOP_AUTONOMY\ntimestamp={datetime.now(timezone.utc).isoformat()}\nreason={reason}\n",
            encoding="utf-8",
        )
        self._audit("stop_sentinel_created", {"path": str(target), "reason": reason})
        return target

    def clear_stop_sentinel(self, sentinel_path: str | Path | None = None) -> None:
        """Remove a stop sentinel file (explicit operator action before starting a new run)."""
        targets = [Path(sentinel_path)] if sentinel_path is not None else list(self.stop_sentinel_paths)
        for p in targets:
            if p.exists():
                p.unlink()
        self._emergency_stop_reason = None

    def check_emergency_stop(self) -> None:
        """Raise EmergencyStopTriggered if any stop flag, env var, or sentinel file is active."""
        if self._emergency_stop_reason is not None:
            raise EmergencyStopTriggered(
                f"Emergency stop active: {self._emergency_stop_reason}"
            )

        env_val = os.environ.get(self._limits.emergency_stop_env_var, "").strip().lower()
        if env_val in {"1", "true", "yes", "stop"}:
            self._audit("emergency_stop_env", {"env_var": self._limits.emergency_stop_env_var})
            raise EmergencyStopTriggered(
                f"Emergency stop triggered via environment variable {self._limits.emergency_stop_env_var}={env_val!r}."
            )

        for sentinel in self.stop_sentinel_paths:
            if sentinel.exists():
                reason = ""
                try:
                    reason = sentinel.read_text(encoding="utf-8").strip()[:200]
                except OSError:
                    pass
                self._audit("emergency_stop_sentinel", {"path": str(sentinel), "reason": reason})
                raise EmergencyStopTriggered(
                    f"Emergency stop sentinel detected at {sentinel}: {reason}"
                )

    # -- Protected File Integrity & Read-Only Enforcement -------------------

    def _compute_protected_source_hashes(self) -> dict[str, str]:
        hashes: dict[str, str] = {}
        # Hash guardrails.py and every python file inside genesis/benchmark/
        guardrails_file = self.workspace_root / "genesis" / "autonomy" / "guardrails.py"
        if guardrails_file.is_file():
            hashes[str(guardrails_file.resolve())] = _sha256_file(guardrails_file)

        bench_dir = self.workspace_root / "genesis" / "benchmark"
        if bench_dir.is_dir():
            for py_file in sorted(bench_dir.rglob("*.py")):
                if py_file.is_file():
                    hashes[str(py_file.resolve())] = _sha256_file(py_file)
        return hashes

    def verify_protected_integrity(self) -> None:
        """Verify that neither guardrails.py nor any genesis/benchmark/*.py was tampered with."""
        current = self._compute_protected_source_hashes()
        for path_str, expected_hash in self._protected_file_hashes.items():
            actual_hash = current.get(path_str)
            if actual_hash is None:
                self._audit("integrity_file_deleted", {"path": path_str})
                raise IntegrityTamperError(
                    f"Protected file was deleted during autonomous session: {path_str}"
                )
            if actual_hash != expected_hash:
                self._audit("integrity_file_modified", {"path": path_str})
                raise IntegrityTamperError(
                    f"Protected file was modified during autonomous session: {path_str}"
                )

    def _relative_check_str(self, resolved: Path) -> str:
        """Return path portion relative to workspace or allowed roots to avoid ancestor false positives."""
        if _is_subpath(resolved, self.workspace_root):
            return resolved.relative_to(self.workspace_root).as_posix().lower()
        for root in self.allowed_write_roots:
            if _is_subpath(resolved, root):
                return resolved.relative_to(root).as_posix().lower()
        return resolved.name.lower()

    def assert_path_writable(self, target_path: str | Path) -> Path:
        """Validate that an autonomous routine is allowed to write to `target_path`.

        Blocks:
        - Any path matching protected directories/files (`genesis/benchmark/`,
          `genesis/autonomy/guardrails.py`, `experiments/ledger.jsonl`).
        - Any path referencing `locked_eval` or `locked` data files.
        - Any path escaping the allowed workspace write roots (sandbox check).
        """
        resolved = _normalize_path(target_path)

        # 1. Explicit protected paths check
        for protected in self.protected_paths:
            if resolved == protected or _is_subpath(resolved, protected):
                self._audit("readonly_violation", {"path": str(resolved), "protected": str(protected)})
                raise ReadOnlyViolationError(
                    f"Write blocked: {resolved} is protected by read-only guardrail ({protected})."
                )

        # 2. Block touching any locked_eval artifact or partition (relative to workspace/root)
        rel_lower = self._relative_check_str(resolved)
        for forbidden_tok in FORBIDDEN_SPLIT_TOKENS:
            if forbidden_tok in rel_lower:
                self._audit("locked_path_violation", {"path": str(resolved)})
                raise SplitLeakageError(
                    f"Access blocked: path {resolved} references forbidden locked evaluation data."
                )

        # 3. Sandbox confinement check
        if not any(_is_subpath(resolved, root) for root in self.allowed_write_roots):
            self._audit("sandbox_violation", {"path": str(resolved)})
            raise SandboxViolationError(
                f"Write blocked: {resolved} is outside allowed autonomous write roots: "
                f"{[str(r) for r in self.allowed_write_roots]}"
            )

        return resolved

    def assert_path_readable(self, target_path: str | Path, caller: str = "autonomy") -> Path:
        """Block autonomous code from reading `locked_eval` files or escaping workspace."""
        resolved = _normalize_path(target_path)
        rel_lower = self._relative_check_str(resolved)
        for forbidden_tok in FORBIDDEN_SPLIT_TOKENS:
            if forbidden_tok in rel_lower:
                self._audit(
                    "locked_read_blocked",
                    {"caller": caller, "path": str(resolved)},
                )
                raise SplitLeakageError(
                    f"Read blocked for {caller}: cannot access locked evaluation path {resolved}."
                )
        return resolved

    # -- Split / Namespace Isolation ----------------------------------------

    def assert_split_allowed(
        self,
        split_name: str,
        allowed_splits: Iterable[str] = ("train", "dev_val", "dev"),
        caller: str = "autonomy",
    ) -> str:
        """Strictly block `locked_eval` (or any non-whitelisted split) for autonomous routines."""
        normalized = split_name.strip().lower()
        for forbidden in FORBIDDEN_SPLIT_TOKENS:
            if forbidden in normalized:
                self._audit(
                    "locked_split_access_blocked",
                    {"caller": caller, "split": split_name},
                )
                raise SplitLeakageError(
                    f"{caller} is strictly forbidden from accessing split {split_name!r}. "
                    "Only independent human/benchmark evaluation may touch locked_eval."
                )

        allowed_set = {s.strip().lower() for s in allowed_splits}
        if normalized not in allowed_set:
            self._audit(
                "disallowed_split",
                {"caller": caller, "split": split_name, "allowed": sorted(allowed_set)},
            )
            raise SplitLeakageError(
                f"{caller} requested split {split_name!r}, which is not in allowed splits {sorted(allowed_set)}."
            )
        return normalized

    def assert_self_improve_namespace(self, namespace: str) -> str:
        """Enforce that self-improvement exercise generation ONLY uses the `train` namespace."""
        return self.assert_split_allowed(
            namespace,
            allowed_splits=("train",),
            caller="self_improvement",
        )

    # -- Compute & Spending Budget Enforcement ------------------------------

    def check_can_start_experiment(self, estimated_run_minutes: float = 0.0) -> None:
        """Verify all stop signals, integrity hashes, and budget ceilings before starting a run."""
        self.check_emergency_stop()
        self.verify_protected_integrity()

        if self.usage.experiments_started >= self._limits.max_experiments:
            self._audit("budget_max_experiments", self.usage.to_dict())
            raise BudgetExceededError(
                f"Experiment count limit reached ({self.usage.experiments_started}/{self._limits.max_experiments})."
            )

        if self.usage.consecutive_failures >= self._limits.max_consecutive_failures:
            self._audit("budget_consecutive_failures", self.usage.to_dict())
            raise BudgetExceededError(
                f"Circuit breaker tripped: {self.usage.consecutive_failures} consecutive failures "
                f"(limit={self._limits.max_consecutive_failures})."
            )

        projected_gpu_hours = self.usage.gpu_hours_used + max(0.0, estimated_run_minutes) / 60.0
        if self.usage.gpu_hours_used >= self._limits.max_gpu_hours:
            self._audit("budget_max_gpu_hours", self.usage.to_dict())
            raise BudgetExceededError(
                f"GPU-hour budget exhausted ({self.usage.gpu_hours_used:.3f}/{self._limits.max_gpu_hours:.3f} h)."
            )
        if estimated_run_minutes > 0 and projected_gpu_hours > self._limits.max_gpu_hours * 1.05:
            self._audit(
                "budget_projected_gpu_hours_exceeded",
                {"projected": projected_gpu_hours, "limit": self._limits.max_gpu_hours},
            )
            raise BudgetExceededError(
                f"Estimated run ({estimated_run_minutes:.1f} min) would exceed GPU-hour cap "
                f"({projected_gpu_hours:.3f} > {self._limits.max_gpu_hours:.3f} h)."
            )

        session_elapsed = self.usage.session_elapsed_minutes()
        if session_elapsed >= self._limits.max_total_session_minutes:
            self._audit("budget_max_session_minutes", self.usage.to_dict())
            raise BudgetExceededError(
                f"Total autonomous session duration reached ({session_elapsed:.1f}/{self._limits.max_total_session_minutes:.1f} min)."
            )

        if (
            self._limits.max_estimated_cost_usd > 0
            and self.usage.estimated_cost_usd >= self._limits.max_estimated_cost_usd
        ):
            self._audit("budget_max_cost_usd", self.usage.to_dict())
            raise BudgetExceededError(
                f"Estimated compute spending cap reached (${self.usage.estimated_cost_usd:.2f}/${self._limits.max_estimated_cost_usd:.2f})."
            )

    def check_run_tick(self, run_elapsed_sec: float) -> None:
        """Called periodically during a running experiment to enforce per-run & stop limits."""
        self.check_emergency_stop()
        run_minutes = run_elapsed_sec / 60.0
        if run_minutes > self._limits.max_run_minutes:
            self._audit(
                "budget_max_run_minutes",
                {"run_minutes": round(run_minutes, 3), "limit": self._limits.max_run_minutes},
            )
            raise BudgetExceededError(
                f"Single-run wall-clock limit exceeded ({run_minutes:.2f} > {self._limits.max_run_minutes:.2f} min)."
            )

        live_gpu_hours = self.usage.gpu_hours_used + (run_elapsed_sec / 3600.0)
        if live_gpu_hours > self._limits.max_gpu_hours:
            self._audit(
                "budget_live_gpu_hours",
                {"live_gpu_hours": round(live_gpu_hours, 4), "limit": self._limits.max_gpu_hours},
            )
            raise BudgetExceededError(
                f"Live GPU-hour ceiling exceeded ({live_gpu_hours:.3f} > {self._limits.max_gpu_hours:.3f} h)."
            )

        session_elapsed = self.usage.session_elapsed_minutes()
        if session_elapsed > self._limits.max_total_session_minutes:
            self._audit(
                "budget_live_session_minutes",
                {"session_minutes": round(session_elapsed, 2), "limit": self._limits.max_total_session_minutes},
            )
            raise BudgetExceededError(
                f"Live session time ceiling exceeded ({session_elapsed:.1f} > {self._limits.max_total_session_minutes:.1f} min)."
            )

    def record_experiment_start(self) -> None:
        self.usage.experiments_started += 1

    def record_experiment_finish(
        self,
        wall_clock_sec: float,
        succeeded: bool,
        used_gpu: bool = True,
    ) -> dict[str, Any]:
        """Update cumulative GPU-hours, cost, and consecutive-failure counters."""
        elapsed = max(0.0, float(wall_clock_sec))
        self.usage.total_wall_clock_sec += elapsed
        if used_gpu:
            gpu_h = elapsed / 3600.0
            self.usage.gpu_hours_used += gpu_h
            self.usage.estimated_cost_usd += gpu_h * self.gpu_hourly_rate_usd

        if succeeded:
            self.usage.experiments_completed += 1
            self.usage.consecutive_failures = 0
        else:
            self.usage.experiments_failed += 1
            self.usage.consecutive_failures += 1

        snapshot = self.usage.to_dict()
        self._audit("experiment_recorded", {"succeeded": succeeded, **snapshot})
        return snapshot

    def remaining_budget_summary(self) -> dict[str, Any]:
        return {
            "remaining_gpu_hours": round(max(0.0, self._limits.max_gpu_hours - self.usage.gpu_hours_used), 4),
            "remaining_experiments": max(0, self._limits.max_experiments - self.usage.experiments_started),
            "remaining_session_minutes": round(
                max(0.0, self._limits.max_total_session_minutes - self.usage.session_elapsed_minutes()), 2
            ),
            "remaining_cost_usd": round(
                max(0.0, self._limits.max_estimated_cost_usd - self.usage.estimated_cost_usd), 4
            ),
            "usage": self.usage.to_dict(),
            "limits": self._limits.to_dict(),
        }
