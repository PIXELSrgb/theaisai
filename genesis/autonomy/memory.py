"""Persistent research memory for Project GENESIS (`experiments/research_memory.json`).

Stores structured scientific knowledge across autonomous sessions and Colab reconnects:
- All executed experiments and their real observed metrics
- Accepted improvements with statistical deltas and verified rollback checkpoints
- Rejected/failed hypotheses with canonical signatures & root-cause tags (so failed ideas
  are not blindly repeated)
- Diagnosed performance & intelligence bottlenecks
- Linked literature entries synced from `research/research_db.json`
- Mathematical / empirical discoveries
- Rollback checkpoint registry
- Prioritized next-experiment queue
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


MEMORY_SCHEMA_VERSION = "1.0.0"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_hypothesis_signature(
    category: str,
    mutation_spec: Mapping[str, Any],
    architecture: str = "",
    mechanism: str = "",
) -> str:
    """Deterministic SHA-256 signature for deduplicating experimental hypotheses."""
    payload = {
        "category": category.strip().lower(),
        "architecture": architecture.strip().lower(),
        "mechanism": mechanism.strip().lower(),
        "mutation_spec": mutation_spec,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass
class RejectedHypothesis:
    hypothesis_id: str
    signature: str
    category: str
    description: str
    mutation_spec: dict[str, Any]
    root_cause_tags: list[str]
    details: str
    experiment_id: str | None = None
    timestamp: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckpointEntry:
    checkpoint_id: str
    path: str
    model_version: str
    mechanism_version: str
    dev_val_loss: float
    dev_bpb: float | None = None
    dev_reasoning_acc: float | None = None
    param_count: int | None = None
    sha256: str | None = None
    verified_loadable: bool = False
    is_current_best: bool = False
    experiment_id: str | None = None
    created_at: str = field(default_factory=_utc_now)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueuedExperiment:
    queue_id: str
    priority_score: float
    category: str
    description: str
    mutation_spec: dict[str, Any]
    rationale: str
    signature: str
    linked_paper_ids: list[str] = field(default_factory=list)
    estimated_gpu_minutes: float = 5.0
    status: str = "pending"  # pending | running | completed | skipped
    created_at: str = field(default_factory=_utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResearchMemory:
    """Atomic, JSON-backed persistent research memory for autonomous discovery."""

    def __init__(
        self,
        memory_path: str | Path = "experiments/research_memory.json",
        research_db_path: str | Path | None = "research/research_db.json",
    ) -> None:
        self.memory_path = Path(memory_path)
        self.research_db_path = Path(research_db_path) if research_db_path is not None else None
        self.data: dict[str, Any] = self._empty_state()
        if self.memory_path.exists():
            self.load()
        if self.research_db_path is not None and self.research_db_path.exists():
            self.sync_research_db(self.research_db_path)

    @staticmethod
    def _empty_state() -> dict[str, Any]:
        now = _utc_now()
        return {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "created_at": now,
            "updated_at": now,
            "experiments": [],
            "accepted_improvements": [],
            "rejected_hypotheses": [],
            "bottlenecks": [],
            "linked_papers": {},
            "mathematical_discoveries": [],
            "rollback_checkpoints": [],
            "experiment_queue": [],
            "bandit_stats": {},  # Tracks arm rewards/counts for hypothesis proposal strategies
        }

    # -- Persistence --------------------------------------------------------

    def load(self) -> None:
        with self.memory_path.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        base = self._empty_state()
        base.update(loaded)
        self.data = base

    def save(self) -> None:
        """Atomically persist research memory to JSON to survive Colab disconnects."""
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = _utc_now()
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.memory_path.parent),
            prefix=".research_memory_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.memory_path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise

    # -- Literature / Research DB Sync -------------------------------------

    def sync_research_db(self, db_path: str | Path | None = None) -> int:
        """Import/update paper & method metadata from `research/research_db.json`."""
        path = Path(db_path) if db_path is not None else self.research_db_path
        if path is None or not path.exists():
            return 0
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0

        entries: list[dict[str, Any]] = []
        if isinstance(raw, list):
            entries = [e for e in raw if isinstance(e, dict)]
        elif isinstance(raw, dict):
            for key in ("papers", "methods", "entries", "items"):
                val = raw.get(key)
                if isinstance(val, list):
                    entries.extend(e for e in val if isinstance(e, dict))
            if not entries:
                for k, v in raw.items():
                    if isinstance(v, dict):
                        item = dict(v)
                        item.setdefault("id", k)
                        entries.append(item)

        linked = self.data.setdefault("linked_papers", {})
        synced = 0
        for idx, entry in enumerate(entries):
            paper_id = str(
                entry.get("id")
                or entry.get("slug")
                or entry.get("name")
                or entry.get("title")
                or f"paper_{idx}"
            )
            existing = linked.get(paper_id, {})
            linked[paper_id] = {
                "id": paper_id,
                "title": entry.get("title") or entry.get("name") or paper_id,
                "category": entry.get("category") or entry.get("type") or "general",
                "url": entry.get("url") or entry.get("source") or "",
                "math_summary": entry.get("math_summary") or entry.get("summary") or "",
                "colab_feasibility": entry.get("colab_feasibility", "unknown"),
                "experiment_status": existing.get("experiment_status", "untested"),
                "linked_experiment_ids": existing.get("linked_experiment_ids", []),
            }
            synced += 1
        return synced

    def link_experiment_to_papers(
        self,
        experiment_id: str,
        paper_ids: Sequence[str],
        outcome_status: str,
    ) -> None:
        linked = self.data.setdefault("linked_papers", {})
        for pid in paper_ids:
            if pid not in linked:
                linked[pid] = {
                    "id": pid,
                    "title": pid,
                    "category": "custom",
                    "url": "",
                    "math_summary": "",
                    "colab_feasibility": "unknown",
                    "experiment_status": outcome_status,
                    "linked_experiment_ids": [],
                }
            rec = linked[pid]
            if experiment_id not in rec["linked_experiment_ids"]:
                rec["linked_experiment_ids"].append(experiment_id)
            rec["experiment_status"] = outcome_status

    # -- Experiments & Outcomes --------------------------------------------

    def record_experiment(self, record: Mapping[str, Any], autosave: bool = True) -> dict[str, Any]:
        entry = dict(record)
        entry.setdefault("timestamp", _utc_now())
        entry.setdefault("experiment_id", f"exp_{len(self.data['experiments']) + 1:04d}")
        self.data["experiments"].append(entry)
        if autosave:
            self.save()
        return entry

    def record_accepted_improvement(
        self,
        experiment_id: str,
        hypothesis_id: str,
        description: str,
        category: str,
        mutation_spec: Mapping[str, Any],
        metrics_before: Mapping[str, Any],
        metrics_after: Mapping[str, Any],
        checkpoint_id: str | None = None,
        stat_summary: Mapping[str, Any] | None = None,
        linked_paper_ids: Sequence[str] = (),
        autosave: bool = True,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": _utc_now(),
            "experiment_id": experiment_id,
            "hypothesis_id": hypothesis_id,
            "category": category,
            "description": description,
            "mutation_spec": dict(mutation_spec),
            "metrics_before": dict(metrics_before),
            "metrics_after": dict(metrics_after),
            "checkpoint_id": checkpoint_id,
            "stat_summary": dict(stat_summary or {}),
            "linked_paper_ids": list(linked_paper_ids),
        }
        self.data["accepted_improvements"].append(entry)
        if linked_paper_ids:
            self.link_experiment_to_papers(experiment_id, linked_paper_ids, "tested_accepted")
        if autosave:
            self.save()
        return entry

    def record_rejected_hypothesis(
        self,
        hypothesis_id: str,
        category: str,
        description: str,
        mutation_spec: Mapping[str, Any],
        root_cause_tags: Sequence[str],
        details: str,
        experiment_id: str | None = None,
        architecture: str = "",
        mechanism: str = "",
        linked_paper_ids: Sequence[str] = (),
        autosave: bool = True,
    ) -> RejectedHypothesis:
        sig = canonical_hypothesis_signature(
            category=category,
            mutation_spec=mutation_spec,
            architecture=architecture,
            mechanism=mechanism,
        )
        rejected = RejectedHypothesis(
            hypothesis_id=hypothesis_id,
            signature=sig,
            category=category,
            description=description,
            mutation_spec=dict(mutation_spec),
            root_cause_tags=sorted({t.strip().lower() for t in root_cause_tags if t.strip()}),
            details=details,
            experiment_id=experiment_id,
        )
        self.data["rejected_hypotheses"].append(rejected.to_dict())
        if linked_paper_ids and experiment_id:
            self.link_experiment_to_papers(experiment_id, linked_paper_ids, "tested_rejected")
        if autosave:
            self.save()
        return rejected

    def find_rejected_by_signature(self, signature: str) -> list[dict[str, Any]]:
        return [
            r for r in self.data["rejected_hypotheses"]
            if r.get("signature") == signature
        ]

    def is_hypothesis_blocked(
        self,
        category: str,
        mutation_spec: Mapping[str, Any],
        architecture: str = "",
        mechanism: str = "",
    ) -> tuple[bool, list[str]]:
        """Check whether an identical hypothesis already failed/was rejected."""
        sig = canonical_hypothesis_signature(
            category=category,
            mutation_spec=mutation_spec,
            architecture=architecture,
            mechanism=mechanism,
        )
        matches = self.find_rejected_by_signature(sig)
        if not matches:
            return False, []
        tags: set[str] = set()
        for m in matches:
            tags.update(m.get("root_cause_tags", []))
        return True, sorted(tags)

    def get_failure_root_cause_counts(self, category: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in self.data["rejected_hypotheses"]:
            if category is not None and r.get("category") != category:
                continue
            for tag in r.get("root_cause_tags", []):
                counts[tag] = counts.get(tag, 0) + 1
        return counts

    # -- Bottlenecks & Mathematical Discoveries ----------------------------

    def record_bottleneck(
        self,
        name: str,
        category: str,
        severity: float,
        evidence: Mapping[str, Any],
        recommended_directions: Sequence[str] = (),
        autosave: bool = True,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": _utc_now(),
            "name": name,
            "category": category,
            "severity": float(max(0.0, min(1.0, severity))),
            "evidence": dict(evidence),
            "recommended_directions": list(recommended_directions),
            "resolved": False,
        }
        # Update existing unresolved bottleneck of same name instead of duplicating
        for idx, existing in enumerate(self.data["bottlenecks"]):
            if existing.get("name") == name and not existing.get("resolved", False):
                self.data["bottlenecks"][idx] = entry
                if autosave:
                    self.save()
                return entry
        self.data["bottlenecks"].append(entry)
        if autosave:
            self.save()
        return entry

    def get_active_bottlenecks(self) -> list[dict[str, Any]]:
        active = [b for b in self.data["bottlenecks"] if not b.get("resolved", False)]
        return sorted(active, key=lambda b: float(b.get("severity", 0.0)), reverse=True)

    def record_mathematical_discovery(
        self,
        title: str,
        statement: str,
        supporting_experiment_ids: Sequence[str],
        evidence_metrics: Mapping[str, Any] | None = None,
        autosave: bool = True,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": _utc_now(),
            "title": title,
            "statement": statement,
            "supporting_experiment_ids": list(supporting_experiment_ids),
            "evidence_metrics": dict(evidence_metrics or {}),
        }
        self.data["mathematical_discoveries"].append(entry)
        if autosave:
            self.save()
        return entry

    # -- Rollback Checkpoint Registry --------------------------------------

    def register_checkpoint(
        self,
        entry: CheckpointEntry,
        set_as_best: bool = False,
        autosave: bool = True,
    ) -> dict[str, Any]:
        ckpt_path = Path(entry.path)
        if entry.sha256 is None and ckpt_path.is_file():
            h = hashlib.sha256()
            with ckpt_path.open("rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            entry.sha256 = h.hexdigest()

        if set_as_best:
            for existing in self.data["rollback_checkpoints"]:
                existing["is_current_best"] = False
            entry.is_current_best = True

        as_dict = entry.to_dict()
        self.data["rollback_checkpoints"].append(as_dict)
        if autosave:
            self.save()
        return as_dict

    def get_current_best_checkpoint(self) -> dict[str, Any] | None:
        for ckpt in reversed(self.data["rollback_checkpoints"]):
            if ckpt.get("is_current_best"):
                return ckpt
        if self.data["rollback_checkpoints"]:
            return min(
                self.data["rollback_checkpoints"],
                key=lambda c: float(c.get("dev_val_loss", float("inf"))),
            )
        return None

    def rollback_to_checkpoint(self, checkpoint_id: str, reason: str = "") -> dict[str, Any]:
        target: dict[str, Any] | None = None
        for ckpt in self.data["rollback_checkpoints"]:
            if ckpt.get("checkpoint_id") == checkpoint_id:
                target = ckpt
                break
        if target is None:
            raise KeyError(f"Unknown rollback checkpoint_id: {checkpoint_id!r}")
        for ckpt in self.data["rollback_checkpoints"]:
            ckpt["is_current_best"] = ckpt.get("checkpoint_id") == checkpoint_id
        if reason:
            target["notes"] = (target.get("notes", "") + f" | rolled_back: {reason}").strip(" |")
        self.save()
        return target

    # -- Prioritized Experiment Queue & Bandit Statistics ------------------

    def enqueue_experiment(
        self,
        category: str,
        description: str,
        mutation_spec: Mapping[str, Any],
        rationale: str,
        priority_score: float = 0.5,
        linked_paper_ids: Sequence[str] = (),
        estimated_gpu_minutes: float = 5.0,
        architecture: str = "",
        mechanism: str = "",
        skip_if_previously_failed: bool = True,
        autosave: bool = True,
    ) -> dict[str, Any] | None:
        sig = canonical_hypothesis_signature(
            category=category,
            mutation_spec=mutation_spec,
            architecture=architecture,
            mechanism=mechanism,
        )
        if skip_if_previously_failed:
            blocked, _ = self.is_hypothesis_blocked(
                category=category,
                mutation_spec=mutation_spec,
                architecture=architecture,
                mechanism=mechanism,
            )
            if blocked:
                return None

        # Avoid duplicate pending queue item
        for existing in self.data["experiment_queue"]:
            if existing.get("signature") == sig and existing.get("status") == "pending":
                existing["priority_score"] = max(float(existing.get("priority_score", 0.0)), float(priority_score))
                if autosave:
                    self.save()
                return existing

        item = QueuedExperiment(
            queue_id=f"q_{len(self.data['experiment_queue']) + 1:04d}",
            priority_score=float(priority_score),
            category=category,
            description=description,
            mutation_spec=dict(mutation_spec),
            rationale=rationale,
            signature=sig,
            linked_paper_ids=list(linked_paper_ids),
            estimated_gpu_minutes=float(estimated_gpu_minutes),
        )
        as_dict = item.to_dict()
        self.data["experiment_queue"].append(as_dict)
        if autosave:
            self.save()
        return as_dict

    def pop_next_queued_experiment(self, autosave: bool = True) -> dict[str, Any] | None:
        pending = [
            item for item in self.data["experiment_queue"]
            if item.get("status") == "pending"
        ]
        if not pending:
            return None
        pending.sort(key=lambda x: float(x.get("priority_score", 0.0)), reverse=True)
        chosen = pending[0]
        chosen["status"] = "running"
        if autosave:
            self.save()
        return chosen

    def mark_queue_item_status(self, queue_id: str, status: str, autosave: bool = True) -> None:
        for item in self.data["experiment_queue"]:
            if item.get("queue_id") == queue_id:
                item["status"] = status
                break
        if autosave:
            self.save()

    def update_bandit_arm(self, arm_name: str, reward: float, autosave: bool = True) -> dict[str, Any]:
        """Track empirical UCB1/bandit performance per hypothesis mutation family."""
        arms = self.data.setdefault("bandit_stats", {})
        stat = arms.setdefault(arm_name, {"pulls": 0, "total_reward": 0.0, "mean_reward": 0.0, "best_reward": float("-inf")})
        stat["pulls"] += 1
        stat["total_reward"] += float(reward)
        stat["mean_reward"] = stat["total_reward"] / stat["pulls"]
        if stat["pulls"] == 1 or float(reward) > float(stat["best_reward"]):
            stat["best_reward"] = float(reward)
        if autosave:
            self.save()
        return stat

    def summary(self) -> dict[str, Any]:
        best = self.get_current_best_checkpoint()
        return {
            "total_experiments": len(self.data["experiments"]),
            "accepted_improvements": len(self.data["accepted_improvements"]),
            "rejected_hypotheses": len(self.data["rejected_hypotheses"]),
            "active_bottlenecks": len(self.get_active_bottlenecks()),
            "linked_papers": len(self.data["linked_papers"]),
            "mathematical_discoveries": len(self.data["mathematical_discoveries"]),
            "registered_checkpoints": len(self.data["rollback_checkpoints"]),
            "pending_queue_items": sum(
                1 for x in self.data["experiment_queue"] if x.get("status") == "pending"
            ),
            "current_best_checkpoint": best.get("checkpoint_id") if best else None,
            "current_best_dev_val_loss": best.get("dev_val_loss") if best else None,
        }
