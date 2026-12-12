"""Read-only genuine data loader for the Project GENESIS Research Control Centre.

STRICT SCIENTIFIC INTEGRITY:
- Reads ONLY real recorded data from `experiments/ledger.jsonl`,
  `experiments/research_memory.json`, `research/research_db.json`,
  `experiments/guardrail_audit.jsonl`, and `runs/**/metrics.jsonl`.
- NEVER fabricates, simulates, or injects placeholder experiment results.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from genesis.benchmark.ledger import ExperimentLedger, LedgerEntry


class DashboardDataLoader:
    """Aggregates real experiment, memory, literature, and training-log telemetry."""

    def __init__(self, workspace_root: str | Path) -> None:
        self.root = Path(workspace_root).resolve()
        self.ledger_path = self.root / "experiments" / "ledger.jsonl"
        self.memory_path = self.root / "experiments" / "research_memory.json"
        self.audit_path = self.root / "experiments" / "guardrail_audit.jsonl"
        self.research_db_path = self.root / "research" / "research_db.json"
        self.runs_dir = self.root / "runs"

    def load_ledger(self) -> Dict[str, Any]:
        if not self.ledger_path.is_file():
            return {
                "exists": False,
                "path": str(self.ledger_path),
                "integrity_ok": True,
                "integrity_errors": [],
                "entries": [],
            }
        ledger = ExperimentLedger(self.ledger_path)
        ok, errors = ledger.verify_integrity()
        entries: List[Dict[str, Any]] = []
        try:
            for e in ledger.load_all(verify=False):
                entries.append(e.to_dict())
        except Exception as exc:
            ok = False
            errors.append(str(exc))
        return {
            "exists": True,
            "path": str(self.ledger_path),
            "integrity_ok": ok,
            "integrity_errors": errors,
            "entries": entries,
        }

    def load_memory(self) -> Dict[str, Any]:
        if not self.memory_path.is_file():
            return {
                "exists": False,
                "path": str(self.memory_path),
                "experiments": [],
                "accepted_improvements": [],
                "rejected_hypotheses": [],
                "bottlenecks": [],
                "linked_papers": {},
                "mathematical_discoveries": [],
                "rollback_checkpoints": [],
                "experiment_queue": [],
                "bandit_stats": {},
            }
        try:
            data = json.loads(self.memory_path.read_text(encoding="utf-8"))
            data["exists"] = True
            data["path"] = str(self.memory_path)
            return data
        except Exception as exc:
            return {"exists": True, "error": str(exc), "path": str(self.memory_path)}

    def load_research_db(self) -> Dict[str, Any]:
        if not self.research_db_path.is_file():
            return {"exists": False, "path": str(self.research_db_path), "items": []}
        try:
            raw = json.loads(self.research_db_path.read_text(encoding="utf-8"))
            items: List[Dict[str, Any]] = []
            if isinstance(raw, list):
                items = [x for x in raw if isinstance(x, dict)]
            elif isinstance(raw, dict):
                for key in ("papers", "methods", "entries", "items"):
                    val = raw.get(key)
                    if isinstance(val, list):
                        items.extend(x for x in val if isinstance(x, dict))
                if not items:
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            item = dict(v)
                            item.setdefault("id", k)
                            items.append(item)
            return {"exists": True, "path": str(self.research_db_path), "count": len(items), "items": items}
        except Exception as exc:
            return {"exists": True, "error": str(exc), "items": []}

    def load_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.audit_path.is_file():
            return []
        rows: List[Dict[str, Any]] = []
        with self.audit_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    try:
                        rows.append(json.loads(s))
                    except json.JSONDecodeError:
                        pass
        return rows[-limit:]

    def load_run_curves(self, max_runs: int = 12) -> List[Dict[str, Any]]:
        """Read real step-by-step telemetry from `runs/**/metrics.jsonl`."""
        if not self.runs_dir.is_dir():
            return []
        metric_files = sorted(
            self.runs_dir.rglob("metrics.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:max_runs]
        runs: List[Dict[str, Any]] = []
        for mp in metric_files:
            train_pts = []
            val_pts = []
            last_event: Dict[str, Any] = {}
            with mp.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        ev = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    last_event = ev
                    t_sec = ev.get("elapsed_train_wall_sec", ev.get("wall_clock_sec", 0.0))
                    step = ev.get("step", 0)
                    if "train_loss" in ev and ev["train_loss"] is not None:
                        train_pts.append({"step": step, "wall_sec": t_sec, "loss": ev["train_loss"]})
                    if "dev_val_loss" in ev and ev["dev_val_loss"] is not None:
                        val_pts.append({"step": step, "wall_sec": t_sec, "loss": ev["dev_val_loss"]})
            runs.append(
                {
                    "run_name": mp.parent.name,
                    "run_dir": str(mp.parent),
                    "train_points": train_pts[-200:],
                    "val_points": val_pts[-200:],
                    "last_event": last_event,
                }
            )
        return runs

    def build_leaderboard(self, entries: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Group recorded experiments by (model_version, optimizer, mechanism_version) vs baselines."""
        if not entries:
            return {"groups": [], "best_baseline_val_loss": None, "best_baseline_ttt_sec": None}

        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for e in entries:
            opt = (e.get("extra") or {}).get("optimizer", "unknown")
            key = f"{e.get('model_version', '?')} | {opt} | {e.get('mechanism_version', 'none')}"
            grouped[key].append(e)

        # Find best baseline (status == "baseline")
        baselines = [e for e in entries if e.get("status") == "baseline"]
        finite_base_vl = [float(e["val_loss"]) for e in baselines if isinstance(e.get("val_loss"), (int, float)) and math.isfinite(e["val_loss"])]
        finite_base_ttt = [float(e["time_to_target_quality_sec"]) for e in baselines if isinstance(e.get("time_to_target_quality_sec"), (int, float)) and e["time_to_target_quality_sec"] > 0]
        best_base_vl = min(finite_base_vl) if finite_base_vl else None
        best_base_ttt = min(finite_base_ttt) if finite_base_ttt else None

        groups_out: List[Dict[str, Any]] = []
        for key, rows in grouped.items():
            vls = [float(r["val_loss"]) for r in rows if isinstance(r.get("val_loss"), (int, float)) and math.isfinite(r["val_loss"])]
            bpbs = [float(r["bpb"]) for r in rows if isinstance(r.get("bpb"), (int, float)) and math.isfinite(r["bpb"])]
            raccs = [float(r["reasoning_accuracy"]) for r in rows if isinstance(r.get("reasoning_accuracy"), (int, float)) and math.isfinite(r["reasoning_accuracy"])]
            tps = [float(r["tokens_per_sec"]) for r in rows if isinstance(r.get("tokens_per_sec"), (int, float)) and math.isfinite(r["tokens_per_sec"])]
            vrams = [float(r["peak_vram_mb"]) for r in rows if isinstance(r.get("peak_vram_mb"), (int, float)) and math.isfinite(r["peak_vram_mb"])]
            ttts = [float(r["time_to_target_quality_sec"]) for r in rows if isinstance(r.get("time_to_target_quality_sec"), (int, float)) and r["time_to_target_quality_sec"] > 0]
            durs = [float(r["train_duration_sec"]) for r in rows if isinstance(r.get("train_duration_sec"), (int, float))]
            toks = [int(r["train_tokens"]) for r in rows if isinstance(r.get("train_tokens"), (int, float))]

            mean_vl = sum(vls) / len(vls) if vls else None
            mean_ttt = sum(ttts) / len(ttts) if ttts else None
            speedup = (best_base_ttt / mean_ttt) if (best_base_ttt and mean_ttt and mean_ttt > 0) else None
            val_delta = (best_base_vl - mean_vl) if (best_base_vl is not None and mean_vl is not None) else None

            first = rows[0]
            groups_out.append(
                {
                    "group_key": key,
                    "model_version": first.get("model_version"),
                    "optimizer": (first.get("extra") or {}).get("optimizer", "-"),
                    "mechanism_version": first.get("mechanism_version"),
                    "status": first.get("status"),
                    "n_runs": len(rows),
                    "param_count": first.get("param_count"),
                    "mean_val_loss": round(mean_vl, 4) if mean_vl is not None else None,
                    "mean_bpb": round(sum(bpbs) / len(bpbs), 4) if bpbs else None,
                    "mean_reasoning_acc": round(sum(raccs) / len(raccs), 4) if raccs else None,
                    "mean_tokens_per_sec": round(sum(tps) / len(tps), 1) if tps else None,
                    "mean_peak_vram_mb": round(sum(vrams) / len(vrams), 1) if vrams else None,
                    "mean_train_sec": round(sum(durs) / len(durs), 2) if durs else None,
                    "mean_train_tokens": int(sum(toks) / len(toks)) if toks else None,
                    "mean_ttt_sec": round(mean_ttt, 2) if mean_ttt is not None else None,
                    "speedup_vs_baseline": round(speedup, 3) if speedup is not None else None,
                    "val_loss_gain_vs_baseline": round(val_delta, 4) if val_delta is not None else None,
                }
            )

        groups_out.sort(key=lambda g: g["mean_val_loss"] if g["mean_val_loss"] is not None else float("inf"))
        return {
            "groups": groups_out,
            "best_baseline_val_loss": round(best_base_vl, 4) if best_base_vl is not None else None,
            "best_baseline_ttt_sec": round(best_base_ttt, 2) if best_base_ttt is not None else None,
        }

    def build_overview(self) -> Dict[str, Any]:
        ledger = self.load_ledger()
        memory = self.load_memory()
        research_db = self.load_research_db()
        entries = ledger["entries"]

        total_gpu_sec = sum(float(e.get("train_duration_sec") or 0.0) for e in entries)
        total_cost = sum(float(e.get("est_compute_cost") or 0.0) for e in entries)
        status_counts: Dict[str, int] = defaultdict(int)
        for e in entries:
            status_counts[str(e.get("status", "unknown"))] += 1

        valid_entries = [
            e for e in entries
            if isinstance(e.get("val_loss"), (int, float)) and math.isfinite(e["val_loss"])
        ]
        best_entry = min(valid_entries, key=lambda e: float(e["val_loss"])) if valid_entries else None

        pending_queue = [
            q for q in memory.get("experiment_queue", [])
            if q.get("status") == "pending"
        ]
        active_bottlenecks = [
            b for b in memory.get("bottlenecks", [])
            if not b.get("resolved", False)
        ]

        return {
            "has_real_experiments": len(entries) > 0,
            "total_experiments": len(entries),
            "status_counts": dict(status_counts),
            "ledger_integrity_ok": ledger["integrity_ok"],
            "ledger_integrity_errors": ledger["integrity_errors"],
            "total_gpu_hours": round(total_gpu_sec / 3600.0, 5),
            "total_est_cost_usd": round(total_cost, 4),
            "best_experiment": best_entry,
            "best_architecture": best_entry.get("model_version") if best_entry else None,
            "best_mechanism": best_entry.get("mechanism_version") if best_entry else None,
            "best_val_loss": round(float(best_entry["val_loss"]), 4) if best_entry else None,
            "best_reasoning_acc": round(float(best_entry["reasoning_accuracy"]), 4) if best_entry else None,
            "model_generation": len(memory.get("accepted_improvements", [])),
            "accepted_improvements_count": len(memory.get("accepted_improvements", [])),
            "rejected_hypotheses_count": len(memory.get("rejected_hypotheses", [])),
            "discoveries_count": len(memory.get("mathematical_discoveries", [])),
            "active_bottlenecks_count": len(active_bottlenecks),
            "pending_hypotheses_count": len(pending_queue),
            "current_hypothesis": pending_queue[0] if pending_queue else None,
            "literature_count": research_db.get("count", 0),
            "reproducible_commands": {
                "smoke_test": "py -3.12 colab/run_experiment.py --mode smoke --preset tiny --max-steps 10 --device cpu",
                "baselines": "py -3.12 colab/run_experiment.py --mode baseline --preset 10m --optimizer both --max-steps 400",
                "genesis_spore": "py -3.12 colab/run_experiment.py --mode experiment --arch genesis --preset 10m --optimizer muon --mechanism genesis_spore",
                "autonomy_loop": "py -3.12 colab/run_experiment.py --mode autonomy --preset 10m --max-cycles 5 --max-gpu-hours 1.0",
                "amd_gpu_check": "py -3.12 -m genesis.inference.verify_amd_gpu",
                "colab_notebook": "colab/genesis_colab_trainer.ipynb",
            },
        }
