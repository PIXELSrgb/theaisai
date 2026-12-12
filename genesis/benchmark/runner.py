"""Independent CLI runner for Project GENESIS benchmarking and ledger analysis.

Usage examples:
  # Evaluate a checkpoint on dev_val:
  python -m genesis.benchmark.runner --checkpoint runs/exp1/checkpoint_best.pt --data-dir data/synth

  # Evaluate on locked_eval (requires explicit safeguard opt-in + audit log):
  python -m genesis.benchmark.runner --checkpoint runs/exp1/checkpoint_best.pt \\
      --split locked_eval --allow-locked-eval --audit-reason "Final milestone eval"

  # Print reproducible leaderboard and multi-seed comparison tables from ledger:
  python -m genesis.benchmark.runner --leaderboard --ledger-path experiments/ledger.jsonl
  python -m genesis.benchmark.runner --compare-baseline adamw --compare-candidate muon
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from genesis.benchmark.evaluator import (
    EvaluationReport,
    IndependentEvaluator,
    LockedEvalAccessError,
    build_ledger_entry_from_eval,
)
from genesis.benchmark.ledger import (
    VALID_STATUSES,
    ExperimentLedger,
    compare_groups,
    format_comparison_markdown,
    format_leaderboard_markdown,
    full_statistical_report,
)
from genesis.benchmark.procedural_tasks import ALL_CATEGORIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m genesis.benchmark.runner",
        description="Project GENESIS Independent Benchmarking & Statistical Ledger CLI",
    )

    # Checkpoint evaluation arguments
    eval_grp = parser.add_argument_group("Checkpoint Evaluation")
    eval_grp.add_argument("--checkpoint", type=str, default=None, help="Path to saved model checkpoint (.pt)")
    eval_grp.add_argument("--tokenizer", type=str, default=None, help="Path to BPETokenizer JSON (auto-detected if sibling)")
    eval_grp.add_argument("--data-dir", type=str, default=None, help="Path to partitioned dataset directory (contains manifest.json)")
    eval_grp.add_argument("--split", type=str, default="dev_val", choices=["dev_val", "locked_eval"], help="Evaluation partition")
    eval_grp.add_argument(
        "--allow-locked-eval",
        action="store_true",
        help="Explicit safeguard opt-in required to evaluate on locked_eval (writes audit log).",
    )
    eval_grp.add_argument("--audit-reason", type=str, default="", help="Reason logged when accessing locked_eval")
    eval_grp.add_argument("--audit-log", type=str, default="experiments/locked_eval_audit.jsonl", help="Audit log path for locked_eval")
    eval_grp.add_argument(
        "--categories",
        type=str,
        default="all",
        help="Comma-separated procedural categories or 'all'",
    )
    eval_grp.add_argument("--tasks-per-category", type=int, default=6, help="Procedural tasks per category")
    eval_grp.add_argument(
        "--scoring-mode",
        type=str,
        default="both",
        choices=["both", "loglikelihood", "generation"],
        help="Procedural scoring mode",
    )
    eval_grp.add_argument("--max-batches", type=int, default=50, help="Max LM validation batches")
    eval_grp.add_argument("--batch-size", type=int, default=8, help="LM evaluation batch size")
    eval_grp.add_argument("--seq-len", type=int, default=None, help="Override sequence length for LM eval")
    eval_grp.add_argument("--max-new-tokens", type=int, default=32, help="Max new tokens for free-form generation")
    eval_grp.add_argument("--speed-tokens", type=int, default=48, help="Tokens generated to profile inference TPS")
    eval_grp.add_argument("--device", type=str, default=None, help="Target torch device (e.g. 'cuda', 'cpu')")
    eval_grp.add_argument("--output-json", type=str, default=None, help="Save JSON evaluation report to path")
    eval_grp.add_argument("--output-md", type=str, default=None, help="Save Markdown evaluation report to path")

    # Ledger recording & statistical comparison arguments
    led_grp = parser.add_argument_group("Experiment Ledger & Statistical Comparison")
    led_grp.add_argument("--ledger-path", type=str, default="experiments/ledger.jsonl", help="Path to append-only ledger JSONL")
    led_grp.add_argument("--record-ledger", action="store_true", help="Append genuine evaluation result to ledger")
    led_grp.add_argument("--model-version", type=str, default=None, help="Override model_version for ledger entry")
    led_grp.add_argument("--mechanism-version", type=str, default=None, help="Override mechanism_version for ledger entry")
    led_grp.add_argument("--dataset-version", type=str, default="unknown", help="Dataset version tag for ledger entry")
    led_grp.add_argument("--status", type=str, default="baseline", choices=list(VALID_STATUSES), help="Ledger entry status")
    led_grp.add_argument("--notes", type=str, default="", help="Free-form notes for ledger entry")
    led_grp.add_argument("--leaderboard", action="store_true", help="Print reproducible ledger leaderboard")
    led_grp.add_argument("--sort-by", type=str, default="val_loss", help="Metric to sort leaderboard by")
    led_grp.add_argument("--compare-baseline", type=str, default=None, help="Baseline mechanism_version filter for multi-seed comparison")
    led_grp.add_argument("--compare-candidate", type=str, default=None, help="Candidate mechanism_version filter for multi-seed comparison")
    led_grp.add_argument("--full-report", action="store_true", help="Print all 5 controlled comparison axes as JSON")
    led_grp.add_argument("--verify-ledger", action="store_true", help="Verify append-only ledger schema and SHA-256 hash chain")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ledger = ExperimentLedger(args.ledger_path)
    did_action = False

    if args.verify_ledger:
        did_action = True
        ok, errors = ledger.verify_integrity()
        if ok:
            entries = ledger.load_all()
            print(f"[OK] Ledger verified cleanly ({len(entries)} entries): {args.ledger_path}")
        else:
            print(f"[ERROR] Ledger integrity check failed ({len(errors)} issues):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 2

    if args.checkpoint is not None:
        did_action = True
        cats: Optional[List[str]]
        if args.categories.strip().lower() == "all":
            cats = list(ALL_CATEGORIES)
        else:
            cats = [c.strip() for c in args.categories.split(",") if c.strip()]

        evaluator = IndependentEvaluator(
            device=args.device,
            audit_log_path=args.audit_log,
        )
        try:
            report: EvaluationReport = evaluator.evaluate(
                checkpoint_path=args.checkpoint,
                tokenizer_path=args.tokenizer,
                data_dir=args.data_dir,
                split=args.split,
                allow_locked_eval=args.allow_locked_eval,
                categories=cats,
                tasks_per_category=args.tasks_per_category,
                scoring_mode=args.scoring_mode,
                max_batches=args.max_batches,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                generation_max_new_tokens=args.max_new_tokens,
                benchmark_speed_tokens=args.speed_tokens,
                audit_reason=args.audit_reason,
            )
        except LockedEvalAccessError as exc:
            print(f"[BLOCKED] {exc}", file=sys.stderr)
            return 3

        md = report.format_markdown()
        print(md)

        if args.output_json:
            report.save(args.output_json)
            print(f"\nSaved JSON report -> {args.output_json}")
        if args.output_md:
            out_md = Path(args.output_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md + "\n", encoding="utf-8")
            print(f"Saved Markdown report -> {args.output_md}")

        if args.record_ledger:
            entry = build_ledger_entry_from_eval(
                report,
                model_version=args.model_version,
                mechanism_version=args.mechanism_version,
                dataset_version=args.dataset_version,
                status=args.status,
                notes=args.notes,
            )
            ledger.append(entry)
            print(f"Recorded immutable ledger entry {entry.experiment_id} -> {args.ledger_path}")

    if args.leaderboard:
        did_action = True
        entries = ledger.load_all()
        md_table = format_leaderboard_markdown(entries, sort_by=args.sort_by)
        print("\n## Experiment Leaderboard\n")
        print(md_table)
        if args.output_md and args.checkpoint is None:
            out_md = Path(args.output_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(md_table + "\n", encoding="utf-8")

    if args.compare_baseline and args.compare_candidate:
        did_action = True
        entries = ledger.load_all()
        base_entries = [e for e in entries if e.mechanism_version == args.compare_baseline]
        cand_entries = [e for e in entries if e.mechanism_version == args.compare_candidate]
        comp = compare_groups(
            base_entries,
            cand_entries,
            baseline_label=args.compare_baseline,
            candidate_label=args.compare_candidate,
        )
        md_comp = format_comparison_markdown(comp)
        print("\n" + md_comp)
        if args.output_json and args.checkpoint is None:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
        if args.output_md and args.checkpoint is None:
            Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_md).write_text(md_comp + "\n", encoding="utf-8")

    if args.full_report:
        did_action = True
        entries = ledger.load_all()
        rep = full_statistical_report(entries)
        print(json.dumps(rep, indent=2))
        if args.output_json and args.checkpoint is None:
            Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    if not did_action:
        parser.print_help()
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
