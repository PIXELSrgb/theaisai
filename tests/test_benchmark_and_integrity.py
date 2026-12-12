"""Verification tests for independent benchmarks, ledger math, and guardrails.

Covers:
- Procedural task generator across all 13 intelligence categories:
  100% determinism, zero overlap across train/dev/locked namespaces,
  locked namespace safeguard, verifier pass/fail correctness & edge cases,
  restricted AST Python sandbox safety, and all diagnostic probes
- Append-only ExperimentLedger: schema validation, SHA-256 hash-chain tamper
  detection, multi-seed summary & Welch t-test cross-checked directly against
  scipy.stats, bootstrap p-value, and all 5 controlled comparison axes
- GuardrailEnforcer & ResearchMemory: immutable frozen limits, tighten-only
  enforcement, read-only protection of benchmark/guardrails/ledger, locked_eval
  and train-only self-improvement namespace isolation, tamper hash detection,
  budget ceilings, emergency stop triggers, and memory persistence/dedup
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import List

import pytest
from scipy import stats as scipy_stats

from genesis.autonomy.guardrails import (
    BudgetExceededError,
    EmergencyStopTriggered,
    GuardrailEnforcer,
    GuardrailLimits,
    IntegrityTamperError,
    ReadOnlyViolationError,
    SandboxViolationError,
    SplitLeakageError,
)
from genesis.autonomy.memory import ResearchMemory, canonical_hypothesis_signature
from genesis.benchmark.ledger import (
    ExperimentLedger,
    LedgerEntry,
    LedgerIntegrityError,
    bootstrap_p_value,
    compare_at_equal_compute_cost,
    compare_at_equal_tokens,
    compare_at_equal_wall_clock,
    compare_groups,
    compare_time_to_target_quality,
    compare_vram_at_comparable_quality,
    full_statistical_report,
    summarize_samples,
    welch_t_test,
)
from genesis.benchmark.procedural_tasks import (
    ALL_CATEGORIES,
    LockedNamespaceError,
    SafeEvalError,
    check_benchmark_contamination,
    compute_calibration_metrics,
    compute_catastrophic_forgetting,
    compute_consistency_metrics,
    compute_hallucination_rate,
    compute_memorization_generalization_gap,
    compute_repetition_metrics,
    derive_task_seed,
    generate_benchmark_suite,
    generate_tasks,
    safe_eval_python_snippet,
    summarize_verification_results,
    verify_prediction,
    verify_zero_namespace_overlap,
)


# ======================================================================
# 1. Procedural Tasks, Verifiers & Diagnostic Probes Tests
# ======================================================================


class TestProceduralTasksAndVerifiers:
    def test_all_13_categories_deterministic_and_zero_namespace_overlap(self) -> None:
        assert len(ALL_CATEGORIES) == 13

        # Locked namespace MUST raise without explicit allow_locked=True
        with pytest.raises(LockedNamespaceError):
            generate_benchmark_suite(namespace="locked", tasks_per_category=2, allow_locked=False)

        train_a = generate_benchmark_suite(namespace="train", tasks_per_category=4, base_seed=7)
        train_b = generate_benchmark_suite(namespace="train", tasks_per_category=4, base_seed=7)
        dev_tasks = generate_benchmark_suite(namespace="dev", tasks_per_category=4, base_seed=7)
        locked_tasks = generate_benchmark_suite(
            namespace="locked", tasks_per_category=4, base_seed=7, allow_locked=True
        )

        # 100% deterministic across repeated generation
        assert [t.to_dict() for t in train_a] == [t.to_dict() for t in train_b]

        # Every category represented in every namespace
        for suite in (train_a, dev_tasks, locked_tasks):
            present_cats = {t.category for t in suite}
            assert present_cats == set(ALL_CATEGORIES)

        # Strict zero overlap across all 3 namespace pairs
        ov_td = verify_zero_namespace_overlap(train_a, dev_tasks)
        ov_tl = verify_zero_namespace_overlap(train_a, locked_tasks)
        ov_dl = verify_zero_namespace_overlap(dev_tasks, locked_tasks)
        assert ov_td["zero_overlap"] is True, ov_td
        assert ov_tl["zero_overlap"] is True, ov_tl
        assert ov_dl["zero_overlap"] is True, ov_dl

        # Derived seeds strictly distinct across namespaces
        s_tr = derive_task_seed("train", "basic_math", 1, 0, 0)
        s_dv = derive_task_seed("dev", "basic_math", 1, 0, 0)
        s_lk = derive_task_seed("locked", "basic_math", 1, 0, 0)
        assert len({s_tr, s_dv, s_lk}) == 3

    def test_verifiers_accept_reference_and_reject_corrupted_across_all_13_categories(self) -> None:
        dev_tasks = generate_benchmark_suite(namespace="dev", tasks_per_category=3, base_seed=19)
        pass_results = []
        fail_results = []

        for task in dev_tasks:
            # Generator's own reference answer must pass verifier across all 13 categories
            res_good = verify_prediction(task, task.reference_answer)
            assert res_good.passed is True, (
                f"Reference answer failed verifier for {task.category} ({task.verifier_type}): "
                f"expected={task.reference_answer!r}, details={res_good.details}"
            )
            assert res_good.score >= 0.55
            pass_results.append(res_good)

            # Obviously wrong / collapsed prediction must fail
            if task.verifier_type == "language_coherence":
                bad_pred = "repeat repeat repeat repeat repeat repeat repeat repeat repeat repeat"
            elif task.verifier_type == "uncertainty" and not task.metadata.get("answerable", True):
                bad_pred = "The answer is definitely 987654321."
            else:
                bad_pred = "ZZZ_COMPLETELY_WRONG_OUTPUT_999999999"

            res_bad = verify_prediction(task, bad_pred)
            assert res_bad.passed is False, (
                f"Wrong prediction unexpectedly passed for {task.category} ({task.verifier_type}): "
                f"bad={bad_pred!r}, expected={task.reference_answer!r}"
            )
            fail_results.append(res_bad)

        summary = summarize_verification_results(pass_results, dev_tasks)
        assert summary["overall_accuracy"] == 1.0
        assert summary["total_tasks"] == len(dev_tasks)

    def test_safe_python_ast_sandbox(self) -> None:
        # Valid safe snippet executes deterministically and captures stdout
        code = "total = 0\nfor i in range(1, 6):\n    total += i * i\nprint(total)\n"
        out = safe_eval_python_snippet(code)
        assert out == "55"

        # Dangerous code must be rejected with SafeEvalError
        unsafe_snippets = [
            "import os\nresult = os.listdir('.')",
            "result = __import__('sys').version",
            "result = open('secret.txt').read()",
            "while True:\n    x = 1\nresult = x",
        ]
        for bad in unsafe_snippets:
            with pytest.raises(SafeEvalError):
                safe_eval_python_snippet(bad)

    def test_diagnostic_probes_contamination_calibration_forgetting_repetition(self) -> None:
        dev_tasks = generate_tasks("reading_comprehension", namespace="dev", count=4, base_seed=3)
        # Clean corpus -> 0 contamination
        clean_rep = check_benchmark_contamination(dev_tasks, ["completely unrelated text about astrophysics"])
        assert clean_rep["contaminated_count"] == 0
        # Leaked prompt -> detected
        leaked_rep = check_benchmark_contamination(dev_tasks, [dev_tasks[0].prompt + " " + dev_tasks[0].reference_answer])
        assert leaked_rep["contaminated_count"] >= 1

        # Calibration ECE: perfectly calibrated -> 0.0; wildly overconfident -> high ECE
        cal_perf = compute_calibration_metrics([1.0, 1.0, 0.0, 0.0], [True, True, False, False])
        assert cal_perf["ece"] == 0.0 and cal_perf["brier_score"] == 0.0
        cal_bad = compute_calibration_metrics([0.95, 0.95, 0.95, 0.95], [False, False, False, False])
        assert cal_bad["ece"] >= 0.9 and cal_bad["overconfidence"] >= 0.9

        # Repetition collapse probe
        rep = compute_repetition_metrics(["the cat sat on the mat " * 10])
        assert rep["collapse_rate"] == 1.0

        # Catastrophic forgetting probe
        pre = [verify_prediction(t, t.reference_answer) for t in dev_tasks]
        post = [
            verify_prediction(t, t.reference_answer if i < 2 else "WRONG_XYZ")
            for i, t in enumerate(dev_tasks)
        ]
        fg = compute_catastrophic_forgetting(pre, post)
        assert fg["pre_accuracy"] == 1.0
        assert fg["post_accuracy"] == 0.5
        assert fg["forgetting_rate"] == 0.5
        assert fg["regression_count"] == 2

        # Consistency & hallucination & generalization gap probes
        cons_tasks = generate_tasks("consistency", namespace="dev", count=4, base_seed=5)
        cons_res = [verify_prediction(t, t.reference_answer) for t in cons_tasks]
        cm = compute_consistency_metrics(cons_res, cons_tasks)
        assert cm["consistency_accuracy"] == 1.0

        unc_tasks = generate_tasks("uncertainty_calibration", namespace="dev", count=6, base_seed=5)
        unc_res = [verify_prediction(t, t.reference_answer) for t in unc_tasks]
        hm = compute_hallucination_rate(unc_res, unc_tasks)
        assert hm["unanswerable_hallucination_rate"] == 0.0

        gap = compute_memorization_generalization_gap(pre, post)
        assert gap["generalization_gap"] == 0.5


# ======================================================================
# 2. Immutable Append-Only Ledger & Statistical Comparison Math Tests
# ======================================================================


def _make_entry(
    *,
    model_version: str = "baseline_transformer:10m",
    mechanism_version: str = "adamw",
    seed: int = 42,
    val_loss: float = 3.20,
    train_duration_sec: float = 600.0,
    train_tokens: int = 10_000_000,
    time_to_target: float | None = 550.0,
    reasoning_accuracy: float = 0.45,
    peak_vram_mb: float = 4096.0,
    est_compute_cost: float = 0.05,
    status: str = "baseline",
) -> LedgerEntry:
    return LedgerEntry(
        model_version=model_version,
        mechanism_version=mechanism_version,
        git_commit="abc1234",
        gpu_model="NVIDIA T4",
        param_count=10_000_000,
        dataset_version="synthetic:v1",
        seed=seed,
        train_duration_sec=train_duration_sec,
        train_tokens=train_tokens,
        tokens_per_sec=train_tokens / max(train_duration_sec, 1e-6),
        train_loss=val_loss - 0.1,
        val_loss=val_loss,
        perplexity=2.71828 ** val_loss,
        bpb=val_loss / 2.5,
        reasoning_accuracy=reasoning_accuracy,
        peak_vram_mb=peak_vram_mb,
        est_compute_cost=est_compute_cost,
        inference_tps=120.0,
        time_to_target_quality_sec=time_to_target,
        status=status,
        notes="unit test record",
    )


class TestLedgerAndStatisticalMath:
    def test_append_only_hash_chain_and_tamper_detection(self, tmp_path: Path) -> None:
        ledger_file = tmp_path / "ledger.jsonl"
        ledger = ExperimentLedger(ledger_file)

        e1 = ledger.append(_make_entry(seed=1, val_loss=3.40))
        e2 = ledger.append(_make_entry(seed=2, val_loss=3.35))
        assert e1.prev_hash == ExperimentLedger.GENESIS_HASH
        assert e2.prev_hash == e1.entry_hash

        ok, errs = ledger.verify_integrity()
        assert ok is True and errs == []
        loaded = ledger.load_all(verify=True)
        assert len(loaded) == 2

        # Tamper with val_loss in line 1 -> MUST be caught!
        lines = ledger_file.read_text(encoding="utf-8").splitlines()
        row0 = json.loads(lines[0])
        row0["val_loss"] = 1.00  # fabricated metric!
        lines[0] = json.dumps(row0, sort_keys=True)
        ledger_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        ok_after, errs_after = ledger.verify_integrity()
        assert ok_after is False
        assert any("tampering" in e.lower() or "mismatch" in e.lower() for e in errs_after)
        with pytest.raises(LedgerIntegrityError):
            ledger.load_all(verify=True)

    def test_invalid_ledger_entry_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid status"):
            _make_entry(status="fabricated")
        with pytest.raises(ValueError):
            _make_entry(train_tokens=-1)

    def test_statistical_math_matches_scipy_exact(self) -> None:
        a = [3.50, 3.45, 3.55, 3.48, 3.52]
        b = [3.10, 3.05, 3.15, 3.12, 3.08]

        s_a = summarize_samples(a)
        assert pytest.approx(s_a["mean"], abs=1e-5) == 3.50
        expected_std = float(scipy_stats.tstd(a))
        assert pytest.approx(s_a["std"], abs=1e-5) == expected_std

        wt = welch_t_test(a, b)
        sp = scipy_stats.ttest_ind(b, a, equal_var=False)
        assert pytest.approx(wt["t_stat"], abs=1e-4) == float(sp.statistic)
        assert pytest.approx(wt["p_value"], abs=1e-5) == float(sp.pvalue)
        assert pytest.approx(wt["df"], abs=1e-3) == float(sp.df)
        assert wt["significant_p05"] is True

        bp_diff = bootstrap_p_value(a, b, n_resamples=1000, seed=42)
        bp_same = bootstrap_p_value(a, a, n_resamples=500, seed=42)
        assert bp_diff is not None and bp_diff < 0.05
        assert bp_same is not None and bp_same > 0.5

    def test_five_controlled_comparison_axes(self) -> None:
        base_entries: List[LedgerEntry] = [
            _make_entry(mechanism_version="muon", seed=s, val_loss=3.40 + 0.01 * s, train_duration_sec=600.0, time_to_target=500.0, status="baseline")
            for s in (1, 2, 3)
        ]
        cand_entries: List[LedgerEntry] = [
            _make_entry(model_version="genesis:10m", mechanism_version="genesis_spore", seed=s, val_loss=3.10 + 0.01 * s, train_duration_sec=600.0, time_to_target=250.0, reasoning_accuracy=0.60, status="accepted")
            for s in (1, 2, 3)
        ]
        all_entries = base_entries + cand_entries

        cg = compare_groups(base_entries, cand_entries, "muon", "genesis_spore")
        assert cg["metrics"]["val_loss"]["improved"] is True
        assert cg["metrics"]["val_loss"]["welch_t_test"]["significant_p05"] is True
        assert pytest.approx(cg["metrics"]["time_to_target_quality_sec"]["speedup_ratio"], rel=1e-3) == 2.0

        eq_wall = compare_at_equal_wall_clock(all_entries)
        assert len(eq_wall) == 1
        assert eq_wall[0]["groups"][0]["group"] == "genesis:10m | genesis_spore"

        eq_tok = compare_at_equal_tokens(all_entries)
        assert len(eq_tok) == 1

        ttq = compare_time_to_target_quality(all_entries)
        assert ttq["best_baseline_group"] == "baseline_transformer:10m | muon"
        cand_row = [g for g in ttq["groups"] if g["group"] == "genesis:10m | genesis_spore"][0]
        assert pytest.approx(cand_row["speedup_vs_best_baseline"], rel=1e-3) == 2.0

        assert len(compare_at_equal_compute_cost(all_entries)) == 1
        assert len(compare_vram_at_comparable_quality(all_entries, tolerance_ratio=0.25)) >= 1
        full = full_statistical_report(all_entries)
        assert "time_to_target_quality" in full and "equal_wall_clock" in full


# ======================================================================
# 3. Guardrails & Autonomous Research Memory Integrity Tests
# ======================================================================


class TestGuardrailsAndResearchMemory:
    def _make_isolated_workspace(self, tmp_path: Path) -> Path:
        ws = tmp_path / "ws"
        (ws / "genesis" / "benchmark").mkdir(parents=True)
        (ws / "genesis" / "autonomy").mkdir(parents=True)
        (ws / "experiments").mkdir(parents=True)
        (ws / "genesis" / "benchmark" / "ledger.py").write_text("# protected benchmark\n", encoding="utf-8")
        (ws / "genesis" / "autonomy" / "guardrails.py").write_text("# protected guardrails\n", encoding="utf-8")
        return ws

    def test_readonly_sandbox_split_isolation_and_tamper_enforcement(self, tmp_path: Path) -> None:
        ws = self._make_isolated_workspace(tmp_path)
        enforcer = GuardrailEnforcer(
            workspace_root=ws,
            limits=GuardrailLimits(max_gpu_hours=1.0, max_run_minutes=10.0, max_experiments=3, max_estimated_cost_usd=5.0),
            gpu_name="NVIDIA T4",
        )

        # Immutable frozen limits: tightening allowed, loosening strictly forbidden
        enforcer.tighten_limits(GuardrailLimits(max_gpu_hours=0.5, max_run_minutes=5.0, max_experiments=2, max_estimated_cost_usd=2.0))
        with pytest.raises(ReadOnlyViolationError):
            enforcer.tighten_limits(GuardrailLimits(max_gpu_hours=2.0, max_run_minutes=5.0, max_experiments=2, max_estimated_cost_usd=2.0))

        # Protected paths cannot be written
        with pytest.raises(ReadOnlyViolationError):
            enforcer.assert_path_writable(ws / "genesis" / "benchmark" / "ledger.py")
        with pytest.raises(ReadOnlyViolationError):
            enforcer.assert_path_writable(ws / "genesis" / "autonomy" / "guardrails.py")
        with pytest.raises(ReadOnlyViolationError):
            enforcer.assert_path_writable(ws / "experiments" / "ledger.jsonl")

        # Locked eval path & split access strictly forbidden
        with pytest.raises(SplitLeakageError):
            enforcer.assert_path_writable(ws / "experiments" / "locked_eval_dump.json")
        with pytest.raises(SplitLeakageError):
            enforcer.assert_path_readable(ws / "data" / "locked_eval_00000.bin")
        with pytest.raises(SplitLeakageError):
            enforcer.assert_split_allowed("locked_eval")
        with pytest.raises(SplitLeakageError):
            enforcer.assert_self_improve_namespace("dev")
        with pytest.raises(SplitLeakageError):
            enforcer.assert_self_improve_namespace("locked")
        assert enforcer.assert_self_improve_namespace("train") == "train"

        # Outside workspace sandbox blocked
        with pytest.raises(SandboxViolationError):
            enforcer.assert_path_writable(tmp_path / "outside_escape.txt")

        # Allowed path inside experiments/ passes
        ok_p = enforcer.assert_path_writable(ws / "experiments" / "research_memory.json")
        assert ok_p.name == "research_memory.json"

        # Tampering with protected file raises IntegrityTamperError
        enforcer.verify_protected_integrity()
        (ws / "genesis" / "benchmark" / "ledger.py").write_text("# tampered!\n", encoding="utf-8")
        with pytest.raises(IntegrityTamperError):
            enforcer.verify_protected_integrity()

    def test_budget_ceilings_and_emergency_stops(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        ws = self._make_isolated_workspace(tmp_path)
        enforcer = GuardrailEnforcer(
            workspace_root=ws,
            limits=GuardrailLimits(
                max_gpu_hours=0.10,
                max_run_minutes=2.0,
                max_experiments=2,
                max_consecutive_failures=2,
                max_estimated_cost_usd=1.0,
            ),
            gpu_name="NVIDIA A100",
        )

        # Single-run duration exceeded
        with pytest.raises(BudgetExceededError):
            enforcer.check_run_tick(run_elapsed_sec=130.0)

        # Consecutive failures circuit breaker
        enforcer.record_experiment_start()
        enforcer.record_experiment_finish(wall_clock_sec=10.0, succeeded=False, used_gpu=True)
        enforcer.record_experiment_start()
        enforcer.record_experiment_finish(wall_clock_sec=10.0, succeeded=False, used_gpu=True)
        with pytest.raises(BudgetExceededError):
            enforcer.check_can_start_experiment()

        # Emergency stop via sentinel file
        e2 = GuardrailEnforcer(workspace_root=ws)
        sentinel = e2.create_stop_sentinel("unit test stop")
        with pytest.raises(EmergencyStopTriggered):
            e2.check_emergency_stop()
        e2.clear_stop_sentinel(sentinel)
        e2.check_emergency_stop()

        # Emergency stop via environment variable
        monkeypatch.setenv("GENESIS_EMERGENCY_STOP", "1")
        with pytest.raises(EmergencyStopTriggered):
            e2.check_emergency_stop()
        monkeypatch.delenv("GENESIS_EMERGENCY_STOP")

    def test_research_memory_failed_hypothesis_blocking_and_paper_sync(self, tmp_path: Path) -> None:
        mem_path = tmp_path / "research_memory.json"
        repo_db = Path(__file__).resolve().parent.parent / "research" / "research_db.json"
        mem = ResearchMemory(memory_path=mem_path, research_db_path=repo_db if repo_db.exists() else None)

        if repo_db.exists():
            assert len(mem.data.get("linked_papers", {})) >= 30

        mutation = {"optimizer": "adamw", "lr": 1e-1}
        sig = canonical_hypothesis_signature("optimizer", mutation, architecture="baseline_transformer", mechanism="none")
        assert len(sig) == 16
        mem.record_rejected_hypothesis(
            hypothesis_id="h_fail_01",
            category="optimizer",
            description="Divergent high LR test",
            mutation_spec=mutation,
            root_cause_tags=["nan_loss", "lr_too_high"],
            details="Diverged on step 2",
            architecture="baseline_transformer",
            mechanism="none",
        )
        blocked, tags = mem.is_hypothesis_blocked(
            "optimizer", mutation, architecture="baseline_transformer", mechanism="none"
        )
        assert blocked is True
        assert set(tags) == {"lr_too_high", "nan_loss"}

        # Reload from disk and verify atomic persistence
        mem2 = ResearchMemory(memory_path=mem_path, research_db_path=None)
        blocked2, tags2 = mem2.is_hypothesis_blocked(
            "optimizer", mutation, architecture="baseline_transformer", mechanism="none"
        )
        assert blocked2 is True and set(tags2) == {"lr_too_high", "nan_loss"}
