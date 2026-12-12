"""Verification tests for the Google Colab notebook and end-to-end CPU smoke pipeline.

Covers:
- `colab/genesis_colab_trainer.ipynb` JSON structure, nbformat v4 compliance,
  presence of all 11 required sections, and Python `ast.parse` syntax checks
  for every code cell
- Real end-to-end CPU smoke run via `colab/run_experiment.py`:
  train tiny model -> save checkpoint -> verify temp hash-chained ledger entry ->
  resume for additional steps -> independent `dev_val` & guarded `locked_eval`
  evaluation via `IndependentEvaluator` -> export RX 9070 XT bundle (.zip)
- Strict guarantee that `experiments/ledger.jsonl` in the repo is NEVER polluted
"""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import pytest

from colab.run_experiment import main as run_experiment_main
from genesis.benchmark.evaluator import IndependentEvaluator, LockedEvalAccessError
from genesis.benchmark.ledger import ExperimentLedger


REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "colab" / "genesis_colab_trainer.ipynb"
REPO_LEDGER_PATH = REPO_ROOT / "experiments" / "ledger.jsonl"


def _strip_colab_magics(src: str) -> str:
    """Replace leading IPython magic/shell lines (`!cmd`, `%magic`) with comments for AST check."""
    cleaned = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith("!") or s.startswith("%"):
            cleaned.append("# " + line)
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


class TestColabNotebookValidation:
    def test_notebook_json_nbformat_and_all_python_cells_valid_ast(self) -> None:
        assert NOTEBOOK_PATH.is_file(), f"Missing Colab notebook at {NOTEBOOK_PATH}"
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

        assert nb.get("nbformat") == 4
        assert isinstance(nb.get("nbformat_minor"), int)
        assert isinstance(nb.get("metadata"), dict)
        cells = nb.get("cells")
        assert isinstance(cells, list) and len(cells) >= 11

        code_cells = 0
        all_text_parts = []
        for idx, cell in enumerate(cells):
            assert cell.get("cell_type") in {"code", "markdown", "raw"}, f"Invalid cell_type at cell {idx}"
            assert isinstance(cell.get("metadata"), dict), f"Missing metadata at cell {idx}"
            src = cell.get("source")
            assert isinstance(src, (list, str)), f"Invalid source at cell {idx}"
            text = "".join(src) if isinstance(src, list) else src
            all_text_parts.append(text)

            if cell["cell_type"] == "code":
                code_cells += 1
                assert "outputs" in cell and isinstance(cell["outputs"], list)
                assert "execution_count" in cell
                # Syntax-check every Python code cell
                ast.parse(_strip_colab_magics(text), filename=f"colab_cell_{idx}.py")

        assert code_cells >= 10, f"Expected >= 10 executable code cells, found {code_cells}"

        # Confirm all 11 essential Colab workflow topics are covered
        combined = "\n".join(all_text_parts).lower()
        required_keywords = [
            "drive",
            "max_gpu_hours",
            "smoke",
            "adamw",
            "muon",
            "genesis",
            "autonom",
            "matplotlib",
            "resume",
            "benchmark",
            "9070",
        ]
        for kw in required_keywords:
            assert kw in combined, f"Colab notebook missing required section/keyword: {kw!r}"


class TestEndToEndCPUSmokePipeline:
    def test_e2e_train_resume_evaluate_ledger_and_export_without_repo_pollution(
        self, tmp_path: Path
    ) -> None:
        # Snapshot repo ledger state before test to prove zero pollution
        repo_ledger_existed = REPO_LEDGER_PATH.exists()
        repo_ledger_before = REPO_LEDGER_PATH.read_bytes() if repo_ledger_existed else None

        data_dir = tmp_path / "data"
        run_dir = tmp_path / "run_e2e"
        ledger_path = tmp_path / "temp_ledger.jsonl"
        export_dir = tmp_path / "export_bundle"
        audit_log = tmp_path / "locked_audit.jsonl"

        # 1) Real tiny CPU training via colab/run_experiment.py CLI (GENESIS-B2 + cvr_polarmuon)
        rc_train = run_experiment_main(
            [
                "--mode", "experiment",
                "--name", "e2e_smoke_genesis",
                "--preset", "tiny",
                "--arch", "genesis",
                "--optimizer", "muon",
                "--mechanism", "cvr_polarmuon",
                "--vocab-size", "384",
                "--dataset", "synthetic",
                "--data-dir", str(data_dir),
                "--output-dir", str(run_dir),
                "--ledger-path", str(ledger_path),
                "--max-steps", "4",
                "--batch-size", "4",
                "--grad-accum", "1",
                "--seq-len", "32",
                "--eval-interval", "4",
                "--eval-steps", "2",
                "--checkpoint-interval", "2",
                "--max-docs", "160",
                "--seed", "42",
                "--precision", "fp32",
                "--device", "cpu",
            ]
        )
        assert rc_train == 0

        summary_path = run_dir / "run_summary.json"
        assert summary_path.is_file()
        summary1 = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary1["train_result"]["final_step"] == 4
        assert summary1["train_result"]["tokens_seen"] == 4 * 4 * 32
        ckpt_path = Path(summary1["train_result"]["latest_checkpoint_path"])
        tok_path = Path(summary1["tokenizer_path"])
        assert ckpt_path.is_file()
        assert tok_path.is_file()

        # Verify immutable hash-chained temp ledger has 1 valid entry
        ledger = ExperimentLedger(ledger_path)
        ok, errs = ledger.verify_integrity()
        assert ok is True and errs == []
        entries1 = ledger.load_all(verify=True)
        assert len(entries1) == 1
        assert entries1[0].train_tokens == 4 * 4 * 32

        # 2) Resume from checkpoint for 2 additional steps (total 6 steps)
        rc_resume = run_experiment_main(
            [
                "--mode", "resume",
                "--config", str(run_dir / "experiment_spec.json"),
                "--resume-from", str(ckpt_path),
                "--output-dir", str(run_dir),
                "--data-dir", str(data_dir),
                "--ledger-path", str(ledger_path),
                "--max-steps", "6",
                "--eval-interval", "6",
                "--eval-steps", "2",
                "--device", "cpu",
            ]
        )
        assert rc_resume == 0
        summary2 = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary2["train_result"]["final_step"] == 6
        assert summary2["train_result"]["tokens_seen"] == 6 * 4 * 32

        ok2, errs2 = ledger.verify_integrity()
        assert ok2 is True and errs2 == []
        assert len(ledger.load_all(verify=True)) == 2

        # 3) Independent Benchmark Evaluation on dev_val + safeguard check on locked_eval
        evaluator = IndependentEvaluator(device="cpu", audit_log_path=audit_log)
        dev_report = evaluator.evaluate(
            checkpoint_path=ckpt_path,
            tokenizer_path=tok_path,
            data_dir=data_dir,
            split="dev_val",
            allow_locked_eval=False,
            categories=["basic_math", "logical_reasoning", "uncertainty_calibration"],
            tasks_per_category=2,
            scoring_mode="both",
            max_batches=2,
            batch_size=4,
            seq_len=32,
            generation_max_new_tokens=8,
            benchmark_speed_tokens=8,
        )
        assert dev_report.val_loss is not None and dev_report.val_loss > 0.0
        assert dev_report.bpb is not None and dev_report.bpb > 0.0
        assert dev_report.inference_tps > 0.0
        assert len(dev_report.per_category) == 3

        # locked_eval blocked without explicit opt-in
        with pytest.raises(LockedEvalAccessError):
            evaluator.evaluate(
                checkpoint_path=ckpt_path,
                tokenizer_path=tok_path,
                data_dir=data_dir,
                split="locked_eval",
                allow_locked_eval=False,
            )

        # locked_eval succeeds ONLY with explicit opt-in and writes audit log
        locked_report = evaluator.evaluate(
            checkpoint_path=ckpt_path,
            tokenizer_path=tok_path,
            data_dir=data_dir,
            split="locked_eval",
            allow_locked_eval=True,
            categories=["basic_math"],
            tasks_per_category=1,
            scoring_mode="loglikelihood",
            max_batches=1,
            batch_size=4,
            seq_len=32,
            benchmark_speed_tokens=4,
            audit_reason="unit_test_locked_audit_check",
        )
        assert locked_report.split == "locked_eval"
        assert audit_log.is_file()
        audit_rows = [json.loads(ln) for ln in audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(audit_rows) == 1
        assert audit_rows[0]["audit_reason"] == "unit_test_locked_audit_check"

        # 4) Model export bundle for local AMD RX 9070 XT inference
        rc_export = run_experiment_main(
            [
                "--mode", "export",
                "--checkpoint", str(ckpt_path),
                "--tokenizer", str(tok_path),
                "--export-dir", str(export_dir),
            ]
        )
        assert rc_export == 0
        assert (export_dir / "model_checkpoint.pt").is_file()
        assert (export_dir / "tokenizer.json").is_file()
        assert (export_dir / "metadata.json").is_file()
        infer_script = export_dir / "local_infer_rx9070xt.py"
        assert infer_script.is_file()
        ast.parse(infer_script.read_text(encoding="utf-8"), filename=str(infer_script))
        zip_path = export_dir.with_suffix(".zip")
        assert zip_path.is_file()
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            assert {"model_checkpoint.pt", "tokenizer.json", "metadata.json", "local_infer_rx9070xt.py"} <= names

        # 5) STRICT INTEGRITY CHECK: repo experiments/ledger.jsonl was NEVER polluted!
        if not repo_ledger_existed:
            assert not REPO_LEDGER_PATH.exists(), "Test polluted experiments/ledger.jsonl!"
        else:
            assert REPO_LEDGER_PATH.read_bytes() == repo_ledger_before, "Test mutated experiments/ledger.jsonl!"
