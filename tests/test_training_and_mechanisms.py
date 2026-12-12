"""Verification tests for the training pipeline, optimizers, engine, and mechanisms.

Covers:
- Strict 3-way data partitioning (train / dev_val / locked_eval) zero-leakage,
  whitespace-variant deduplication, multi-shard memmap reads, locked_eval guards,
  and deterministic DataLoader checkpoint resumption
- Fair SOTA baseline optimizers (AdamW decoupled weight decay, Muon Newton-Schulz
  orthogonalization + auxiliary AdamW parameter partitioning) and LR schedules
- Real convergence (genuine train & dev_val loss decrease) on synthetic corpus
  for both AdamW and Muon
- Exact checkpoint save/resume continuity (weights, losses, tokens, loader cursor)
- Emergency stop sentinel handling and budget enforcement
- Modular TrainingMechanism hook contract, ablation flags, and explicit overhead
  inclusion in total wall-clock time
- (Extended with concrete novel mechanisms once novel_mechanism.py implements them)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
import torch
from torch import Tensor

from genesis.config import BudgetConfig, MechanismConfig, ModelConfig, TrainConfig
from genesis.models import build_model
from genesis.tokenizer import BPETokenizer
from genesis.training.data import (
    DeterministicTokenLoader,
    SplitRatios,
    TokenBatch,
    canonicalize_document,
    document_hash,
    generate_synthetic_corpus,
    prepare_partitioned_dataset,
    verify_partition_directory,
    verify_zero_leakage,
)
from genesis.training.engine import TrainingEngine
from genesis.training.novel_mechanism import StepContext, TrainingMechanism
from genesis.training.optimizers import (
    GenesisLRScheduler,
    Muon,
    build_optimizer,
    partition_parameters,
    zeropower_via_newtonschulz5,
)


# ======================================================================
# Fixtures
# ======================================================================


@pytest.fixture(scope="module")
def prepared_synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    """Create a small BPE-tokenized, 3-way partitioned synthetic dataset once per module."""
    root = tmp_path_factory.mktemp("genesis_synth_data")
    docs = list(generate_synthetic_corpus(num_docs=240, seed=42, paragraphs_per_doc=2))
    tok = BPETokenizer.train(docs[:120], vocab_size=384, min_frequency=2, backend="pure_python")
    tok_path = root / "tokenizer.json"
    tok.save(tok_path)

    data_dir = root / "shards"
    manifest = prepare_partitioned_dataset(
        output_dir=data_dir,
        documents=docs,
        dataset_name="synthetic",
        tokenizer=tok,
        vocab_size=tok.vocab_size,
        eos_token_id=tok.eos_id,
        ratios=SplitRatios(train=0.70, dev_val=0.15, locked_eval=0.15),
        shard_size_tokens=4096,  # force multiple shards to exercise cross-shard reads
        seed=42,
    )
    return {
        "data_dir": data_dir,
        "tokenizer": tok,
        "vocab_size": tok.vocab_size,
        "manifest": manifest,
    }


def _tiny_model_cfg(vocab_size: int) -> ModelConfig:
    return ModelConfig(
        arch="baseline_transformer",
        vocab_size=vocab_size,
        max_seq_len=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        qk_norm=True,
        logit_softcap=30.0,
        tie_word_embeddings=True,
        dropout=0.0,
    )


# ======================================================================
# 1. Strict 3-Way Data Split Zero-Leakage & Resumable Loader Tests
# ======================================================================


class TestDataPipelineAndZeroLeakage:
    def test_zero_leakage_and_whitespace_deduplication(self, tmp_path: Path) -> None:
        base_docs = [f"Document number {i}: alpha beta gamma delta {i * 7}." for i in range(150)]
        # Inject exact duplicates AND whitespace-variant duplicates
        dirty_docs = list(base_docs)
        for i in range(0, 50, 2):
            dirty_docs.append(base_docs[i])
            dirty_docs.append(f"   {base_docs[i].replace(' ', '   \n\t  ')}   ")

        out_dir = tmp_path / "dedup_data"
        manifest = prepare_partitioned_dataset(
            output_dir=out_dir,
            documents=dirty_docs,
            dataset_name="synthetic",
            ratios=SplitRatios(train=0.70, dev_val=0.15, locked_eval=0.15),
            salt="audit-salt-v1",
            shard_size_tokens=1024,
        )
        assert manifest["duplicates_skipped"] == 50
        assert manifest["leakage_audit"]["ok"] is True
        assert manifest["leakage_audit"]["overlaps"] == 0

        # Independent directory audit
        audit = verify_partition_directory(out_dir)
        assert audit["ok"] is True
        assert audit["overlaps"] == 0
        assert audit["train_docs"] + audit["dev_val_docs"] + audit["locked_eval_docs"] == 150

        # Canonicalization makes whitespace variants produce identical hashes
        assert canonicalize_document("  a   b\nc  ") == "a b c"
        assert document_hash("a b c", salt="s") == document_hash("  a\t\nb   c ", salt="s")

    def test_verify_zero_leakage_catches_overlap(self) -> None:
        with pytest.raises(ValueError, match="Data leakage detected"):
            verify_zero_leakage(["h1", "h2"], ["h2", "h3"], ["h4"])
        with pytest.raises(ValueError, match="Data leakage detected"):
            verify_zero_leakage(["h1", "h2"], ["h3"], ["h1"])
        with pytest.raises(ValueError, match="Data leakage detected"):
            verify_zero_leakage(["h1"], ["h2", "h3"], ["h3"])

    def test_locked_eval_access_guards(self, prepared_synthetic_dataset: Dict[str, Any]) -> None:
        data_dir = prepared_synthetic_dataset["data_dir"]

        with pytest.raises(PermissionError, match="locked_eval"):
            DeterministicTokenLoader(
                data_dir, split="locked_eval", seq_len=32, batch_size=2, for_training=True
            )
        with pytest.raises(PermissionError, match="locked_eval"):
            DeterministicTokenLoader(
                data_dir, split="locked_eval", seq_len=32, batch_size=2, allow_locked_eval=False
            )

        # Allowed only for independent evaluation when explicitly authorized
        with DeterministicTokenLoader(
            data_dir, split="locked_eval", seq_len=32, batch_size=2, for_training=False, allow_locked_eval=True
        ) as locked_loader:
            b = locked_loader.next_batch()
            assert b.input_ids.shape == (2, 32)
            assert b.targets.shape == (2, 32)

            # TrainingEngine must still refuse a locked_eval loader even if opened with allow_locked_eval=True
            model = build_model(_tiny_model_cfg(prepared_synthetic_dataset["vocab_size"]))
            with pytest.raises(PermissionError, match="locked_eval"):
                TrainingEngine(model=model, train_loader=locked_loader)

            with DeterministicTokenLoader(data_dir, split="train", seq_len=32, batch_size=2) as tr:
                with pytest.raises(PermissionError, match="locked_eval"):
                    TrainingEngine(model=model, train_loader=tr, dev_val_loader=locked_loader)

    def test_loader_deterministic_resumption_across_shards_and_epochs(
        self, prepared_synthetic_dataset: Dict[str, Any]
    ) -> None:
        data_dir = prepared_synthetic_dataset["data_dir"]
        assert len(prepared_synthetic_dataset["manifest"]["splits"]["train"]["shards"]) >= 2

        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=77) as l1:
            for _ in range(5):
                l1.next_batch()
            saved = l1.state_dict()
            expected_next = [l1.next_batch() for _ in range(6)]

        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=999) as l2:
            l2.load_state_dict(saved)
            actual_next = [l2.next_batch() for _ in range(6)]

        for exp, act in zip(expected_next, actual_next):
            assert torch.equal(exp.input_ids, act.input_ids)
            assert torch.equal(exp.targets, act.targets)
            assert np.array_equal(exp.sample_indices, act.sample_indices)
            assert exp.epoch == act.epoch and exp.cursor == act.cursor


# ======================================================================
# 2. Fair Baseline Optimizers (AdamW & Muon) & LR Schedules Audit
# ======================================================================


class TestOptimizersAndSchedules:
    def test_parameter_partitioning_fairness_and_no_duplication(self) -> None:
        cfg = _tiny_model_cfg(vocab_size=256)
        model = build_model(cfg)

        adam_groups = partition_parameters(model, for_muon=False)
        decay_names = {n for n, _ in adam_groups["decay"]}
        no_decay_names = {n for n, _ in adam_groups["no_decay"]}
        assert decay_names.isdisjoint(no_decay_names)
        # Embeddings and RMSNorm weights MUST be excluded from weight decay
        assert any("tok_emb" in n for n in no_decay_names)
        assert all("norm" not in n and "emb" not in n for n in decay_names)
        # Tied lm_head must not be duplicated
        all_ids = [id(p) for _, p in adam_groups["decay"]] + [id(p) for _, p in adam_groups["no_decay"]]
        assert len(all_ids) == len(set(all_ids))

        muon_groups = partition_parameters(model, for_muon=True)
        muon_names = {n for n, _ in muon_groups["muon"]}
        aux_no_decay_names = {n for n, _ in muon_groups["adamw_no_decay"]}
        assert len(muon_names) > 0
        # 2D hidden attention/MLP projections go to Muon; embeddings & norms go to aux AdamW
        assert any("q_proj" in n for n in muon_names)
        assert any("gate_proj" in n for n in muon_names)
        assert all("emb" not in n and "norm" not in n and "lm_head" not in n for n in muon_names)
        assert any("tok_emb" in n for n in aux_no_decay_names)

    @pytest.mark.parametrize("shape", [(32, 32), (64, 16), (16, 64)])
    def test_newton_schulz5_orthogonalization_quality(self, shape: Tuple[int, int]) -> None:
        torch.manual_seed(0)
        G = torch.randn(*shape)
        Q = zeropower_via_newtonschulz5(G, steps=5)
        assert Q.shape == G.shape
        assert torch.isfinite(Q).all()
        sv = torch.linalg.svdvals(Q)
        # Quintic NS5 concentrates non-zero singular values near 1 (typically ~0.7 to ~1.25)
        assert sv.min().item() > 0.55
        assert sv.max().item() < 1.35
        # Check directional alignment with original matrix: <Q, G> > 0
        assert float((Q * G).sum().item()) > 0.0

    def test_lr_scheduler_wsd_cosine_constant_and_resume(self) -> None:
        model = build_model(_tiny_model_cfg(vocab_size=256))
        opt = build_optimizer(model, optimizer_name="muon", lr=1e-3, muon_lr=0.02)
        sched = GenesisLRScheduler(
            opt,
            schedule="wsd",
            total_steps=100,
            warmup_steps=10,
            min_lr_ratio=0.1,
            wsd_decay_fraction=0.2,
        )
        # Step 0 warmup = 1/10 = 0.1
        assert pytest.approx(sched.get_lr_multiplier(0), rel=1e-6) == 0.1
        # End of warmup (step 9) = 1.0
        assert pytest.approx(sched.get_lr_multiplier(9), rel=1e-6) == 1.0
        # Stable plateau (step 50) = 1.0
        assert pytest.approx(sched.get_lr_multiplier(50), rel=1e-6) == 1.0
        # Final step (step 99) = min_lr_ratio (0.1)
        assert pytest.approx(sched.get_lr_multiplier(99), rel=1e-6) == 0.1

        # Preserves relative base LR ratio between Muon and aux AdamW
        lrs = sched.step(50)
        assert pytest.approx(lrs[0] / lrs[-1], rel=1e-6) == 0.02 / 1e-3

        # State dict roundtrip
        st = sched.state_dict()
        sched2 = GenesisLRScheduler(opt, schedule="wsd", total_steps=100, warmup_steps=10)
        sched2.load_state_dict(st)
        assert sched2.last_step == 50
        assert sched2.get_last_lr() == lrs

        # Cosine schedule monotonicity after warmup
        cos_sched = GenesisLRScheduler(opt, schedule="cosine", total_steps=100, warmup_steps=10, min_lr_ratio=0.1)
        vals = [cos_sched.get_lr_multiplier(s) for s in range(10, 100)]
        assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(len(vals) - 1))
        assert pytest.approx(vals[-1], abs=1e-6) == 0.1


# ======================================================================
# 3. Real Convergence & Exact Checkpoint Save/Resume Tests
# ======================================================================


class TestTrainingEngineConvergenceAndResume:
    @pytest.mark.parametrize("optimizer_name,lr,muon_lr", [("adamw", 3e-3, 0.02), ("muon", 3e-3, 0.03)])
    def test_real_convergence_adamw_and_muon(
        self,
        prepared_synthetic_dataset: Dict[str, Any],
        tmp_path: Path,
        optimizer_name: str,
        lr: float,
        muon_lr: float,
    ) -> None:
        data_dir = prepared_synthetic_dataset["data_dir"]
        vocab_size = prepared_synthetic_dataset["vocab_size"]
        model_cfg = _tiny_model_cfg(vocab_size)
        torch.manual_seed(42)
        model = build_model(model_cfg)

        run_dir = tmp_path / f"conv_{optimizer_name}"
        train_cfg = TrainConfig(
            optimizer=optimizer_name,
            lr=lr,
            muon_lr=muon_lr,
            weight_decay=0.01,
            schedule="cosine",
            warmup_steps=4,
            max_steps=30,
            batch_size=8,
            grad_accum_steps=1,
            seq_len=32,
            precision="fp32",
            seed=42,
            output_dir=str(run_dir),
            eval_interval=15,
            eval_steps=4,
            log_interval=5,
            checkpoint_interval=0,
        )

        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=8, seed=42) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=8, seed=42) as dv:
            engine = TrainingEngine(
                model=model,
                train_loader=tr,
                dev_val_loader=dv,
                train_cfg=train_cfg,
                model_cfg=model_cfg,
                device="cpu",
            )
            init_val = engine.evaluate_dev_val(max_batches=4)["dev_val_loss"]
            res = engine.train()

        assert res.final_step == 30
        assert res.tokens_seen == 30 * 8 * 32
        assert res.elapsed_train_wall_sec > 0.0
        assert res.avg_tokens_per_sec > 0.0
        assert res.final_dev_val_loss is not None
        # Genuine learning: dev_val loss must drop meaningfully (>0.8 nats on synthetic corpus)
        assert res.final_dev_val_loss < init_val - 0.8, (
            f"{optimizer_name} failed to converge: init_val={init_val:.4f}, final_val={res.final_dev_val_loss:.4f}"
        )
        assert res.best_dev_val_loss <= res.final_dev_val_loss + 1e-6

        # Verify JSONL telemetry structure
        lines = [json.loads(ln) for ln in Path(res.metrics_jsonl_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        events = [r["event"] for r in lines]
        assert "train_step" in events
        assert "eval" in events
        assert events[-1] == "run_summary"

    @pytest.mark.parametrize("optimizer_name", ["adamw", "muon"])
    def test_exact_checkpoint_save_resume_continuity(
        self,
        prepared_synthetic_dataset: Dict[str, Any],
        tmp_path: Path,
        optimizer_name: str,
    ) -> None:
        data_dir = prepared_synthetic_dataset["data_dir"]
        vocab_size = prepared_synthetic_dataset["vocab_size"]
        model_cfg = _tiny_model_cfg(vocab_size)

        def _make_cfg(out_dir: Path, max_steps: int, resume_from: str | None = None) -> TrainConfig:
            return TrainConfig(
                optimizer=optimizer_name,
                lr=2e-3,
                muon_lr=0.02,
                schedule="wsd",
                warmup_steps=2,
                max_steps=max_steps,
                batch_size=4,
                grad_accum_steps=2,
                seq_len=32,
                precision="fp32",
                seed=123,
                output_dir=str(out_dir),
                eval_interval=6,
                eval_steps=3,
                log_interval=1,
                checkpoint_interval=3,
                resume_from=resume_from,
            )

        # Reference uninterrupted 6-step run
        torch.manual_seed(123)
        m_ref = build_model(model_cfg)
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=123) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=4, seed=123) as dv:
            eng_ref = TrainingEngine(
                model=m_ref,
                train_loader=tr,
                dev_val_loader=dv,
                train_cfg=_make_cfg(tmp_path / f"ref_{optimizer_name}", max_steps=6),
                model_cfg=model_cfg,
                device="cpu",
            )
            res_ref = eng_ref.train()
            ref_state = {k: v.clone() for k, v in m_ref.state_dict().items()}

        # Split run: same max_steps=6 schedule, interrupted at step 3 (simulating Colab disconnect)
        # -> fresh engine resume from checkpoint -> remaining 3 steps
        split_dir = tmp_path / f"split_{optimizer_name}"
        torch.manual_seed(123)
        m_part1 = build_model(model_cfg)
        steps_completed = [0]

        def _simulate_disconnect() -> str | None:
            return "simulated_colab_disconnect" if steps_completed[0] >= 3 else None

        def _track_steps(rec: Dict[str, Any]) -> None:
            if rec.get("event") == "train_step":
                steps_completed[0] = int(rec["step"])

        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=123) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=4, seed=123) as dv:
            eng_p1 = TrainingEngine(
                model=m_part1,
                train_loader=tr,
                dev_val_loader=dv,
                train_cfg=_make_cfg(split_dir, max_steps=6),
                model_cfg=model_cfg,
                on_log=_track_steps,
                stop_callback=_simulate_disconnect,
                device="cpu",
            )
            res_p1 = eng_p1.train()
            assert res_p1.stopped_early is True and res_p1.final_step == 3
            ckpt_path = res_p1.latest_checkpoint_path
            assert ckpt_path is not None and Path(ckpt_path).exists()

        # Deliberately initialize part2 with a different seed to prove resume overwrites weights & RNGs
        torch.manual_seed(9999)
        m_part2 = build_model(model_cfg)
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=9999) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=4, seed=123) as dv:
            eng_p2 = TrainingEngine(
                model=m_part2,
                train_loader=tr,
                dev_val_loader=dv,
                train_cfg=_make_cfg(split_dir, max_steps=6, resume_from=ckpt_path),
                model_cfg=model_cfg,
                device="cpu",
            )
            assert eng_p2.step == 3
            res_p2 = eng_p2.train()
            resumed_state = {k: v.clone() for k, v in m_part2.state_dict().items()}

        assert res_p2.final_step == res_ref.final_step == 6
        assert res_p2.tokens_seen == res_ref.tokens_seen
        assert pytest.approx(res_p2.final_train_loss, abs=1e-5) == res_ref.final_train_loss
        assert pytest.approx(res_p2.final_dev_val_loss, abs=1e-5) == res_ref.final_dev_val_loss
        for name in ref_state:
            assert torch.allclose(ref_state[name], resumed_state[name], atol=1e-6), (
                f"Resume weight mismatch on {name} ({optimizer_name})"
            )

    def test_emergency_stop_sentinel_and_budget_cap(
        self, prepared_synthetic_dataset: Dict[str, Any], tmp_path: Path
    ) -> None:
        data_dir = prepared_synthetic_dataset["data_dir"]
        vocab_size = prepared_synthetic_dataset["vocab_size"]
        model_cfg = _tiny_model_cfg(vocab_size)
        run_dir = tmp_path / "estop_run"
        run_dir.mkdir(parents=True, exist_ok=True)
        stop_file = run_dir / "STOP_TRAINING"

        def _trigger_after_2_steps(rec: Dict[str, Any]) -> None:
            if rec.get("event") == "train_step" and rec.get("step") == 2:
                stop_file.write_text("stop", encoding="utf-8")

        train_cfg = TrainConfig(
            optimizer="adamw",
            max_steps=10,
            batch_size=4,
            grad_accum_steps=1,
            seq_len=32,
            precision="fp32",
            output_dir=str(run_dir),
            stop_file=str(stop_file),
            log_interval=1,
            eval_interval=0,
            checkpoint_interval=0,
        )
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=42) as tr:
            eng = TrainingEngine(
                model=build_model(model_cfg),
                train_loader=tr,
                train_cfg=train_cfg,
                budget_cfg=BudgetConfig(emergency_stop_file=str(stop_file)),
                on_log=_trigger_after_2_steps,
                device="cpu",
            )
            res = eng.train()

        assert res.stopped_early is True
        assert res.final_step == 2
        assert res.stop_reason is not None and "emergency_stop_file" in res.stop_reason
        assert (run_dir / "checkpoint_emergency.pt").exists()


# ======================================================================
# 4. Mechanism Hook Contract, Ablation Flags & Wall-Clock Overhead Audit
# ======================================================================


class _ProbeMechanism(TrainingMechanism):
    """Minimal probe mechanism verifying all hooks, ablation flags, overhead timing & state."""

    name: str = "probe_test"

    def __init__(self, config: MechanismConfig) -> None:
        super().__init__(config)
        self.calls: Dict[str, int] = {
            "pre_step": 0,
            "transform_batch": 0,
            "compute_loss": 0,
            "modify_gradients": 0,
            "post_step": 0,
        }

    @property
    def needs_per_token_loss(self) -> bool:
        return self.flag("use_per_token_loss", True)

    def pre_step(self, model, optimizer, ctx: StepContext) -> Dict[str, float]:
        self.calls["pre_step"] += 1
        if self.flag("inject_delay", True):
            time.sleep(0.005)
        return {"probe_pre": float(self.calls["pre_step"])}

    def transform_batch(self, batch: TokenBatch, ctx: StepContext) -> TokenBatch:
        self.calls["transform_batch"] += 1
        return batch

    def compute_loss(self, model, input_ids, targets, logits, base_loss, aux_metrics, ctx: StepContext) -> Tuple[Tensor, Dict[str, float]]:
        self.calls["compute_loss"] += 1
        if self.needs_per_token_loss:
            assert "per_token_loss" in aux_metrics
        return base_loss, {"probe_loss_hook": 1.0}

    def modify_gradients(self, model, optimizer, ctx: StepContext) -> Dict[str, float]:
        self.calls["modify_gradients"] += 1
        return {"probe_grad_hook": 1.0}

    def post_step(self, model, optimizer, ctx: StepContext) -> Dict[str, float]:
        self.calls["post_step"] += 1
        return {"probe_post": float(self.calls["post_step"])}

    def state_dict(self) -> Dict[str, Any]:
        s = super().state_dict()
        s["calls"] = dict(self.calls)
        return s

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        super().load_state_dict(state)
        if "calls" in state:
            self.calls = dict(state["calls"])


class TestMechanismHookContract:
    def test_hooks_overhead_accounting_and_state_resume(
        self, prepared_synthetic_dataset: Dict[str, Any], tmp_path: Path
    ) -> None:
        data_dir = prepared_synthetic_dataset["data_dir"]
        vocab_size = prepared_synthetic_dataset["vocab_size"]
        model_cfg = _tiny_model_cfg(vocab_size)
        mech_cfg = MechanismConfig(
            name="probe_test",
            enabled=True,
            ablation_flags={"use_per_token_loss": True, "inject_delay": True},
        )
        mech = _ProbeMechanism(mech_cfg)
        run_dir = tmp_path / "mech_probe"

        train_cfg = TrainConfig(
            optimizer="adamw",
            max_steps=4,
            batch_size=4,
            grad_accum_steps=2,
            seq_len=32,
            precision="fp32",
            output_dir=str(run_dir),
            log_interval=1,
            eval_interval=0,
            checkpoint_interval=0,
        )
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=42) as tr:
            eng = TrainingEngine(
                model=build_model(model_cfg),
                train_loader=tr,
                train_cfg=train_cfg,
                mechanism_cfg=mech_cfg,
                mechanism=mech,
                device="cpu",
            )
            res = eng.train()

        assert mech.calls == {
            "pre_step": 4,
            "transform_batch": 8,  # 4 steps * 2 grad_accum
            "compute_loss": 8,
            "modify_gradients": 4,
            "post_step": 4,
        }
        # Overhead MUST be tracked and strictly included inside elapsed_train_wall_sec
        assert res.total_mechanism_overhead_sec >= 0.015
        assert res.elapsed_train_wall_sec >= res.total_mechanism_overhead_sec

        # Verify mechanism state is persisted in checkpoint
        mech2 = _ProbeMechanism(mech_cfg)
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=42) as tr:
            eng2 = TrainingEngine(
                model=build_model(model_cfg),
                train_loader=tr,
                train_cfg=TrainConfig(
                    optimizer="adamw",
                    max_steps=4,
                    batch_size=4,
                    grad_accum_steps=2,
                    seq_len=32,
                    precision="fp32",
                    output_dir=str(run_dir),
                    resume_from=res.latest_checkpoint_path,
                ),
                mechanism_cfg=mech_cfg,
                mechanism=mech2,
                device="cpu",
            )
        assert mech2.calls["post_step"] == 4


# ======================================================================
# 5. Novel Training Mechanisms (CVR-PolarMuon, SALT-ED, MHP-Lite, GENESIS-SPORE)
# ======================================================================


class TestNovelMechanismsAndGenesisSpore:
    def test_polar_express_3_and_5_numerical_spectral_tightness(self) -> None:
        from genesis.training.novel_mechanism import (
            POLAR_EXPRESS_COEFFS_3,
            POLAR_EXPRESS_COEFFS_5,
            polar_express_orthogonalize,
        )

        # Scalar polynomial check on [0.02, 1.0]: zero truncation overshoot!
        for table, k_steps, lo_exp, hi_exp in (
            (POLAR_EXPRESS_COEFFS_3, 3, 0.78, 1.25),
            (POLAR_EXPRESS_COEFFS_5, 5, 0.85, 1.15),
        ):
            s = torch.linspace(0.02, 1.0, 1000) / 1.01
            for k in range(k_steps):
                a, b, c = table[k]
                if k < k_steps - 1:
                    a, b, c = a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)
                s = a * s + b * (s ** 3) + c * (s ** 5)
            assert s.min().item() >= lo_exp, f"K={k_steps} min sv too low: {s.min().item()}"
            assert s.max().item() <= hi_exp, f"K={k_steps} max sv overshot: {s.max().item()}"

        # 2D matrix tests (square, tall, wide)
        torch.manual_seed(0)
        for shape in ((32, 32), (64, 16), (16, 64)):
            G = torch.randn(*shape)
            for k_steps in (3, 5):
                Q = polar_express_orthogonalize(G, steps=k_steps)
                assert Q.shape == G.shape and torch.isfinite(Q).all()
                sv = torch.linalg.svdvals(Q)
                assert sv.max().item() < 1.30
                assert float((Q * G).sum().item()) > 0.0

    @pytest.mark.parametrize(
        "mech_name,arch",
        [
            ("cvr_polarmuon", "baseline_transformer"),
            ("salt_ed", "genesis"),
            ("mhp_lite", "genesis"),
            ("genesis_spore", "genesis"),
        ],
    )
    def test_all_four_mechanisms_converge_and_track_overhead(
        self,
        prepared_synthetic_dataset: Dict[str, Any],
        tmp_path: Path,
        mech_name: str,
        arch: str,
    ) -> None:
        from genesis.models import count_parameters
        from genesis.training.novel_mechanism import build_mechanism

        data_dir = prepared_synthetic_dataset["data_dir"]
        vocab_size = prepared_synthetic_dataset["vocab_size"]
        model_cfg = ModelConfig(
            arch=arch,
            vocab_size=vocab_size,
            max_seq_len=64,
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            qk_norm=True,
            logit_softcap=30.0,
            tie_word_embeddings=True,
            dropout=0.0,
        )
        torch.manual_seed(42)
        model = build_model(model_cfg)
        params_before = count_parameters(model)["total"]

        mech_cfg = MechanismConfig(
            name=mech_name,
            enabled=True,
            params={"ec_min_seq_len": 32, "salt_start_step": 2, "ed_grow_fraction": 0.25},
        )
        mech = build_mechanism(mech_cfg)

        run_dir = tmp_path / f"mech_{mech_name}_{arch}"
        train_cfg = TrainConfig(
            optimizer="muon",
            lr=3e-3,
            muon_lr=0.025,
            weight_decay=0.01,
            schedule="wsd",
            warmup_steps=3,
            max_steps=20,
            batch_size=8,
            grad_accum_steps=1,
            seq_len=32,
            precision="fp32",
            seed=42,
            output_dir=str(run_dir),
            eval_interval=10,
            eval_steps=3,
            log_interval=5,
            checkpoint_interval=0,
        )

        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=8, seed=42) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=8, seed=42) as dv:
            eng = TrainingEngine(
                model=model,
                train_loader=tr,
                dev_val_loader=dv,
                train_cfg=train_cfg,
                mechanism_cfg=mech_cfg,
                model_cfg=model_cfg,
                mechanism=mech,
                device="cpu",
            )
            init_val = eng.evaluate_dev_val(max_batches=3)["dev_val_loss"]
            res = eng.train()

            # Verify MHP-Lite aux optimizer LR was NOT inflated 33x by Muon's group-0 LR (#19 regression)
            for aux_opt in mech.aux_optimizers():
                for g in aux_opt.param_groups:
                    assert g["lr"] <= train_cfg.lr * 1.05, (
                        f"Aux optimizer LR inflated to {g['lr']} > base lr {train_cfg.lr}"
                    )

        # Zero extra inference parameters added to the model itself
        assert count_parameters(model)["total"] == params_before
        assert res.final_step == 20
        assert res.tokens_seen == 20 * 8 * 32  # EC-Ramp keeps tokens/step strictly invariant!
        assert res.elapsed_train_wall_sec >= res.total_mechanism_overhead_sec
        assert res.total_mechanism_overhead_sec >= 0.0
        assert res.final_dev_val_loss is not None
        assert res.final_dev_val_loss < init_val - 0.5, (
            f"{mech_name} on {arch} failed to converge: init={init_val:.4f}, final={res.final_dev_val_loss:.4f}"
        )

    def test_genesis_spore_all_ablation_flags_and_exact_resume(
        self, prepared_synthetic_dataset: Dict[str, Any], tmp_path: Path
    ) -> None:
        from genesis.training.novel_mechanism import ALL_ABLATION_FLAGS

        data_dir = prepared_synthetic_dataset["data_dir"]
        vocab_size = prepared_synthetic_dataset["vocab_size"]
        model_cfg = ModelConfig(
            arch="genesis",
            vocab_size=vocab_size,
            max_seq_len=64,
            d_model=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
        )

        # 1) Verify every single one of the 10 ablation flags can be independently disabled cleanly
        for flag_off in ALL_ABLATION_FLAGS:
            torch.manual_seed(5)
            m = build_model(model_cfg)
            mcfg = MechanismConfig(name="genesis_spore", enabled=True, ablation_flags={flag_off: False})
            tcfg = TrainConfig(
                optimizer="muon",
                lr=2e-3,
                muon_lr=0.02,
                max_steps=3,
                batch_size=4,
                grad_accum_steps=1,
                seq_len=32,
                precision="fp32",
                output_dir=str(tmp_path / f"abl_{flag_off}"),
                eval_interval=0,
                checkpoint_interval=0,
                log_interval=3,
            )
            with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=5) as tr:
                res = TrainingEngine(
                    model=m, train_loader=tr, train_cfg=tcfg, mechanism_cfg=mcfg, model_cfg=model_cfg, device="cpu"
                ).train()
            assert res.final_step == 3 and res.final_train_loss is not None

        # 2) Exact checkpoint save/resume continuity for flagship genesis_spore across disconnect
        mech_cfg = MechanismConfig(
            name="genesis_spore",
            enabled=True,
            params={"ec_min_seq_len": 32, "salt_start_step": 1, "ed_grow_fraction": 0.5},
        )

        def _cfg(out_dir: Path, resume_from: str | None = None) -> TrainConfig:
            return TrainConfig(
                optimizer="muon",
                lr=2e-3,
                muon_lr=0.02,
                schedule="wsd",
                warmup_steps=2,
                max_steps=6,
                batch_size=4,
                grad_accum_steps=1,
                seq_len=32,
                precision="fp32",
                seed=77,
                output_dir=str(out_dir),
                eval_interval=6,
                eval_steps=2,
                log_interval=1,
                checkpoint_interval=0,
                resume_from=resume_from,
            )

        torch.manual_seed(77)
        m_ref = build_model(model_cfg)
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=77) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=4, seed=77) as dv:
            res_ref = TrainingEngine(
                model=m_ref, train_loader=tr, dev_val_loader=dv, train_cfg=_cfg(tmp_path / "spore_ref"),
                mechanism_cfg=mech_cfg, model_cfg=model_cfg, device="cpu",
            ).train()
            ref_sd = {k: v.clone() for k, v in m_ref.state_dict().items()}

        # Interrupted at step 3 (exactly around ED-Grow transition) -> resume -> finish step 6
        split_dir = tmp_path / "spore_split"
        torch.manual_seed(77)
        m_p1 = build_model(model_cfg)
        steps_done = [0]
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=77) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=4, seed=77) as dv:
            res_p1 = TrainingEngine(
                model=m_p1, train_loader=tr, dev_val_loader=dv, train_cfg=_cfg(split_dir),
                mechanism_cfg=mech_cfg, model_cfg=model_cfg, device="cpu",
                on_log=lambda r: steps_done.__setitem__(0, int(r["step"])) if r.get("event") == "train_step" else None,
                stop_callback=lambda: "disconnect" if steps_done[0] >= 3 else None,
            ).train()
            assert res_p1.final_step == 3
            ckpt = res_p1.latest_checkpoint_path

        torch.manual_seed(999)
        m_p2 = build_model(model_cfg)
        with DeterministicTokenLoader(data_dir, "train", seq_len=32, batch_size=4, seed=999) as tr, \
             DeterministicTokenLoader(data_dir, "dev_val", seq_len=32, batch_size=4, seed=77) as dv:
            res_p2 = TrainingEngine(
                model=m_p2, train_loader=tr, dev_val_loader=dv, train_cfg=_cfg(split_dir, resume_from=ckpt),
                mechanism_cfg=mech_cfg, model_cfg=model_cfg, device="cpu",
            ).train()
            resumed_sd = {k: v.clone() for k, v in m_p2.state_dict().items()}

        assert res_p2.final_step == 6
        assert pytest.approx(res_p2.final_dev_val_loss, abs=1e-5) == res_ref.final_dev_val_loss
        for k in ref_sd:
            assert torch.allclose(ref_sd[k], resumed_sd[k], atol=1e-5), f"genesis_spore resume mismatch on {k}"

