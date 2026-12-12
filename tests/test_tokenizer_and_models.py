"""Verification tests for configs, BPE tokenizer, and neural language models.

Covers:
- Serializable config JSON/YAML roundtrip, deterministic hashing, and locked_eval guard
- Byte-level BPE tokenizer training (pure_python & hf_tokenizers backends),
  lossless roundtrip across ASCII/Unicode/emojis/whitespace/special tokens,
  JSON save/load, and vocabulary ID invariants
- BaselineTransformer parameter counts across presets, tied vs untied embeddings,
  forward/backward shapes, full gradient flow, gradient checkpointing parity,
  KV-cache equivalence (incremental + chunked prefill + greedy generation),
  softcapping, padding masks, and per-token loss equivalence
- (Extended with GenesisModel parity tests once genesis_arch.py lands)
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from genesis.config import (
    DEFAULT_SPECIAL_TOKENS,
    BudgetConfig,
    EvalConfig,
    ExperimentSpec,
    MechanismConfig,
    ModelConfig,
    TokenizerConfig,
    TrainConfig,
    get_model_config,
    make_experiment_spec,
)
from genesis.models import (
    BaselineTransformer,
    KVCache,
    build_model,
    count_parameters,
    format_param_report,
)
from genesis.tokenizer import BPETokenizer


# ======================================================================
# 1. Configuration system tests
# ======================================================================


class TestConfigSystem:
    def test_experiment_spec_json_yaml_roundtrip_and_hash(self, tmp_path: Path) -> None:
        spec = make_experiment_spec(
            name="unit_test_run",
            preset="tiny",
            arch="baseline_transformer",
            vocab_size=512,
            optimizer="muon",
            mechanism_name="none",
            tags=["smoke", "unit"],
            description="roundtrip check",
        )
        h1 = spec.config_hash()
        assert len(h1) == 64
        assert spec.short_hash(12) == h1[:12]

        json_path = tmp_path / "spec.json"
        spec.save(json_path)
        loaded_json = ExperimentSpec.load(json_path)
        assert loaded_json.to_dict() == spec.to_dict()
        assert loaded_json.config_hash() == h1

        yaml_path = tmp_path / "spec.yaml"
        spec.save(yaml_path)
        loaded_yaml = ExperimentSpec.load(yaml_path)
        assert loaded_yaml.to_dict() == spec.to_dict()
        assert loaded_yaml.config_hash() == h1

    def test_eval_config_blocks_locked_eval_by_default(self) -> None:
        with pytest.raises(ValueError, match="locked_eval"):
            EvalConfig(split="locked_eval")

        cfg = EvalConfig(split="locked_eval", allow_locked_eval=True)
        assert cfg.split == "locked_eval"
        assert cfg.allow_locked_eval is True

    def test_vocab_size_mismatch_rejected(self) -> None:
        with pytest.raises(ValueError, match="vocab_size"):
            ExperimentSpec(
                model=ModelConfig(vocab_size=512),
                tokenizer=TokenizerConfig(vocab_size=1024),
            )

    def test_unknown_config_field_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown config fields"):
            ModelConfig.from_dict({"d_model": 128, "nonexistent_field": 123})

    def test_budget_validation(self) -> None:
        with pytest.raises(ValueError):
            BudgetConfig(max_gpu_hours=0.0)
        with pytest.raises(ValueError):
            BudgetConfig(max_run_minutes=-5.0)
        with pytest.raises(ValueError):
            BudgetConfig(max_experiments=0)


# ======================================================================
# 2. Byte-level BPE Tokenizer tests
# ======================================================================


SAMPLE_CORPUS = [
    "Project GENESIS explores efficient neural language model training from random initialization.\n",
    "Mathematical reasoning: 17 + 25 = 42, and 6 * 7 = 42. Logic: if A implies B and A is true, then B is true.\n",
    "<|user|>Solve 12 * 11 step by step.<|thought|>12 * 10 = 120, plus 12 = 132.<|assistant|>132<|eos|>\n",
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
    "Unicode & symbols: café, naïve, α + β = γ, 日本語テスト, rocket 🚀, math ∑∫√π.\n",
] * 8


class TestBPETokenizer:
    @pytest.mark.parametrize("backend", ["pure_python", "hf_tokenizers"])
    def test_train_roundtrip_and_serialization(self, backend: str, tmp_path: Path) -> None:
        tok = BPETokenizer.train(
            SAMPLE_CORPUS,
            vocab_size=360,
            min_frequency=2,
            backend=backend,
        )
        assert tok.backend_used == backend
        assert tok.vocab_size <= 360
        assert tok.vocab_size > 256 + len(DEFAULT_SPECIAL_TOKENS)
        assert len(tok) == tok.vocab_size

        # Special token IDs match interface contract
        assert tok.pad_id == 0
        assert tok.bos_id == 1
        assert tok.eos_id == 2
        assert tok.user_id == 3
        assert tok.assistant_id == 4
        assert tok.thought_id == 5

        test_strings = [
            "",
            "   ",
            "\n\t\r\n",
            "Hello, world! It's a test: 12345 + 67890 = 80235.",
            "def f(x): return x ** 2 + 1  # comment",
            "Unicode: café naïve résumé — π ≈ 3.14159 — 日本語 — 🚀🧠⚡",
            "<|bos|><|user|>Hi!<|thought|>Think<|assistant|>Hello<|eos|>",
        ]

        for text in test_strings:
            ids = tok.encode(text, allow_special=True)
            assert all(0 <= i < tok.vocab_size for i in ids)
            assert tok.decode(ids, skip_special_tokens=False) == text

        # allow_special=False must encode special token text as literal bytes, not special IDs
        literal_ids = tok.encode("<|eos|>", allow_special=False)
        assert tok.eos_id not in literal_ids
        assert tok.decode(literal_ids, skip_special_tokens=True) == "<|eos|>"

        # add_bos / add_eos + skip_special_tokens
        wrapped = tok.encode("hello", add_bos=True, add_eos=True)
        assert wrapped[0] == tok.bos_id
        assert wrapped[-1] == tok.eos_id
        assert tok.decode(wrapped, skip_special_tokens=True) == "hello"

        # Save & reload must preserve exact encoding/decoding
        tok_path = tmp_path / f"tok_{backend}.json"
        tok.save(tok_path)
        reloaded = BPETokenizer.load(tok_path)
        assert reloaded.vocab_size == tok.vocab_size
        assert reloaded.merges == tok.merges
        for text in test_strings:
            assert reloaded.encode(text) == tok.encode(text)
            assert reloaded.decode(reloaded.encode(text)) == text

    def test_batch_encode_decode_and_train_from_files(self, tmp_path: Path) -> None:
        corpus_file = tmp_path / "corpus.txt"
        corpus_file.write_text("".join(SAMPLE_CORPUS), encoding="utf-8")
        tok = BPETokenizer.train_from_files([corpus_file], vocab_size=340, backend="pure_python")
        batch = ["alpha beta gamma", "123 + 456 = 579", "<|user|>ping<|assistant|>pong"]
        encoded = tok.encode_batch(batch, add_bos=True, add_eos=True)
        decoded = tok.decode_batch(encoded, skip_special_tokens=False)
        for orig, dec in zip(batch, decoded):
            assert dec == f"<|bos|>{orig}<|eos|>"

    def test_compression_occurs_on_repeated_text(self) -> None:
        tok = BPETokenizer.train(SAMPLE_CORPUS, vocab_size=400, backend="pure_python")
        sample = "Project GENESIS explores efficient neural language model training."
        ids = tok.encode(sample)
        assert len(ids) < len(sample.encode("utf-8"))

    def test_unknown_token_id_raises(self) -> None:
        tok = BPETokenizer.train(SAMPLE_CORPUS, vocab_size=300, backend="pure_python")
        with pytest.raises(ValueError, match="Unknown token ID"):
            tok.decode([tok.vocab_size + 5])


# ======================================================================
# 3. BaselineTransformer & Model Factory tests
# ======================================================================


def _make_micro_cfg(**overrides) -> ModelConfig:
    defaults = dict(
        arch="baseline_transformer",
        vocab_size=256,
        max_seq_len=64,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        qk_norm=True,
        logit_softcap=30.0,
        tie_word_embeddings=True,
        dropout=0.0,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


class TestBaselineTransformer:
    def test_preset_parameter_counts_meta_device(self) -> None:
        expected_ranges = {
            "tiny": (1.4e6, 2.2e6),
            "10m": (9.0e6, 11.0e6),
            "30m": (28.0e6, 33.0e6),
            "50m": (47.0e6, 54.0e6),
            "100m": (95.0e6, 106.0e6),
            "300m": (290.0e6, 315.0e6),
            "500m": (485.0e6, 520.0e6),
        }
        for preset, (lo, hi) in expected_ranges.items():
            cfg = get_model_config(preset=preset, arch="baseline_transformer", vocab_size=8192)
            with torch.device("meta"):
                model = build_model(cfg)
            counts = count_parameters(model)
            assert lo <= counts["total"] <= hi, f"{preset}: {counts['total']:,} outside [{lo:,}, {hi:,}]"
            assert counts["total"] == counts["embedding"] + counts["non_embedding"]
            assert counts["lm_head"] == 0  # tied to tok_emb, deduplicated
            assert counts["trainable"] == counts["total"]
            assert "total=" in format_param_report(model)

    def test_tied_vs_untied_embeddings_param_count(self) -> None:
        m_tied = build_model(_make_micro_cfg(tie_word_embeddings=True))
        m_untied = build_model(_make_micro_cfg(tie_word_embeddings=False))
        c_tied = count_parameters(m_tied)
        c_untied = count_parameters(m_untied)
        emb_size = 256 * 64
        assert c_tied["lm_head"] == 0
        assert c_untied["lm_head"] == emb_size
        assert c_untied["total"] - c_tied["total"] == emb_size
        assert c_untied["non_embedding"] == c_tied["non_embedding"]

    def test_forward_backward_shapes_and_full_gradient_flow(self) -> None:
        torch.manual_seed(0)
        cfg = _make_micro_cfg()
        model = build_model(cfg)
        model.train()

        B, T = 2, 16
        x = torch.randint(0, cfg.vocab_size, (B, T))
        y = torch.randint(0, cfg.vocab_size, (B, T))
        y[:, -2:] = -100  # test ignore_index handling

        logits, loss, aux = model(
            x,
            targets=y,
            return_aux=True,
            return_per_token_loss=True,
            return_hidden_states=True,
        )
        assert logits.shape == (B, T, cfg.vocab_size)
        assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)
        # Initial CE loss near ln(vocab_size)
        expected_init = math.log(cfg.vocab_size)
        assert abs(loss.item() - expected_init) < 1.5
        assert aux["per_token_loss"].shape == (B, T)
        assert len(aux["hidden_states"]) == cfg.n_layers
        assert aux["final_hidden"].shape == (B, T, cfg.d_model)
        assert "ce_loss" in aux and "aux_loss" in aux

        # Compare scalar loss against return_per_token_loss=False
        _, loss_std, _ = model(x, targets=y, return_per_token_loss=False)
        assert torch.allclose(loss, loss_std, atol=1e-6)

        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"
            assert p.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"

    def test_gradient_checkpointing_matches_standard_forward_and_grads(self) -> None:
        torch.manual_seed(7)
        cfg1 = _make_micro_cfg(gradient_checkpointing=False)
        m1 = build_model(cfg1)
        m2 = build_model(_make_micro_cfg(gradient_checkpointing=True))
        m2.load_state_dict(m1.state_dict())

        x = torch.randint(0, cfg1.vocab_size, (2, 12))
        y = torch.randint(0, cfg1.vocab_size, (2, 12))

        l1, loss1, _ = m1(x, targets=y)
        l2, loss2, _ = m2(x, targets=y)
        assert torch.allclose(l1, l2, atol=1e-5)
        assert torch.allclose(loss1, loss2, atol=1e-6)

        loss1.backward()
        loss2.backward()
        for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            assert n1 == n2
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch on {n1}"

    @pytest.mark.parametrize("attn_softcap", [None, 20.0])
    def test_kv_cache_equivalence_incremental_and_chunked(self, attn_softcap: float | None) -> None:
        torch.manual_seed(123)
        cfg = _make_micro_cfg(attn_logit_softcap=attn_softcap)
        model = build_model(cfg)
        model.eval()

        B, T = 2, 15
        input_ids = torch.randint(0, cfg.vocab_size, (B, T))

        with torch.no_grad():
            full_logits, _, _ = model(input_ids, use_cache=False)

            # 1) Token-by-token incremental decode
            cache = model.create_cache()
            step_logits = []
            for t in range(T):
                out_t, _, aux = model(input_ids[:, t : t + 1], past_key_values=cache, use_cache=True)
                cache = aux["past_key_values"]
                step_logits.append(out_t)
            inc_logits = torch.cat(step_logits, dim=1)
            assert cache.seq_len == T
            assert torch.allclose(full_logits, inc_logits, atol=1e-5, rtol=1e-4), (
                f"Max abs diff (incremental): {(full_logits - inc_logits).abs().max().item()}"
            )

            # 2) Chunked prefill (6 + 5 + 4 = 15)
            cache2 = model.create_cache()
            c1, _, aux = model(input_ids[:, :6], past_key_values=cache2, use_cache=True)
            c2, _, aux = model(input_ids[:, 6:11], past_key_values=aux["past_key_values"], use_cache=True)
            c3, _, aux = model(input_ids[:, 11:], past_key_values=aux["past_key_values"], use_cache=True)
            chunked_logits = torch.cat([c1, c2, c3], dim=1)
            assert torch.allclose(full_logits, chunked_logits, atol=1e-5, rtol=1e-4), (
                f"Max abs diff (chunked): {(full_logits - chunked_logits).abs().max().item()}"
            )

    def test_generate_cached_vs_uncached_greedy_exact_match(self) -> None:
        torch.manual_seed(42)
        cfg = _make_micro_cfg()
        model = build_model(cfg)
        model.eval()

        prompt = torch.randint(6, cfg.vocab_size, (2, 8))
        gen_cached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
        gen_uncached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=False)
        assert gen_cached.shape == (2, 18)
        assert torch.equal(gen_cached, gen_uncached)

    def test_attention_mask_padding_no_nan_and_causal_isolation(self) -> None:
        torch.manual_seed(99)
        cfg = _make_micro_cfg()
        model = build_model(cfg)
        model.eval()

        # Verify causal isolation: changing future tokens cannot affect past logits
        x1 = torch.randint(1, cfg.vocab_size, (1, 10))
        x2 = x1.clone()
        x2[:, 5:] = torch.randint(1, cfg.vocab_size, (1, 5))
        with torch.no_grad():
            l1, _, _ = model(x1)
            l2, _, _ = model(x2)
        assert torch.allclose(l1[:, :5], l2[:, :5], atol=1e-5)

        # Verify all-masked row guard does not produce NaNs
        attn_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        with torch.no_grad():
            l_masked, _, _ = model(x1, attention_mask=attn_mask)
        assert torch.isfinite(l_masked).all()


# ======================================================================
# 4. GENESIS-B2 Architecture & Parameter-Matched Parity Tests
# ======================================================================


def _make_micro_genesis_cfg(**overrides) -> ModelConfig:
    defaults = dict(
        arch="genesis",
        vocab_size=256,
        max_seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=160,
        qk_norm=True,
        logit_softcap=30.0,
        tie_word_embeddings=True,
        dropout=0.0,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


class TestGenesisModel:
    def test_parameter_matched_parity_across_all_presets(self) -> None:
        presets = ["tiny", "10m", "30m", "50m", "100m", "300m", "500m"]
        for preset in presets:
            b_cfg = get_model_config(preset=preset, arch="baseline_transformer", vocab_size=8192)
            g_cfg = get_model_config(preset=preset, arch="genesis", vocab_size=8192)
            with torch.device("meta"):
                b_model = build_model(b_cfg)
                g_model = build_model(g_cfg)
            bc = count_parameters(b_model)
            gc = count_parameters(g_model)
            rel_total = abs(gc["total"] - bc["total"]) / bc["total"]
            rel_non_emb = abs(gc["non_embedding"] - bc["non_embedding"]) / bc["non_embedding"]
            assert rel_total <= 0.01, f"{preset} total param drift {rel_total:.4%} > 1%"
            assert rel_non_emb <= 0.01, f"{preset} non-emb param drift {rel_non_emb:.4%} > 1%"
            assert gc["embedding"] == bc["embedding"]

    def test_adsr_birkhoff2_exact_spectral_conservation(self) -> None:
        from genesis.models.genesis_arch import ADSRRouter

        torch.manual_seed(0)
        router = ADSRRouter(d_model=32)
        x0 = torch.randn(2, 8, 32)
        x1 = torch.randn(2, 8, 32)

        # Identity-preserving step-0 init check
        u_in, alpha, h_post = router.compute_routing(x0, x1)
        expected_alpha = torch.sigmoid(torch.tensor(-3.0)).item()
        assert torch.allclose(alpha, torch.full_like(alpha, expected_alpha), atol=1e-6)
        assert torch.allclose(h_post, torch.ones_like(h_post), atol=1e-6)
        assert torch.allclose(u_in, 0.5 * (x0 + x1), atol=1e-6)

        # Random trained router weights still lie strictly in Birkhoff polytope B_2 with ||H_res||_2 == 1
        nn.init.normal_(router.route_proj.weight, std=0.5)
        nn.init.normal_(router.route_proj.bias, std=0.5)
        _, alpha_rand, _ = router.compute_routing(x0, x1)
        a_flat = alpha_rand.reshape(-1)
        assert (a_flat > 0.0).all() and (a_flat < 1.0).all()
        for a_val in a_flat[:16]:
            a = float(a_val.item())
            H = torch.tensor([[1.0 - a, a], [a, 1.0 - a]], dtype=torch.float64)
            assert torch.allclose(H.sum(dim=0), torch.ones(2, dtype=torch.float64), atol=1e-12)
            assert torch.allclose(H.sum(dim=1), torch.ones(2, dtype=torch.float64), atol=1e-12)
            sv_max = torch.linalg.svdvals(H).max().item()
            assert pytest.approx(sv_max, abs=1e-12) == 1.0

    def test_forward_backward_shapes_and_full_gradient_flow(self) -> None:
        torch.manual_seed(11)
        cfg = _make_micro_genesis_cfg()
        model = build_model(cfg)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.1)

        B, T = 2, 16
        x = torch.randint(0, cfg.vocab_size, (B, T))
        y = torch.randint(0, cfg.vocab_size, (B, T))

        # Run 2 steps so zero-init gate projections receive non-zero upstream weights & grads
        for step in range(2):
            opt.zero_grad()
            logits, loss, aux = model(
                x,
                targets=y,
                return_aux=True,
                return_per_token_loss=True,
                return_hidden_states=True,
            )
            assert logits.shape == (B, T, cfg.vocab_size)
            assert loss is not None and torch.isfinite(loss)
            assert aux["per_token_loss"].shape == (B, T)
            assert aux["mid_hidden"].shape == (B, T, cfg.d_model)
            assert aux["final_hidden"].shape == (B, T, cfg.d_model)
            assert "adsr_alpha_mean" in aux and "dvr_lambda_mean" in aux
            loss.backward()
            if step == 1:
                for name, p in model.named_parameters():
                    assert p.grad is not None, f"Missing grad for {name}"
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
                    assert p.grad.abs().sum().item() > 0.0, f"Dead parameter on step 2: {name}"
            opt.step()

    def test_state_cache_equivalence_incremental_chunked_and_generate(self) -> None:
        torch.manual_seed(55)
        cfg = _make_micro_genesis_cfg()
        model = build_model(cfg)
        # Perturb zero-init gates so ADSR, DVR-GQA, and GC-Delta are all strongly active!
        with torch.no_grad():
            for name, p in model.named_parameters():
                if any(k in name for k in ("route_proj", "v_res_gate", "gate_up")):
                    p.add_(torch.randn_like(p) * 0.25)
        model.eval()

        B, T = 2, 15
        input_ids = torch.randint(0, cfg.vocab_size, (B, T))

        with torch.no_grad():
            full_logits, _, _ = model(input_ids, use_cache=False)

            # Incremental 1-token decode
            cache = model.create_cache()
            outs = []
            for t in range(T):
                lt, _, aux = model(input_ids[:, t : t + 1], past_key_values=cache, use_cache=True)
                cache = aux["past_key_values"]
                outs.append(lt)
            inc_logits = torch.cat(outs, dim=1)
            assert torch.allclose(full_logits, inc_logits, atol=1e-4, rtol=1e-4), (
                f"Max abs diff (GENESIS incremental): {(full_logits - inc_logits).abs().max().item()}"
            )

            # Chunked prefill (5 + 4 + 6)
            cache2 = model.create_cache()
            c1, _, aux = model(input_ids[:, :5], past_key_values=cache2, use_cache=True)
            c2, _, aux = model(input_ids[:, 5:9], past_key_values=aux["past_key_values"], use_cache=True)
            c3, _, aux = model(input_ids[:, 9:], past_key_values=aux["past_key_values"], use_cache=True)
            chunk_logits = torch.cat([c1, c2, c3], dim=1)
            assert torch.allclose(full_logits, chunk_logits, atol=1e-4, rtol=1e-4), (
                f"Max abs diff (GENESIS chunked): {(full_logits - chunk_logits).abs().max().item()}"
            )

            # Greedy generate cached == uncached
            prompt = torch.randint(6, cfg.vocab_size, (2, 8))
            g_cached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=True)
            g_uncached = model.generate(prompt, max_new_tokens=10, temperature=0.0, use_cache=False)
            assert torch.equal(g_cached, g_uncached)

            # Long generation exceeding max_seq_len exercises KVCache.crop + monotonic RoPE offsets
            short_cfg = _make_micro_genesis_cfg(max_seq_len=12)
            short_model = build_model(short_cfg).eval()
            long_gen = short_model.generate(prompt[:, :6], max_new_tokens=12, temperature=0.0, use_cache=True)
            assert long_gen.shape == (2, 18)

    def test_elastic_depth_zero_spike_exact_identity(self) -> None:
        torch.manual_seed(77)
        cfg = _make_micro_genesis_cfg(n_layers=4)
        model = build_model(cfg)
        # Randomize routers so alpha != 0 on dormant layer 1
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "route_proj" in name or "v_res_gate" in name or "gate_up" in name:
                    p.add_(torch.randn_like(p) * 0.4)
        model.eval()

        x = torch.randint(0, cfg.vocab_size, (2, 12))
        with torch.no_grad():
            logits_skipped, _, _ = model(x, active_layers={0, 2, 3})
            logits_zero_scale, _, _ = model(x, active_layers={0, 1, 2, 3}, layer_scales={1: 0.0})
        assert torch.allclose(logits_skipped, logits_zero_scale, atol=1e-6), (
            f"ED-Grow zero-spike broken! max_diff={(logits_skipped - logits_zero_scale).abs().max().item()}"
        )

    @pytest.mark.parametrize(
        "arch_kwargs",
        [
            {"use_adsr": False},
            {"use_dvr": False},
            {"use_gc_delta": False},
            {"ffn_activation": "relu_sq"},
            {"use_adsr": False, "use_dvr": False, "use_gc_delta": False},
            {"auto_match_params": False},
        ],
    )
    def test_ablation_flags_and_gradient_checkpointing(self, arch_kwargs: dict) -> None:
        torch.manual_seed(3)
        cfg = _make_micro_genesis_cfg(arch_kwargs=arch_kwargs, gradient_checkpointing=True)
        model = build_model(cfg)
        model.train()
        x = torch.randint(0, cfg.vocab_size, (2, 10))
        y = torch.randint(0, cfg.vocab_size, (2, 10))
        logits, loss, _ = model(x, targets=y)
        assert logits.shape == (2, 10, cfg.vocab_size)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()

