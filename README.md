# Project GENESIS

**Project GENESIS** is an open, scientifically rigorous research framework for designing, training from random initialization, and evaluating original neural language model architectures and novel wall-clock-efficient training mechanisms.

## Core Principles

1. **Train from Random Initialization**: Every model (10M to 500M+ parameters) is trained from scratch—never distilled from or wrapped around pre-trained weights.
2. **Wall-Clock Efficiency Including All Overhead**: Every novel training mechanism is benchmarked against fair, strongly tuned SOTA baselines (`AdamW` and `Muon` on a modern RMSNorm + RoPE + SwiGLU + GQA + QK-Norm Transformer) with **100% of computational overhead** included in total wall-clock time.
3. **Strict 3-Way Data Partitioning**: Deterministic content-hashed splits (`train`, `dev_val`, `locked_eval`) guarantee zero overlap and prevent benchmark contamination.
4. **Colab Training + Local AMD RX 9070 XT Inference**: Engineered for Google Colab GPUs (T4, L4, V100, A100 with automatic bf16/fp16 and checkpoint resumption) and efficient local inference on 16GB VRAM consumer GPUs.

## Repository Layout

- `genesis/config.py` — Serializable dataclasses (`ModelConfig`, `TokenizerConfig`, `TrainConfig`, `MechanismConfig`, `EvalConfig`, `BudgetConfig`, `ExperimentSpec`) with JSON/YAML I/O and deterministic SHA-256 config hashing.
- `genesis/tokenizer/` — Trainable byte-level BPE tokenizer with special tokens (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`, `<|thought|>`), JSON serialization, optional Rust acceleration (`tokenizers`/`tiktoken`), and fast pure-Python fallback.
- `genesis/models/` — Unified model factory, exact parameter counter (separating embeddings vs. non-embeddings), KV/state caching (`KVCache`, `GenesisStateCache`), `BaselineTransformer` (SOTA RMSNorm + RoPE + GQA + QK-Norm + SwiGLU Transformer), and `GenesisModel` (**GENESIS-B2**: Analytic Birkhoff-2 Dual-Stream Residual Manifold + Dynamic Value-Residual GQA + Parallel Gated Causal Delta-Conv with parameter-matched presets `tiny`–`500m` within ±0.5%).
- `genesis/training/` — Strict 3-way partitioned data pipeline, `AdamW` & `Muon` optimizers, WSD/Cosine schedules, Colab-resilient training engine, and modular novel training mechanisms.
- `genesis/benchmark/` — Independent procedural reasoning tasks, evaluation harness, statistical testing, and append-only experiment ledger.
- `genesis/autonomy/` — Guardrails, persistent research memory, autonomous research cycle, and verified continual self-improvement.
- `colab/` — CLI experiment runner and ready-to-run Google Colab training notebook.
- `research/` — Literature review, structured research database, mathematical hypotheses, and controlled experiment protocol.
- `tests/` — Automated verification suite.

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

For Google Colab training, open `colab/genesis_colab_trainer.ipynb` or run:

```bash
python colab/run_experiment.py --smoke
```
