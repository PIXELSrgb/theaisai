# Project GENESIS — Controlled Experimental Protocol

> **Purpose**: Define the exact, auditable scientific methodology for comparing Project GENESIS architectures (`GENESIS-B2`) and training mechanisms (`CVR-PolarMuon`, `SALT-ED`, `MHP-Lite`, `GENESIS-SPORE`) against strong, fairly tuned SOTA baselines (`BaselineTransformer` + `AdamW` and `Muon`).

---

## 1. Core Fairness Invariants (Non-Negotiable Controls)

Every controlled comparison MUST hold the following variables **strictly identical** across baseline and experimental arms:

1. **Identical Hardware & Precision**: Same GPU model (e.g., Colab T4 FP16, Colab L4 BF16, or Colab A100 BF16), same PyTorch version, same `torch.compile` setting, and same gradient-checkpointing setting.
2. **Exact Parameter Matching ($\pm 1.0\%$)**: Total parameters AND non-embedding parameters of `GenesisModel` MUST lie within $\pm 1.0\%$ of `BaselineTransformer` at every scale preset (`tiny`, `10m`, `30m`, `50m`, `100m`, `300m`, `500m`). Auxiliary training-only parameters (e.g., `MHP-Lite` head) are logged explicitly and discarded at inference.
3. **Identical Tokenizer & Strict 3-Way Data Partition**:
   - All compared arms share the exact same trained byte-level BPE tokenizer (`vocab_size=8192` for 10M–50M runs, `16384`–`32768` optional for 100M–300M+ scaling runs).
   - **Document-Hash Enforced Zero-Leakage Split** (`genesis/training/data.py`): Every source document is deterministically assigned via `SHA-256(normalized_doc_text)` modulo 10,000:
     - `train`: buckets `0..9599` (96%)
     - `dev_val`: buckets `9600..9799` (2%) — used for validation curves, milestone timing, hyperparameter tuning, and autonomous research loop screening.
     - `locked_eval`: buckets `9800..9999` (2%) — **strictly read-only and forbidden** inside all training loops and autonomous search; accessed ONLY with explicit `allow_locked_eval=True` during final independent verification.
   - Procedural reasoning benchmarks (`genesis/benchmark/procedural_tasks.py`) use disjoint deterministic seed namespaces (`train_seed_ns`, `dev_seed_ns`, `locked_seed_ns`) with zero overlap and n-gram contamination checks.
4. **Fair, Strongly Tuned Baselines (Zero Sandbagging)**:
   - **Baseline A (`BaselineTransformer` + `AdamW`)**: Decoupled weight decay (`wd=0.1`, zero decay on 1D params/norms/biases/embeddings), fused CUDA kernel (`fused=True` when supported), `betas=(0.9, 0.95)`, gradient clipping `1.0`, Warmup-Stable-Decay (WSD) schedule, tuned LR per scale (`1e-3` at 10M, `6e-4` at 30M–50M, `4e-4` at 100M, `3e-4` at 300M).
   - **Baseline B (`BaselineTransformer` + `Muon`)**: SOTA 5-step Newton-Schulz Muon (`muon_lr=0.02`, `momentum=0.95`, Nesterov=True, aspect-ratio scaling $\sqrt{\max(1, m/n)}$) for all $\ge 2\text{D}$ hidden matrices + tuned AdamW (`lr=6e-4`) for embeddings, `lm_head`, and 1D params, with identical WSD schedule.
5. **Total Wall-Clock Time Accounting (Zero Hidden Overhead)**:
   - Every arm measures `train_duration_sec` via monotonic wall-clock timer spanning the **entire** training loop: data loading, dynamic context reshaping, token scoring (`SALT`), forward pass, auxiliary prediction (`MHP-Lite`), backward pass, gradient clipping, optimizer step (`CVR-PolarMuon` / `Muon` / `AdamW`), and elastic depth weight-copy transitions (`ED-Grow`).
   - Periodic `dev_val` evaluation and checkpoint disk I/O are timed separately and excluded identically from all arms' `train_duration_sec` (while still logged as `eval_overhead_sec` and `ckpt_overhead_sec` for complete transparency).
   - Every novel mechanism additionally logs `mechanism_overhead_ms` per step so overhead vs. convergence savings can be inspected directly.

---

## 2. Primary & Secondary Evaluation Metrics

### Primary Metric (The Decisive Criterion)
- **Wall-Clock Time to Target Validation Quality (`time_to_target_quality_sec`)**:
  1. Run the strongest baseline (`BaselineTransformer` + `Muon`, and `BaselineTransformer` + `AdamW`) for the fixed budget $B_{\text{wall}}$ (or fixed token budget $B_{\text{tok}}$) and record the best baseline `dev_val` loss $L^*$ (and bits-per-byte $\text{BPB}^*$).
  2. Define target thresholds at $L_{95} = L^* + 0.05$, $L_{99} = L^* + 0.01$, and $L_{100} = L^*$ (exact parity with best baseline).
  3. Measure the exact wall-clock seconds $t_{\text{arm}}(L_{\text{target}})$ (via linear interpolation between adjacent `dev_val` evaluation points) required for each experimental arm to cross $L_{\text{target}}$.
  4. **Wall-Clock Speedup Ratio**:
     $$S_{\text{wall}} = \frac{t_{\text{best\_baseline}}(L^*)}{t_{\text{experimental}}(L^*)}$$
     A mechanism is considered a genuine wall-clock win **only if** $S_{\text{wall}} > 1.00$ with 95% confidence across multiple seeds AND without regressing procedural reasoning accuracy or calibration.

### Co-Primary & Secondary Metrics (All Logged to `experiments/ledger.jsonl`)
| Category | Metrics | Purpose |
|---|---|---|
| **Language Modeling Quality** | `dev_val` loss, Perplexity ($\exp(\mathcal{L})$), **Bits-Per-Byte (BPB)** | Tokenizer-agnostic cross-model quality comparison |
| **Wall-Clock & Cost Efficiency** | `train_duration_sec`, `time_to_target_quality_sec`, `tokens_per_sec`, `est_compute_cost` (GPU-hours $\times$ rate) | Real wall-clock & dollar efficiency |
| **Sample Efficiency** | `val_loss` at equal token count (`train_tokens`) | Separates algorithmic sample efficiency from hardware throughput |
| **Memory & Local Deployment** | `peak_vram_mb` (training & inference), `inference_tps` (tok/s cached decode) | Enforces $<14\text{ GB}$ VRAM target for Colab T4 & RX 9070 XT |
| **Intelligence & Reasoning** | Composite & per-category scores across all 13 procedural capabilities (log-likelihood + free-form generation), OOD generalization gap, ECE uncertainty calibration, repetition/hallucination rate | Ensures speedups reflect real intelligence, not narrow LM overfitting |

---

## 3. Experimental Matrix & Ablation Plan

### Phase 0: 60-Second CPU/GPU Smoke & Correctness Verification
- Scale: `tiny` (~1.8M params), `synthetic` procedural corpus, 30 steps.
- Verifies: zero NaN/Inf, loss genuinely decreases on AdamW, Muon, `GenesisModel`, and all 4 mechanism variants, KV/conv cache equivalence (`max_diff < 1e-4`), checkpoint save/resume continuity, zero train/dev/locked overlap.

### Phase 1: Core Architecture Isolation (`10M` & `30M` Scales, 3 Seeds: `42, 137, 2025`)
Hold optimizer fixed (`Muon` and `AdamW` tested separately) to isolate `GENESIS-B2` architecture gains:

| Run ID | Model | Optimizer | Mechanism | Purpose |
|---|---|---|---|---|
| `B0-AdamW` | `BaselineTransformer` | Tuned `AdamW` | `none` | Standard SOTA baseline |
| `B1-Muon` | `BaselineTransformer` | Tuned `Muon` (5-step NS) | `none` | Speedrun-class SOTA baseline |
| `A0-Genesis` | `GENESIS-B2` (full) | Tuned `Muon` | `none` | Full architecture isolation vs `B1-Muon` |
| `A1-NoADSR` | `GENESIS-B2` (`use_adsr=False`) | Tuned `Muon` | `none` | Ablate Birkhoff-2 dual-stream residual |
| `A2-NoDVR` | `GENESIS-B2` (`use_dvr=False`) | Tuned `Muon` | `none` | Ablate dynamic value-residual gating |
| `A3-NoGCDelta` | `GENESIS-B2` (`use_gc_delta=False`) | Tuned `Muon` | `none` | Ablate parallel causal delta-conv mixer |
| `A4-ReLUSq` | `GENESIS-B2` (`ffn_activation="relu_sq"`) | Tuned `Muon` | `none` | Compare ReLU² vs SwiGLU on wall-clock |

### Phase 2: Novel Training Mechanism Isolation & Leave-One-Out Ablations (`10M` & `30M`, 3 Seeds)
First isolate mechanisms on `BaselineTransformer` (proving mechanism gains are architecture-independent), then combine with `GENESIS-B2`:

| Run ID | Model | Mechanism / Flags | Isolates |
|---|---|---|---|
| `M1-CVR` | `BaselineTransformer` | `cvr_polarmuon` (full) | Candidate 1 vs `B1-Muon` |
| `M1a-PE5` | `BaselineTransformer` | `cvr_polarmuon` (Full 5-step Polar Express only) | Polar Express 5-step vs 5-step Jordan NS |
| `M1b-NoVR` | `BaselineTransformer` | `cvr_polarmuon` (`use_vr_mars=False`) | Clamped MARS variance reduction impact |
| `M1c-NoNor` | `BaselineTransformer` | `cvr_polarmuon` (`use_normuon_row_norm=False`) | NorMuon row equalization impact |
| `M1d-NoCaut` | `BaselineTransformer` | `cvr_polarmuon` (`use_cautious_mask=False`) | Soft-Cautious masking impact |
| `M2-SALTED` | `BaselineTransformer` | `salt_ed` + `Muon` | Candidate 2 vs `B1-Muon` |
| `M2a-SALT` | `BaselineTransformer` | `salt_ed` (`use_ed_grow=False, use_ec_ramp=False`) | Reference-free SALT token weighting alone |
| `M2b-EDGrow` | `BaselineTransformer` | `salt_ed` (`use_salt=False, use_ec_ramp=False`) | Zero-spike elastic depth growth alone |
| `M2c-ECRamp` | `BaselineTransformer` | `salt_ed` (`use_salt=False, use_ed_grow=False`) | Constant-token context ramp alone |
| `M3-MHPLite` | `BaselineTransformer` | `mhp_lite` + `Muon` | Candidate 3 vs `B1-Muon` |
| `M3a-NoLat` | `BaselineTransformer` | `mhp_lite` (`use_mhp_latent=False`) | Selective horizon-2 MTP alone |
| `G0-Full` | `GENESIS-B2` | `genesis_spore` (all winning sub-components) | **Flagship Project GENESIS system vs `B0` & `B1`** |

---

## 4. Scaling Ladder (`10M -> 30M -> 50M -> 100M -> 300M+`)

Only configurations that achieve statistically significant wins at scale $N$ advance to the next tier:

| Stage | Preset | Approx Params | Recommended Colab GPU | Precision | Seq Len | Tokens / Step | Target Corpus | Training Budget (per run) | Screening $\to$ Confirmation |
|---|---|---|---|---|---|---|---|---|---|
| **Stage 0** | `tiny` | ~1.8M | Local CPU (`py -3.12`) / T4 | FP32 / FP16 | 128 | 4,096 | Synthetic procedural | 30–100 steps (<60s) | Smoke & unit tests |
| **Stage 1** | `10m` | ~10.2M | Colab T4 / L4 | FP16 / BF16 | 512 | 32,768 | TinyStories / FineWeb-Edu sample | 15–25 min (~100M–200M tok) | 1-seed screen $\to$ 3-seed confirm |
| **Stage 2** | `30m` | ~29.8M | Colab T4 / L4 | FP16 / BF16 | 512–1024 | 65,536 | FineWeb-Edu + Cosmopedia sample | 30–45 min (~300M–600M tok) | 3-seed controlled comparison |
| **Stage 3** | `50m` | ~49.8M | Colab L4 / A100 | BF16 | 1024 | 131,072 | FineWeb-Edu + Math/Code mix | 45–60 min (~1B tok) | 3-seed confirm + full ablation |
| **Stage 4** | `100m` | ~99.9M | Colab L4 / A100 | BF16 | 1024–2048 | 262,144 | FineWeb-Edu + Cosmopedia + Code | 1.5–3 hrs (~2B–4B tok) | Multi-seed confirm + `locked_eval` |
| **Stage 5** | `300m` | ~299.6M | Colab A100 (40/80GB) | BF16 + grad ckpt | 2048 | 524,288 | Full curated open pretraining mix | 4–12 hrs (resumable Drive ckpts) | Flagship run + RX 9070 XT ONNX export |

*Colab Memory Guardrail*: At `300m` on 16–24GB GPUs (T4/L4) or for local RX 9070 XT inference, verify peak VRAM stays $< 14.0\text{ GB}$ via activation checkpointing during training and FP16/INT8 KV-cached ONNX DirectML execution during local inference.

---

## 5. Statistical Significance & Promotion Rules

All statistical comparisons are computed exclusively by the independent module `genesis/benchmark/ledger.py`:

1. **Multi-Seed Aggregation**: Report mean $\mu$, sample standard deviation $s$, and 95% confidence interval ($\mu \pm t_{0.975,\, n-1} s / \sqrt{n}$, plus non-parametric bootstrap CI with 10,000 resamples for small $n \ge 3$).
2. **Hypothesis Testing**: Two-sided Welch's $t$-test (unequal variance) and permutation/bootstrap $p$-value comparing experimental arm vs. **best baseline** (`min(AdamW, Muon)` on loss / time-to-target; `max(AdamW, Muon)` on reasoning score).
3. **Acceptance Criteria for Autonomous Loop Promotion (`dev_val` only)**:
   - Screening stage (1 seed, short horizon): Accept for full multi-seed confirmation only if `dev_val` loss improves by $\ge 0.5\%$ at equal wall-clock time OR time-to-target speedup $S_{\text{wall}} \ge 1.05\times$, with zero NaNs and VRAM $\le 14\text{ GB}$.
   - Confirmation stage ($\ge 3$ seeds, full horizon): Promote to new champion checkpoint only if:
     1. Improvement on `dev_val` wall-clock time-to-target or equal-time loss is statistically significant ($p < 0.05$, 95% CI strictly favorable).
     2. Procedural reasoning composite accuracy on `dev` does not regress by more than $1\sigma$ (and targets net improvement).
     3. No repetition collapse (`distinct_3` above threshold) and no catastrophic forgetting on retention probes.
4. **Final Locked Evaluation (`locked_eval`)**:
   - Touched **ONLY ONCE** per major milestone candidate (e.g., final `30M`, `100M`, `300M` champions vs. `B0-AdamW` and `B1-Muon`) via explicit human-authorized `allow_locked_eval=True` audit run, recording an immutable entry in `experiments/ledger.jsonl`.
