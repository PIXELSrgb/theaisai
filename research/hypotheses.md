# Project GENESIS — Architectural & Training Mechanism Hypotheses

> **Document Purpose**: Formal mathematical, architectural, and systems specification for Project GENESIS's original neural language model architecture (`GENESIS-B2`, implemented in `genesis/models/genesis_arch.py`) and three mathematically grounded, GPU-efficient novel training mechanism candidates (implemented in `genesis/training/novel_mechanism.py`).
>
> **Scientific Integrity Policy**: Every component is explicitly classified as **Established Prior Art**, **Novel Synthesis / Adaptation**, or **Original Mathematical / Architectural Contribution**. No claims of speedup are treated as established facts prior to controlled multi-seed GPU experiments following `research/experiment_protocol.md`.

---

## 1. Hardware & Interface Constraints

All proposals are designed under strict real-world hardware and software constraints:

| Target Environment | Hardware Profile | Precision & Kernels | Peak Memory / Compatibility Constraint |
|---|---|---|---|
| **Google Colab Free** | NVIDIA T4 (16 GB GDDR6, Turing SM75) | FP16 + `GradScaler` (no native BF16 Tensor Cores), PyTorch SDPA (mem-efficient/math) | $\le 14.0\text{ GB}$ VRAM; pure PyTorch (no mandatory Hopper/Triton FP8 kernels) |
| **Google Colab Pro** | NVIDIA L4 (24 GB, Ada SM89) / A100 (40/80 GB, Ampere SM80) | Native BF16 + FlashAttention SDPA + optional `torch.compile` | $\le 14.0\text{ GB}$ default preset target for parity across tiers |
| **Local Windows Inference** | AMD Radeon RX 9070 XT (15.92 GB VRAM, RDNA 4, Vulkan 1.4, DirectML) | `onnxruntime-directml` (`DmlExecutionProvider`, FP16/FP32) & PyTorch CPU (`py -3.12`) | $< 14.0\text{ GB}$ peak VRAM; 100% pure-PyTorch & ONNX-exportable ops (no mandatory `einops`, `flash_attn`, or custom CUDA/Triton kernels) |

**Unified Model Contract** (matching `genesis/models/baseline_transformer.py` & `genesis/config.py`):
- Subclasses `BaseLanguageModel` in `genesis/models/baseline_transformer.py`.
- Constructor: `GenesisModel(cfg: ModelConfig)` with architecture-specific flags read from `cfg.arch_kwargs`.
- `forward(input_ids, targets=None, past_key_values=None, use_cache=False, return_aux=True, attention_mask=None, return_per_token_loss=False, return_hidden_states=False) -> tuple[Tensor, Optional[Tensor], dict[str, Any]]`.
- Exact cache equivalence: full-sequence prefill logits and incremental token-by-token cached logits MUST agree within FP32 tolerance (`atol <= 1e-4` / `rtol <= 1e-4`).
- Parameter parity: total and non-embedding parameter counts MUST match `BaselineTransformer` within $\pm 1.0\%$ across all presets (`tiny`, `10m`, `30m`, `50m`, `100m`, `300m`, `500m`).

---

## 2. Original Neural Architecture: **GENESIS-B2** (Birkhoff-2 Dual-Stream Hybrid Transformer)

### 2.1 Motivation & Research Hypothesis (H-Arch)

**Hypothesis H-Arch**: At equal parameter count ($\pm 1\%$) and equal wall-clock training time on T4/L4/A100 GPUs, augmenting a modern GQA-SwiGLU Transformer with (1) an exact zero-iteration **Analytic Birkhoff-2 Doubly-Stochastic Dual-Stream Residual Manifold (ADSR)**, (2) **Dynamic Token-Conditioned Value-Residual Gating (DVR-GQA)**, and (3) a **Parallel Gated Causal Delta-Conv Local Mixer (GC-Delta)** will achieve lower validation perplexity (bits-per-byte) and higher procedural reasoning accuracy than `BaselineTransformer`, because:
1. Dual-stream doubly-stochastic routing eliminates the single-stream residual bottleneck and preserves exact spectral norm $\|\mathbf{H}_{\text{res}}\|_2 = 1$ across arbitrary depth **without** the 20-step Sinkhorn-Knopp overhead of DeepSeek's mHC (`arXiv:2512.24880`).
2. Per-token gated value residuals prevent attention representation collapse in deeper layers while preserving exact lexical anchoring from Layer 0 with **zero extra KV-cache memory**.
3. The parallel causal delta-convolution branch handles local syntactic induction, n-gram transitions, and arithmetic carry propagation in $O(T d)$ FLOPs, freeing global softmax attention heads to specialize in long-range retrieval and multi-step reasoning.

### 2.2 Prior Art vs. Original Contributions

| Component | Attribution Category | Prior Art / Differentiation |
|---|---|---|
| RMSNorm, RoPE, GQA, QK-Norm, SwiGLU, Output Logit Softcapping | **Established Prior Art** | Zhang & Sennrich (2019), Su et al. (2021), Ainslie et al. (2023), Dehghani et al. (2023, `arXiv:2302.05442`), Shazeer (2020), Gemma-2 (`arXiv:2408.00118`). Identical backbone to `BaselineTransformer` for clean scientific isolation. |
| **ADSR (Analytic Birkhoff-2 Dual-Stream Residual)** | **Original Mathematical / Architectural Contribution** | Inspired by Hyper-Connections (`arXiv:2409.19606`) and mHC (`arXiv:2512.24880`), which project $n \times n$ matrices onto the Birkhoff polytope $\mathcal{B}_n$ via $K=20$ Sinkhorn-Knopp iterations. GENESIS-B2 exploits the closed-form geometry of $\mathcal{B}_2$: every $2 \times 2$ doubly stochastic matrix is uniquely parameterized by a single scalar $\alpha \in (0, 1)$, achieving **exact** doubly stochasticity in $K=0$ iterations ($<1\%$ FLOP overhead, 100% pure PyTorch & ONNX native). |
| **DVR-GQA (Dynamic Token-Conditioned Value-Residual Gating)** | **Novel Adaptation** | Extends Value Residual Learning / ResFormer (Zhou et al., 2024, `arXiv:2410.17897`, which uses static layer scalars) with a lightweight per-token, per-KV-head sigmoid gate $\lambda_{v,l}(\mathbf{u}_l) \in (0, 1)^{H_{kv}}$, allowing each token to dynamically arbitrate between anchored Layer-0 lexical values and deep contextual values at zero extra KV-cache cost. |
| **GC-Delta (Parallel Gated Causal Delta-Conv Mixer)** | **Novel Synthesis** | Inspired by Hymba hybrid-head mixing (`arXiv:2411.13676`), Mamba-2 short convolutions (`arXiv:2405.21060`), and DeltaNet residual updates (`arXiv:2412.06464`). Computes a low-rank input-gated causal depthwise-conv *difference* ($\mathbf{z}_l - \mathbf{u}_l$) in parallel with DVR-GQA, backed by an exact $(k-1)$-step rolling ring buffer inside `GenesisStateCache` for bit-consistent cached decoding. |
| **Native Elastic Depth & Multi-Horizon Hooks** | **Original Systems-Architecture Co-Design** | Each block supports an optional external residual output scale `layer_scale` $\in [0, 1]$ and active-skip flag so `SALT-ED` can execute zero-spike progressive depth activation while keeping checkpoint tensor shapes completely invariant. |

---

### 2.3 Exact Mathematical Specification of `GENESIS-B2`

Let batch size be $B$, sequence length $T$, model width $d = \texttt{d\_model}$, number of layers $L = \texttt{n\_layers}$, query heads $H = \texttt{n\_heads}$, KV heads $H_{kv} = \texttt{n\_kv\_heads}$, head dimension $d_h = d / H$, and FFN width $d_{\text{ff}}$.

#### 2.3.1 Dual-Stream Embedding Lift
From token embeddings $\mathbf{e} = \text{Dropout}(\mathbf{E}_{\text{tok}}[\text{input\_ids}]) \in \mathbb{R}^{B \times T \times d}$, construct the two parallel residual streams $\mathbf{X}_0 \in \mathbb{R}^{B \times T \times 2 \times d}$:
$$\mathbf{x}_0^{(0)} = \mathbf{e}, \qquad \mathbf{x}_0^{(1)} = \mathbf{e}$$
- Stream 0 ($\mathbf{x}^{(0)}$) acts as the **persistent semantic / U-Net-like anchor stream**.
- Stream 1 ($\mathbf{x}^{(1)}$) acts as the **active working-memory transformation stream**.

#### 2.3.2 Analytic Birkhoff-2 Doubly-Stochastic Residual Router (ADSR)
Each layer $l \in \{0, \dots, L-1\}$ contains two sub-blocks: **Mixing** ($s = \text{mix}$) and **FFN** ($s = \text{ffn}$).
For sub-block $s$ taking dual-stream state $\mathbf{X} = [\mathbf{x}^{(0)}, \mathbf{x}^{(1)}] \in \mathbb{R}^{B \times T \times 2 \times d}$:

1. **Stream Summary**:
   $$\bar{\mathbf{x}} = \text{RMSNorm}_{\text{route}}\!\left(\tfrac{1}{2}(\mathbf{x}^{(0)} + \mathbf{x}^{(1)})\right) \in \mathbb{R}^{B \times T \times d}$$
2. **Router Projection** (single fused linear layer $\mathbf{W}_{\text{route}} \in \mathbb{R}^{5 \times d}$, bias $\mathbf{b}_{\text{route}} \in \mathbb{R}^5$):
   $$[r_\alpha,\; r_{\text{pre},0},\; r_{\text{pre},1},\; r_{\text{post},0},\; r_{\text{post},1}] = \bar{\mathbf{x}}\mathbf{W}_{\text{route}}^\top + \mathbf{b}_{\text{route}}$$
3. **Analytic Birkhoff-2 Mixing Matrix** ($\mathcal{B}_2$ manifold) with Elastic-Depth Identity Coupling:
   $$\alpha = \sigma(r_\alpha) \in (0, 1), \qquad \alpha_{\text{eff}} = \gamma_{\text{ext}} \cdot \alpha \in [0, 1), \qquad \mathbf{H}_{\text{res}} = \begin{pmatrix} 1 - \alpha_{\text{eff}} & \alpha_{\text{eff}} \\ \alpha_{\text{eff}} & 1 - \alpha_{\text{eff}} \end{pmatrix}$$
   *Theorem (Exact Spectral Conservation & Zero-Spike Identity)*: For any $\alpha_{\text{eff}} \in [0, 1)$, $\mathbf{H}_{\text{res}} \in \mathcal{B}_2$ is symmetric doubly stochastic with eigenvalues $\lambda_1 = 1$ (eigenvector $\frac{1}{\sqrt{2}}[1, 1]^\top$) and $\lambda_2 = 1 - 2\alpha_{\text{eff}} \in (-1, 1]$ (eigenvector $\frac{1}{\sqrt{2}}[1, -1]^\top$). Consequently, $\|\mathbf{H}_{\text{res}}\|_2 = \|\mathbf{H}_{\text{res}}\|_1 = \|\mathbf{H}_{\text{res}}\|_\infty = 1$, and any depth-$L$ product $\prod_{l=0}^{L-1} \mathbf{H}_{\text{res}}^{(l)}$ remains strictly inside $\mathcal{B}_2$ with unit spectral norm. Moreover, when `ED-Grow` activates a dormant layer with copied weights at $\gamma_{\text{ext}} = 0$, $\alpha_{\text{eff}} = 0 \implies \mathbf{H}_{\text{res}} = \mathbf{I}_2$ and $\mathbf{X}' = \mathbf{X}$ **bit-for-bit**, guaranteeing exact zero-spike continuity $\mathcal{L}(t_{\text{grow}}^+) = \mathcal{L}(t_{\text{grow}}^-)$.
4. **Pre-Mix Read & Post-Mix Write Weights**:
   $$\mathbf{h}_{\text{pre}} = \text{softmax}([r_{\text{pre},0},\; r_{\text{pre},1}]) \in \Delta^1 \subset (0, 1)^2$$
   $$\mathbf{h}_{\text{post}} = 2\,\sigma([r_{\text{post},0},\; r_{\text{post},1}]) \in (0, 2)^2$$
5. **Sub-Block Input & Dual-Stream Update**:
   $$\mathbf{u} = \text{RMSNorm}_s\!\left(h_{\text{pre},0}\,\mathbf{x}^{(0)} + h_{\text{pre},1}\,\mathbf{x}^{(1)}\right) \in \mathbb{R}^{B \times T \times d}$$
   $$\mathbf{f} = \mathcal{F}_s(\mathbf{u}) \in \mathbb{R}^{B \times T \times d}$$
   $$\mathbf{x}'^{(0)} = (1 - \alpha_{\text{eff}})\mathbf{x}^{(0)} + \alpha_{\text{eff}} \mathbf{x}^{(1)} + \gamma_{\text{ext}} \, h_{\text{post},0}\,\mathbf{f}$$
   $$\mathbf{x}'^{(1)} = \alpha_{\text{eff}} \mathbf{x}^{(0)} + (1 - \alpha_{\text{eff}})\mathbf{x}^{(1)} + \gamma_{\text{ext}} \, h_{\text{post},1}\,\mathbf{f}$$
   where $\gamma_{\text{ext}} \in [0, 1]$ is the optional external elastic-depth ramp scalar (default `1.0`; set to `0.0` for bypassed/just-activated layers during `SALT-ED` Phase 1 and linearly ramped $0 \to 1$ upon activation).

**Router Initialization (Identity-Preserving at Step 0)**:
- $\mathbf{W}_{\text{route}}$ initialized to `0.0` (zero-init dynamic routing so early steps enjoy pure identity gradient highways).
- $\mathbf{b}_{\text{route}} = [-3.0,\; 0.0,\; 0.0,\; 0.0,\; 0.0]$: yields $\alpha \approx 0.047$ ($\mathbf{H}_{\text{res}} \approx \mathbf{I}_2$), $\mathbf{h}_{\text{pre}} = [0.5, 0.5]$, and $\mathbf{h}_{\text{post}} = [1.0, 1.0]$ at step 0.

#### 2.3.3 Dual-Pathway Sequence Mixer ($\mathcal{F}_{\text{mix}}$: DVR-GQA + GC-Delta)
Given normalized pre-mixed input $\mathbf{u}_l \in \mathbb{R}^{B \times T \times d}$:

**Path A — Dynamic Value-Residual GQA (`DVR-GQA`)**:
1. Linear projections (no bias):
   $$\mathbf{Q}_l = \mathbf{u}_l \mathbf{W}_{q,l}^\top \in \mathbb{R}^{B \times T \times H \times d_h}, \quad \mathbf{K}_l = \mathbf{u}_l \mathbf{W}_{k,l}^\top,\; \mathbf{V}_l^{\text{raw}} = \mathbf{u}_l \mathbf{W}_{v,l}^\top \in \mathbb{R}^{B \times T \times H_{kv} \times d_h}$$
2. QK-Norm (when `cfg.qk_norm=True`) + RoPE on $\mathbf{Q}_l, \mathbf{K}_l$.
3. Dynamic Token-Conditioned Value Residual:
   - At Layer $l = 0$: $\mathbf{V}_0 = \mathbf{V}_0^{\text{raw}}$ is passed forward along the layer stack as `v0` (shape `(B, H_kv, T, d_h)`).
   - At Layer $l \ge 1$: compute per-token, per-KV-head gate
     $$\boldsymbol{\lambda}_{v,l} = \sigma(\mathbf{u}_l \mathbf{W}_{\lambda,l}^\top + \mathbf{b}_{\lambda,l}) \in (0, 1)^{B \times T \times H_{kv}}$$
     (initialized with $\mathbf{W}_{\lambda,l} = 0$, $\mathbf{b}_{\lambda,l} = -2.2 \implies \lambda_{v,l} \approx 0.10$), and mix:
     $$\mathbf{V}_l = (1 - \boldsymbol{\lambda}_{v,l}) \odot \mathbf{V}_l^{\text{raw}} + \boldsymbol{\lambda}_{v,l} \odot \mathbf{V}_0$$
   - Cache $(\mathbf{K}_l, \mathbf{V}_l)$ in `GenesisStateCache` (identical KV footprint to `BaselineTransformer`!).
4. Expand KV heads for GQA and apply hardware-accelerated causal `F.scaled_dot_product_attention` (identical to `BaselineTransformer`, supporting `attn_logit_softcap` when set), then output projection $\mathbf{y}_{\text{attn},l} = \text{AttnOut}_l \mathbf{W}_{o,l}^\top$.

**Path B — Parallel Gated Causal Delta-Conv (`GC-Delta`)**:
1. Causal depthwise 1D convolution with kernel size $k = 4$ (configurable `conv_kernel_size=4`, `groups=d`, `bias=False`):
   - During prefill / training (no prior conv state): left-pad $\mathbf{u}_l$ by $k - 1 = 3$ zeros along the sequence axis and apply depthwise `F.conv1d` to produce $\mathbf{c}_l \in \mathbb{R}^{B \times T \times d}$.
   - During cached decoding (`past_key_values` present): prepend cached conv state $\mathbf{S}_{\text{conv},l} \in \mathbb{R}^{B \times (k-1) \times d}$ (zeros on first call), run unpadded `F.conv1d`, and store the last $k-1$ timesteps of the concatenated pre-conv input into `GenesisStateCache.conv_states[l]`.
   - *Exactness*: Because `F.conv1d` is strictly causal with receptive field $k$, prefill and incremental 1-token decoding produce **mathematically identical** $\mathbf{c}_l$ outputs!
2. Local predictive delta & low-rank input gate ($r = \max(16, d // 8)$, configurable via `conv_gate_rank`):
   $$\boldsymbol{\Delta}_l = \text{SiLU}(\mathbf{c}_l) - \mathbf{u}_l$$
   $$\mathbf{g}_l = \sigma\!\left(\text{SiLU}(\mathbf{u}_l \mathbf{W}_{g1,l}^\top)\mathbf{W}_{g2,l}^\top + \mathbf{b}_{g,l}\right) \in (0, 1)^{B \times T \times d}$$
   $$\mathbf{y}_{\text{local},l} = \mathbf{g}_l \odot \boldsymbol{\Delta}_l$$
   *(Initialization: $\mathbf{W}_{g2,l} = 0$, $\mathbf{b}_{g,l} = -2.2 \implies \mathbf{g}_l \approx 0.10$, smooth early contribution without destabilizing attention.)*

**Combined Mixing Output**:
$$\mathcal{F}_{\text{mix}}(\mathbf{u}_l) = \mathbf{y}_{\text{attn},l} + \mathbf{y}_{\text{local},l}$$

#### 2.3.4 FFN Sub-Block ($\mathcal{F}_{\text{ffn}}$) & Final Stream Collapse
- $\mathcal{F}_{\text{ffn}}(\mathbf{u}_l) = \mathbf{W}_{\text{down},l}\left(\text{SiLU}(\mathbf{u}_l \mathbf{W}_{\text{gate},l}^\top) \odot (\mathbf{u}_l \mathbf{W}_{\text{up},l}^\top)\right)$ (SwiGLU, depth-scaled init `std / sqrt(2 * n_layers)` on `o_proj` and `down_proj`).
- Optional `arch_kwargs["ffn_activation"] = "relu_sq"` toggle (`F.relu(gate).square() * up`) for ablation testing against `modded-nanogpt`'s ReLU² findings.
- **Final Dual-Stream Merge**: After layer $L-1$, combine the two streams with a learned softmax-normalized 2-scalar gate $\mathbf{w}_{\text{out}} = \text{softmax}(\boldsymbol{\theta}_{\text{out}}) \in \Delta^1$ (initialized `[0.5, 0.5]`):
  $$\mathbf{h}_L = \text{RMSNorm}_{\text{final}}\!\left(w_{\text{out},0}\,\mathbf{x}_L^{(0)} + w_{\text{out},1}\,\mathbf{x}_L^{(1)}\right)$$
- **LM Head**: $\text{logits} = \mathbf{h}_L \mathbf{W}_{\text{lm}}^\top$ (tied to `tok_emb.weight` when `cfg.tie_word_embeddings=True`), followed by optional `cap * tanh(logits / cap)` softcapping.

#### 2.3.5 Optional Multi-Horizon Predictive Hook Support (Training-Only)
When `return_hidden_states=True` (or when `MHP-Lite` is active in `novel_mechanism.py`), `GenesisModel.forward` populates `aux` with:
- `aux["final_hidden"]`: $\mathbf{h}_L \in \mathbb{R}^{B \times T \times d}$ (post-`final_norm`).
- `aux["mid_hidden"]`: merged hidden state at layer $\lfloor L/2 \rfloor - 1$ (zero extra compute!).
- `aux["adsr_alpha_mean"]`: mean Birkhoff mixing coefficient $\bar{\alpha}$ across layers (detached scalar diagnostic).
- `aux["dvr_lambda_mean"]`: mean value-residual gate $\bar{\lambda}_v$ across layers (detached scalar diagnostic).

#### 2.3.6 Exact Parameter-Matched Scale Table (`vocab_size=8192`, tied embeddings)
Because ADSR + DVR-GQA + GC-Delta add $\approx 0.25 d^2 + (16 + H_{kv}) d$ parameters per layer ($\sim 2.3\%$ of a Transformer block), `GenesisModel` automatically adjusts its internal `d_ff` (when `arch_kwargs.get("auto_match_params", True)`, default `True`) to keep total and non-embedding parameter counts within **$\pm 1.0\%$** of `BaselineTransformer`:

| Preset | `d_model` | `n_layers` | `n_heads` / `n_kv` | Baseline `d_ff` | GENESIS `d_ff` | Approx Total Params (Tied, V=8192) | Parity Delta |
|---|---|---|---|---|---|---|---|
| `tiny` | 128 | 4 | 4 / 2 | 320 | 304 | ~1.79M | <0.4% |
| `10m` | 256 | 10 | 4 / 2 | 768 | 736 | ~10.2M | <0.4% |
| `30m` | 512 | 9 | 8 / 4 | 1408 | 1344 | ~29.8M | <0.7% |
| `50m` | 640 | 10 | 10 / 5 | 1728 | 1664 | ~49.8M | <0.3% |
| `100m` | 768 | 15 | 12 / 4 | 2048 | 1984 | ~99.9M | <0.4% |
| `300m` | 1024 | 26 | 16 / 4 | 2816 | 2720 | ~299.6M | <0.3% |
| `500m` | 1280 | 29 | 20 / 4 | 3392 | 3264 | ~499.4M | <0.4% |

*(Formula for any custom `ModelConfig`: compute exact extra per-layer params $\Delta P_{\text{layer}} = 10d + 10 + (4d + 2 d r + 2d) + (d H_{kv} + H_{kv})$ with $r = \max(16, d // 8)$, then subtract $\text{round}_{16}(\Delta P_{\text{layer}} / (3d))$ from `d_ff`, clamped to $\ge 64$. Note: `auto_match_params=False` disables this when exact identical `d_ff` is desired.)*

#### 2.3.7 Architecture Ablation Flags (`cfg.arch_kwargs`)
Every architectural component MUST be independently toggleable for controlled ablations:
- `use_adsr: bool = True` (if `False`, collapses to single-stream residual)
- `use_dvr: bool = True` (if `False`, disables dynamic value residual from Layer 0)
- `use_gc_delta: bool = True` (if `False`, disables parallel causal delta-conv branch)
- `conv_kernel_size: int = 4`
- `conv_gate_rank: Optional[int] = None` (default `max(16, d_model // 8)`)
- `ffn_activation: str = "swiglu"` (`"swiglu"` | `"relu_sq"`)
- `auto_match_params: bool = True`

---

## 3. Novel Training Mechanism Candidates (`genesis/training/novel_mechanism.py`)

We propose **three distinct, mathematically grounded, wall-clock-focused training mechanisms**—implemented under one clean modular hook interface (`GenesisTrainingMechanism`) so each candidate can be benchmarked standalone, ablated component-by-component, or composed into the unified flagship mechanism **`GENESIS-SPORE`** (Spectral-Predictive Online Routed Estimation).

> **Wall-Clock Accounting Mandate**: Every single millisecond spent inside pre-step routing, token scoring, Polar Express iterations, auxiliary prediction heads, or depth-transition weight copying MUST be timed (`mechanism_overhead_ms`) and included inside total wall-clock training time.

---

### Candidate 1 (`cvr_polarmuon`): **Cautious Variance-Reduced Polar-NorMuon**

#### 3.1.1 Scientific Hypothesis (H-Mech-1)
Replacing standard 5-step Newton-Schulz Muon (`Jordan et al., 2024`) with an **Adaptive Spectral Orthogonalizer**—pairing **5-step Polar Express minimax polynomials** (`Amsel et al., 2025`, `arXiv:2505.16932`, achieving tight $[0.876, 1.124]$ singular-value conditioning vs. $[0.682, 1.134]$ for 5-step NS) with a **safe 3-step Jordan-NS fast path** ($[0.682, 1.202]$, cutting orthogonalization matmuls by $40\%$ for well-aligned layers!)—augmented with **(a) norm-clamped MARS stochastic variance reduction** (`Yuan et al., 2024`, `arXiv:2411.10438`), **(b) Frobenius-norm-preserving NorMuon row equalization** (`Li et al., 2025`, `arXiv:2510.05491`), and **(c) Soft-Cautious gradient-update alignment damping** (`Liang et al., 2024`, `arXiv:2411.16085`) will reduce both per-step orthogonalization cost (when adaptive 3/5 mode is active) and steps-to-target validation loss by 10–25% on real Colab GPUs.

#### 3.1.2 Prior Art vs. Novel Contribution
- **Prior Art**: Muon orthogonalization (Jordan et al., 2024); Polar Express minimax quintic coefficients (Amsel et al., 2025); NorMuon row-wise second-moment normalization (Li et al., 2025); MARS stochastic recursive momentum (Yuan et al., 2024 / MARS-M 2025); Cautious alignment masking (Liang et al., 2024).
- **Novel Synthesis & Stabilization**:
  1. **Norm-Clamped Mixed-Precision MARS Innovation**: Standard MARS stores FP32 $\mathbf{g}_{t-1}$ and suffers rare mixed-precision spike amplification on T4 FP16 when $\|\mathbf{g}_t - \mathbf{g}_{t-1}\| \gg \|\mathbf{g}_t\|$. We store $\mathbf{g}_{t-1}$ in BF16/FP16 (halving VR memory) and clamp innovation norm $\|\boldsymbol{\delta}_t\|_F \le c_{\text{vr}} \|\mathbf{g}_t\|_F$ ($c_{\text{vr}} = 2.0$).
  2. **Adaptive Safe 3-Step NS / Full 5-Step Polar Express Depth**: Critically, truncating a $T=5$ composed Polar Express sequence to its first 3 steps (`PE5[:3]`) causes severe singular-value overshoot ($[0.187, 1.866]$) because intermediate Polar Express iterations overshoot before steps 4–5 contract back to $1.0$. Therefore, `CVR-PolarMuon` NEVER truncates `PE5`: it uses the **full 5-step Polar Express table** (`[0.876, 1.124]`, condition ratio `1.28`) when `K=5` (default for full precision / low-alignment layers), and switches cleanly to the **self-contracting 3-step Jordan-NS polynomial** `(3.4445, -4.7750, 2.0315)` (`[0.682, 1.202]`, condition ratio `1.76`, $-40\%$ matmuls) when `K=3` fast mode is selected for well-aligned layers (previous update-gradient cosine $\ge \tau_{\text{align}}$).
  3. **Frobenius-Norm-Preserving Row Equalization**: Rescales NorMuon's row-normalized orthogonal factor so $\|\hat{\mathbf{O}}_t\|_F = \|\mathbf{O}_t\|_F$ identically, preserving Muon's theoretical step-size invariance across layer shapes.
  4. **Soft-Cautious Floor ($\alpha_{\text{caut}} = 0.15$)**: Relaxes hard zero-masking to $\mathbf{m}_t \in \{\alpha_{\text{caut}}, 1.0\}$ so orthogonalized minor singular directions are damped rather than severed under mini-batch noise.

#### 3.1.3 Exact Update Equations
For every 2D hidden weight matrix $\mathbf{W}_t \in \mathbb{R}^{m \times n}$ with gradient $\mathbf{g}_t$ (1D params, embeddings, and `lm_head` use Cautious AdamW):

1. **Clamped Variance-Reduced Gradient** (skip on step $t=0$ where $\boldsymbol{\delta}_0 = \mathbf{0}$):
   $$\boldsymbol{\delta}_t = \mathbf{g}_t - \mathbf{g}_{t-1}, \qquad \hat{\boldsymbol{\delta}}_t = \boldsymbol{\delta}_t \cdot \min\!\left(1,\; \frac{c_{\text{vr}}\,\|\mathbf{g}_t\|_F}{\|\boldsymbol{\delta}_t\|_F + \epsilon}\right)$$
   $$\tilde{\mathbf{g}}_t = \mathbf{g}_t + \gamma_{\text{vr}}\,\hat{\boldsymbol{\delta}}_t \qquad (\text{default } \gamma_{\text{vr}} = 0.25,\; c_{\text{vr}} = 2.0)$$
   Save $\mathbf{g}_{t-1} \leftarrow \text{cast}_{\text{lowprec}}(\mathbf{g}_t)$.

2. **Nesterov Momentum Buffer**:
   $$\mathbf{M}_t = \beta_1 \mathbf{M}_{t-1} + (1 - \beta_1)\tilde{\mathbf{g}}_t, \qquad \mathbf{B}_t = \beta_1 \mathbf{M}_t + (1 - \beta_1)\tilde{\mathbf{g}}_t \qquad (\beta_1 = 0.95)$$

3. **Adaptive Spectral Orthogonalization (Full 5-Step Polar Express OR Safe 3-Step Jordan-NS)**:
   If $m > n$, transpose $\mathbf{X}_0 = \mathbf{B}_t^\top$ (and transpose back at end) so Gram matrix $\mathbf{A}_k = \mathbf{X}_{k-1}\mathbf{X}_{k-1}^\top$ is always of size $\min(m, n) \times \min(m, n)$:
   $$\mathbf{X}_0 = \frac{\mathbf{B}_t}{\|\mathbf{B}_t\|_F \cdot 1.01 + 10^{-7}}$$
   For $k = 1, \dots, K_t$:
   $$\mathbf{A}_k = \mathbf{X}_{k-1}\mathbf{X}_{k-1}^\top, \qquad \mathbf{X}_k = a_k \mathbf{X}_{k-1} + \left(b_k \mathbf{A}_k + c_k \mathbf{A}_k^2\right)\mathbf{X}_{k-1}$$
   - **High-Precision Mode ($K_t = 5$, Full Polar Express, Amsel et al. 2025)** — ALWAYS run all 5 steps; NEVER truncate to `PE5[:3]`:
     - $k=1$: $(8.28721201814563,\; -23.595886519098837,\; 17.300387312530933)$
     - $k=2$: $(4.107059111542203,\; -2.9478499167379106,\; 0.5448431082926601)$
     - $k=3$: $(3.9486908534822946,\; -2.908902115962949,\; 0.5518191394370137)$
     - $k=4$: $(3.3184196573706015,\; -2.488488024314874,\; 0.51004894012372)$
     - $k=5$: $(2.300652019954817,\; -1.6689039845747493,\; 0.4188073119525673)$
     *(Apply low-precision safety scaling $(a_k/1.01,\; b_k/1.01^3,\; c_k/1.01^5)$ for $k=1\dots 4$ and unscaled $k=5$, yielding verified singular-value range $[0.876, 1.124]$ on $s \in [0.02, 1.0]$.)*
   - **Fast Well-Aligned Mode ($K_t = 3$, Safe Jordan-NS3)**:
     - $k=1, 2, 3$: $(3.4445,\; -4.7750,\; 2.0315)$ (yielding verified singular-value range $[0.682, 1.202]$ with $-40\%$ matmuls vs. 5-step).
   Set $\mathbf{O}_t = \mathbf{X}_{K_t}$.

4. **Frobenius-Preserving NorMuon Row Equalization** (state vector $\mathbf{s}_t \in \mathbb{R}^m$ only):
   $$s_{t,i} = \beta_2 s_{t-1,i} + (1 - \beta_2)\frac{1}{n}\sum_{j=1}^n O_{t,ij}^2 \qquad (\beta_2 = 0.95)$$
   $$\tilde{O}_{t,ij} = \frac{O_{t,ij}}{\sqrt{s_{t,i}} + 10^{-8}}, \qquad \hat{\mathbf{O}}_t = \tilde{\mathbf{O}}_t \cdot \frac{\|\mathbf{O}_t\|_F}{\|\tilde{\mathbf{O}}_t\|_F + 10^{-8}}$$

5. **Soft-Cautious Alignment Gate**:
   $$\mathbf{m}_t = \alpha_{\text{caut}} + (1 - \alpha_{\text{caut}})\,\mathbb{I}\!\left[\hat{\mathbf{O}}_t \odot \mathbf{g}_t > 0\right] \qquad (\alpha_{\text{caut}} = 0.15)$$
   $$\mathbf{U}_t = \frac{\mathbf{m}_t \odot \hat{\mathbf{O}}_t}{\text{mean}(\mathbf{m}_t) + 10^{-8}}$$

6. **Aspect-Ratio Scaled Decoupled Update**:
   $$\mathbf{W}_{t+1} = (1 - \eta_t \lambda_{\text{wd}})\mathbf{W}_t - \eta_t \sqrt{\max(1, m / n)}\,\mathbf{U}_t$$

#### 3.1.4 Wall-Clock & Memory Overhead Analysis
- **Compute vs. 5-step Muon**: Full `PE5` performs the exact same $15$ small matmuls as 5-step Muon (achieving tighter `[0.876, 1.124]` conditioning at **0% extra matmul FLOPs**); when adaptive fast mode selects safe `NS3` for well-aligned layers, orthogonalization FLOPs drop by **$-40\%$** ($9$ vs. $15$ matmuls). Row equalization + soft-cautious mask add $<0.3\%$ elementwise overhead. Total optimizer step time is **~2.0–3.5% of step wall-clock** (comparable to or faster than 5-step Muon).
- **Memory**: $+2$ bytes/param for low-precision $\mathbf{g}_{t-1}$ (only $200\text{ MB}$ at 100M params; $0$ extra if `use_vr_mars=False`) + $4m$ bytes for $\mathbf{s}_t$ ($<0.5\text{ MB}$ at 100M). Easily fits $<14\text{ GB}$ VRAM.

---

### Candidate 2 (`salt_ed`): **Self-Calibrated Token Learnability & Elastic Depth/Context Curriculum (`SALT-ED`)**

#### 3.2.1 Scientific Hypothesis (H-Mech-2)
Standard training spends identical FLOPs per token and runs full depth $L$ and full sequence length $T$ from step 0, wasting massive GPU wall-clock time on (i) already-mastered or irreducible-noise tokens and (ii) deep global self-attention before local representations exist. Combining **Reference-Free Online Token Learnability Weighting (`SALT`)** with **Zero-Spike Elastic Active-Depth Activation (`ED-Grow`)** and **Constant-Token Elastic Context Ramp (`EC-Ramp`)** will cut **total wall-clock time to target validation loss by 20–40%** over both AdamW and Muon baselines—while preserving exact checkpoint compatibility and zero distribution collapse.

#### 3.2.2 Prior Art vs. Novel Contribution
- **Prior Art**: Rho-1 Selective Language Modeling (`arXiv:2404.07965`, requires an offline reference model); InfoBatch unbiased dynamic pruning (`arXiv:2303.04947`, epoch-based sample pruning); Gstack Progressive Layer Stacking (`arXiv:2405.15319`, changes model architecture size between stages); sequence-length warmup curricula.
- **Original / Novel Contributions**:
  1. **Reference-Free Vocabulary-EMA Excess-Loss Calibration (`SALT`)**: Eliminates Rho-1's expensive offline reference model by tracking a single $O(V)$ online EMA vector $\bar{\ell}_t[v]$ of each token ID's empirical baseline cross-entropy ($<0.1\text{ ms}$/step overhead, zero extra forward pass!), computing learnability $e_i = \ell_i - \gamma_{\text{ref}}\bar{\ell}_t[y_i]$, and blending Rho-1 selective focusing with InfoBatch unbiased importance-sampling on bottom tokens.
  2. **Zero-Spike Elastic Active-Depth Bypass (`ED-Grow`)**: Unlike Gstack (which physically recreates the model and optimizer mid-run), all $L$ layers are allocated from step 0. Phase 1 runs only the strided active core ($L_{\text{act}} = \lceil L/2 \rceil$ layers), bypassing dormant layers at **0 FLOPs** through exact residual identity. At expansion $t_{\text{grow}}$, dormant layer $2k+1$ copies weights from active neighbor $2k$ with external residual scale $\gamma_{\text{ext}} = 0 \to 1$ over $W_{\text{ramp}}$ steps, guaranteeing $\mathcal{L}(t_{\text{grow}}^+) = \mathcal{L}(t_{\text{grow}}^-)$ (exact function preservation, zero loss spike, invariant checkpoint schema!).
  3. **Constant-Token Elastic Context Ramp (`EC-Ramp`)**: Progressively increases sequence length $T/4 \to T/2 \to T$ while scaling microbatch size $4\times \to 2\times \to 1\times$ (holding `tokens_per_step` strictly constant), slashing early quadratic attention wall-clock time without altering optimizer batch-size dynamics.

#### 3.2.3 Exact Equations

**Sub-Mechanism 2A — `SALT` (Self-Calibrated Token-Level Learnability Weighting)**:
Maintain a persistent buffer $\bar{\boldsymbol{\ell}} \in \mathbb{R}^{V}$ (initialized to $\ln V$, saved in mechanism `state_dict`).
Given per-token cross-entropy losses $\ell_i$ for valid target tokens $y_i \in \{0, \dots, V-1\}$ ($i = 1, \dots, N_{\text{valid}}$):
1. Compute self-calibrated excess-loss learnability score (detached from autograd):
   $$e_i = \ell_i^{\text{det}} - \gamma_{\text{ref}}\,\bar{\ell}[y_i] \qquad (\text{default } \gamma_{\text{ref}} = 0.5)$$
2. Partition tokens at the $(1 - p_{\text{keep}})$-quantile threshold $\tau_p$ of $\{e_i\}$ (default $p_{\text{keep}} = 0.5$, enabled after warmup $t \ge t_{\text{salt\_start}}$):
   - High-learnability set $\mathcal{H} = \{i : e_i \ge \tau_p\}$: assign weight $w_i = 1.0$.
   - Low-learnability set $\mathcal{L} = \{i : e_i < \tau_p\}$: draw independent Bernoulli $b_i \sim \text{Bernoulli}(q)$ (default $q = 0.25$); assign weight
     $$w_i = b_i \cdot \left((1 - \beta_{\text{unbias}})\cdot 0.5 + \frac{\beta_{\text{unbias}}}{q}\right) \qquad (\text{default } \beta_{\text{unbias}} = 0.25)$$
   - During the final WSD decay phase ($t \ge (1 - r_{\text{decay}})T_{\text{max}}$), linearly anneal $p_{\text{keep}} \to 1.0$ so final calibration matches exact uniform cross-entropy!
3. Normalized selective loss:
   $$\mathcal{L}_{\text{SALT}} = \frac{\sum_{i=1}^{N_{\text{valid}}} w_i \, \ell_i}{\sum_{i=1}^{N_{\text{valid}}} w_i + \epsilon}$$
4. Online EMA update (scatter-mean over current batch, detached, $\rho_{\text{ema}} = 0.02$):
   $$\bar{\ell}[v] \leftarrow (1 - \rho_{\text{ema}})\bar{\ell}[v] + \rho_{\text{ema}} \cdot \text{mean}_{i : y_i = v}(\ell_i^{\text{det}})$$

**Sub-Mechanism 2B — `ED-Grow` (Zero-Spike Elastic Active-Depth Activation)**:
- Active layer set during Phase 1 ($t < t_{\text{grow}}$, default $t_{\text{grow}} = \lfloor 0.25 \cdot T_{\text{max}} \rfloor$, or triggered early if EMA loss relative improvement rate falls below $\delta_{\text{plateau}}$ after $0.15 T_{\text{max}}$):
  $$\mathcal{A}_1 = \{0, 2, 4, \dots\} \cup \{L - 1\}$$
  Dormant layers $l \notin \mathcal{A}_1$ are skipped completely in `forward` (0 compute, 0 activation memory!).
- At $t = t_{\text{grow}}$:
  For each dormant layer $l \notin \mathcal{A}_1$, copy `state_dict` parameters from its immediate predecessor active layer $l_{\text{src}} = \max\{j \in \mathcal{A}_1 : j < l\}$ (excluding optimizer moment buffers, which start at zero so copied weights adapt cleanly), and set external layer output scale:
  $$\gamma_{\text{ext}, l}(t) = \text{clip}\!\left(\frac{t - t_{\text{grow}}}{W_{\text{ramp}}},\; 0.0,\; 1.0\right) \qquad (W_{\text{ramp}} = \min(100, \lfloor 0.05 T_{\text{max}} \rfloor))$$
  Active layers always have $\gamma_{\text{ext}, l} = 1.0$.

**Sub-Mechanism 2C — `EC-Ramp` (Constant-Token Elastic Context Curriculum)**:
For target sequence length $T$ and microbatch size $B$:
- Stage 1 ($0 \le t / T_{\text{max}} < 0.10$): sequence length $T_1 = \max(64, T // 4)$, microbatch $B_1 = B \cdot (T // T_1)$.
- Stage 2 ($0.10 \le t / T_{\text{max}} < 0.25$): sequence length $T_2 = \max(128, T // 2)$, microbatch $B_2 = B \cdot (T // T_2)$.
- Stage 3 ($t / T_{\text{max}} \ge 0.25$): full sequence length $T$, microbatch $B$.
*(Ensures `B_stage * T_stage * grad_accum == tokens_per_step` identically across all stages; automatically falls back to Stage 3 if `T < 256`.)*

#### 3.2.4 Wall-Clock Overhead & Net Speedup Analysis
- **`SALT` overhead**: 1 scatter-add + quantile over $BT$ floats $\approx 0.15\text{ ms}$/step ($<0.3\%$ overhead). Net gain comes from higher information density per gradient step.
- **`ED-Grow` wall-clock gain**: Phase 1 (25% of steps) skips $\sim 45\%$ of layers $\implies$ **1.65x–1.80x faster step time** during Phase 1 (**direct $-10\%$ to $-12\%$ wall-clock time saved** before even counting faster early convergence!). Weight copy happens **once** ($<5\text{ ms}$ total).
- **`EC-Ramp` wall-clock gain**: Attention FLOPs drop $4\times$ in Stage 1 and $2\times$ in Stage 2 (particularly impactful on Colab T4 FP16 where SDPA bandwidth bottlenecks long contexts). Zero extra overhead!

---

### Candidate 3 (`mhp_lite`): **Selective-Token Multi-Horizon & Latent Predictive Error Shaping (`MHP-Lite`)**

#### 3.3.1 Scientific Hypothesis (H-Mech-3)
Standard next-token cross-entropy provides myopic $t \to t+1$ supervision, slowing emergence of multi-step reasoning and planning representations. Full Multi-Token Prediction (`DeepSeek-V3`, `arXiv:2412.19437`) adds 15–25% step-time overhead at 10M–300M scale due to extra Transformer layers and full-batch $d \to V$ vocabulary projections. By restricting horizon-$(t+2)$ vocabulary prediction to ONLY the **top-$25\%$ highest-surprisal tokens** via a lightweight bottleneck shift head AND adding a **zero-vocabulary latent predictive-coding consistency loss** between layer $\lfloor L/2 \rfloor$ and layer $L$, `MHP-Lite` delivers planning/reasoning gradient signals at **$<3.5\%$ total step-time overhead** and **zero inference parameters** (auxiliary modules are discarded at inference).

#### 3.3.2 Prior Art vs. Novel Contribution
- **Prior Art**: Multi-Token Prediction (Gloeckle et al., 2024, `arXiv:2404.19737`); DeepSeek-V3 sequential MTP (`arXiv:2412.19437`); Predictive Coding error propagation (Salvatori et al., 2022, `arXiv:2202.09467`).
- **Novel Adaptation**:
  1. **Surprisal-Subsampled Horizon-2 LM-Head**: Computes $t+2$ logits ONLY on the top-$k_{\text{mtp}} = 25\%$ tokens ranked by `SALT` / next-token loss, cutting extra `lm_head` matmul FLOPs by **$4\times$**.
  2. **Zero-Vocab Latent Predictive-Coding Loss**: Predicts $\text{stopgrad}(\mathbf{h}_{L, t+1})$ from middle-layer $\mathbf{h}_{L/2, t}$ via a tiny bottleneck MLP, giving every token dense lookahead representation gradients with zero vocabulary projection cost.
  3. **Cosine-Squared Annealing to Zero**: Auxiliary loss weight decays smoothly to $0.0$ before final WSD cooldown so final model probabilities remain 100% calibrated to exact next-token likelihood.

#### 3.3.3 Exact Equations
Given trunk final hidden states $\mathbf{h}_L \in \mathbb{R}^{B \times T \times d}$, mid-layer hidden states $\mathbf{h}_{\text{mid}} \in \mathbb{R}^{B \times T \times d}$, and targets $y \in \mathbb{Z}^{B \times T}$:

1. **Selective Horizon-2 Prediction** (for shifted autoregressive targets where `targets[:, t]` $= y_{t+1}$, so for positions $t \in \{0, \dots, T-2\}$ the conditioning token is `targets[:, :-1]` ($y_{t+1}$) and the horizon-2 ground truth is `targets[:, 1:]` ($y_{t+2}$), masking all positions where either `targets[:, t] == -100` or `targets[:, t+1] == -100`):
   - Select top $k_{\text{mtp}} = 25\%$ valid positions $\mathcal{S}_2$ ranked by detached $t+1$ cross-entropy loss $\ell_t^{\text{det}}$.
   - For $t \in \mathcal{S}_2$, retrieve token embedding $\mathbf{e}_{y_{t+1}} = \text{stopgrad}(\mathbf{E}_{\text{tok}}[\text{targets}_{b,t}])$ and compute bottleneck shift ($r_{\text{mtp}} = \max(32, d // 2)$):
     $$\mathbf{z}_t^{(+2)} = \text{RMSNorm}_{\text{mtp}}\!\left(\mathbf{h}_{L,t} + \mathbf{W}_{\text{up}}^{\text{mtp}}\,\text{SiLU}\!\left(\mathbf{W}_{\text{down}}^{\text{mtp}} [\mathbf{h}_{L,t};\; \mathbf{e}_{y_{t+1}}]\right)\right)$$
   - Reuse the model's exact `lm_head` weight (with logit softcapping if enabled) on ONLY the $|\mathcal{S}_2|$ selected vectors:
     $$\mathcal{L}_{\text{MTP2}} = \frac{1}{|\mathcal{S}_2|} \sum_{t \in \mathcal{S}_2} \text{CE}\!\left(\mathbf{z}_t^{(+2)} \mathbf{W}_{\text{lm}}^\top,\; \text{targets}_{b,t+1}\right)$$

2. **Zero-Vocab Latent Predictive-Coding Consistency**:
   Using a lightweight predictor $\mathbf{p}_t = \mathbf{W}_{\text{lat}} \mathbf{h}_{\text{mid}, t}$ (rank $d \to d/4 \to d$, $<0.4\%$ FLOPs):
   $$\mathcal{L}_{\text{lat}} = \frac{1}{B(T-1)} \sum_{b, t=0}^{T-2} \left(1 - \frac{\langle \mathbf{p}_{b,t},\; \text{stopgrad}(\mathbf{h}_{L, b, t+1}) \rangle}{\|\mathbf{p}_{b,t}\|_2 \|\text{stopgrad}(\mathbf{h}_{L, b, t+1})\|_2 + 10^{-8}}\right)$$

3. **Annealed Total Objective**:
   $$w_{\text{aux}}(t) = \cos^2\!\left(\frac{\pi}{2} \min\!\left(1.0,\; \frac{t}{0.85 \, T_{\text{max}}}\right)\right)$$
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + w_{\text{aux}}(t)\left(\lambda_{\text{mtp}}\,\mathcal{L}_{\text{MTP2}} + \lambda_{\text{lat}}\,\mathcal{L}_{\text{lat}}\right)$$
   *(Default: $\lambda_{\text{mtp}} = 0.20$, $\lambda_{\text{lat}} = 0.05$.)*

#### 3.3.4 Wall-Clock Overhead Analysis
- Auxiliary head matmul on $25\%$ of tokens + low-rank latent predictor: **~2.0%–3.5% step-time overhead** (strictly measured in `mechanism_overhead_ms`).
- Auxiliary head parameters are owned by `GenesisTrainingMechanism` (optimized with AdamW inside the mechanism hook, **not** inside `GenesisModel.parameters()`, ensuring 0 inference parameters and clean parameter parity).

---

### 3.4 Unified Composition & Modular Hook Interface for `@trainer-dev`

`genesis/training/novel_mechanism.py` exposes `GenesisTrainingMechanism(cfg: MechanismConfig, model: nn.Module, train_cfg: TrainConfig)` supporting `cfg.name` values:
- `"none"`: identity no-op wrapper (pure baseline).
- `"cvr_polarmuon"`: Candidate 1 standalone.
- `"salt_ed"`: Candidate 2 standalone (pairs with AdamW or Muon).
- `"mhp_lite"`: Candidate 3 standalone (pairs with AdamW or Muon).
- `"genesis_spore"`: Unified flagship combining Candidates 1 + 2 + 3 with every sub-component independently toggleable via `cfg.ablation_flags`:

| Ablation Flag (`MechanismConfig.ablation_flags`) | Default (`genesis_spore`) | Controls |
|---|---|---|
| `use_cvr_polarmuon` | `True` | Enables CVR-PolarMuon optimizer replacement |
| `use_polar_express` | `True` | Polar Express minimax coeffs (`False` $\to$ standard NS coeffs) |
| `use_vr_mars` | `True` | Clamped MARS variance-reduced gradient |
| `use_normuon_row_norm` | `True` | Frobenius-preserving NorMuon row equalization |
| `use_cautious_mask` | `True` | Soft-Cautious gradient-update alignment damping |
| `use_salt` | `True` | Reference-free online vocabulary-EMA token learnability weighting |
| `use_ed_grow` | `True` | Zero-spike elastic active-depth activation |
| `use_ec_ramp` | `True` | Constant-token elastic context-length curriculum |
| `use_mhp_mtp2` | `True` | Top-25% surprisal-subsampled horizon-2 MTP |
| `use_mhp_latent` | `True` | Zero-vocab mid-to-final latent predictive-coding consistency |

**Clean Hook Contract for `genesis/training/engine.py`**:
1. `build_optimizer(model, train_cfg) -> Optional[Optimizer]`: Returns `CVRPolarMuon` (when `use_cvr_polarmuon=True`), or `None` to let `engine.py` construct the standard `AdamW` / `Muon` optimizer.
2. `get_step_schedule(step, max_steps, base_batch_size, base_seq_len) -> dict`: Returns `{"batch_size": ..., "seq_len": ..., "active_layers": Optional[set[int]], "layer_scales": Optional[dict[int, float]]}` for `EC-Ramp` and `ED-Grow`.
3. `on_step_start(step, max_steps, model, optimizer) -> dict`: Handles one-time zero-spike weight copy at $t_{\text{grow}}$ and updates active-layer bypass flags / scales on `model`.
4. `compute_loss(logits, targets, aux, model, step, max_steps) -> tuple[Tensor, dict[str, float]]`: Applies `SALT` token reweighting and `MHP-Lite` auxiliary losses, returning `(total_loss, metrics_dict)`.
5. `on_after_backward(step, model, optimizer) -> dict`: Optional gradient telemetry / auxiliary optimizer step.
6. `state_dict() / load_state_dict(state)`: Persists exact `SALT` EMA buffer $\bar{\boldsymbol{\ell}}$, `ED-Grow` expanded flag, `MHP-Lite` auxiliary head weights/optimizer state, and overhead accumulators for **bit-consistent Colab disconnect resumption**.

---

## 4. Falsifiability Criteria (When a Hypothesis MUST Be Rejected)

To enforce strict scientific rigor:
- **H-Arch (`GENESIS-B2`) is REJECTED** if, on parameter-matched runs ($\pm 1\%$) with identical optimizer, dataset, and GPU over $\ge 3$ seeds, it fails to beat `BaselineTransformer` in **wall-clock time to target `dev_val` loss** OR degrades reasoning accuracy on `dev` procedural tasks.
- **Any Training Mechanism Candidate (`CVR-PolarMuon`, `SALT-ED`, `MHP-Lite`, `GENESIS-SPORE`) is REJECTED** if its **total wall-clock time** (strictly including `mechanism_overhead_ms`, data routing, and auxiliary steps) to reach the best baseline's target `dev_val` loss is $\ge 1.00\times$ the best tuned baseline (AdamW or Muon), OR if multi-seed Welch's $t$-test / bootstrap 95% CI shows non-significance ($p \ge 0.05$) or degraded calibration/reasoning accuracy.
- **Any Sub-Component Ablation** that increases wall-clock time-to-target when enabled MUST be toggled off in the promoted flagship recipe.
