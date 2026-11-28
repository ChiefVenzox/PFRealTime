# PFRealTime — Mathematical & Systems Architecture Specification

> **Bilingual References**: [English Docs](Docs/en/) | [Türkçe Dokümantasyon](Docs/tr/) | [Architecture Diagrams](Docs/diagrams/README.md)

**PFRealTime** is an experimental, stateful, non-Transformer neural architecture built from scratch in Swift 6 on Apple Silicon Metal (`MLX-Swift`). Every equation below is derived directly from the active Swift implementation in `Sources/PFCore`, `Sources/PFByteEngine`, `Sources/PFNeural`, `Sources/PFTraining`, and `Sources/PFGrowth`. Conceptual or future extensions are labeled explicitly.

![Complete PFRealTime Architecture](Docs/diagrams/01_complete_architecture.svg)

---

## 1. Foundational Operational Formulation

PFRealTime originates from the real-time event-stream relation:

$$A[64\text{-bit}] + g = C, \qquad C[32+32\text{-bit}] + S \times T[64\text{-bit}] = E$$

In the implemented runtime (`Sources/PFCore/InputEvent.swift`, `BinaryEventCodec.swift`), each discrete arrival at step $t \in \mathbb{N}$ is encoded into an aligned 128-bit (`16`-byte) packet combining monotonic arrival timestamp $A_t \in \mathbb{U}_{64}$ with packed `32 + 32`-bit `(InputType, InputValue)` payload $C_t$, updating a bounded persistent neural state $S_t$ in $O(1)$ step memory without quadratic self-attention or growing Key-Value caches.

---

## 2. Native 264-Symbol Byte Vocabulary & Embeddings

Implemented in `Sources/PFByteEngine/ByteEncoder.swift` and `StreamingDecoder.swift`:

- **Raw UTF-8 Bytes (`0 .. 255`)**: Lossless bijection over arbitrary Unicode strings (`ASCII`, multi-byte Turkish characters `ğ, ü, ş, ı, ö, ç, İ`, mathematical notation, source code, and 4-byte scalars).
- **Explicit Control Symbols (`256 .. 263`)**:
  - `256`: `<PAD>` — padding symbol (masked in cross-entropy)
  - `257`: `<EOS>` — sequence / assistant turn termination
  - `258`: `<DOC_RESET>` — hard recurrent & associative memory reset
  - `259`: `<REVISION>` — interactive input revision / rollback marker
  - `260`: `<GENERATE>` — explicit generation trigger
  - `261`: `<USER_TURN>` — conversational user turn start
  - `262`: `<ASSISTANT_TURN>` — conversational assistant turn start
  - `263`: `<SYSTEM_CONTEXT>` — optional system context prefix
- **Input Embedding Lookup** ($V = 264$, $D = 256$ in `V1`, $D = 512$ in `V2-10M`):

$$x_t = E_{\text{emb}}[c_t] \in \mathbb{R}^{D}, \qquad E_{\text{emb}} \sim \mathcal{N}\!\left(0, \frac{1}{D}\right)$$

During streaming inference (`pfcli chat`), emitted bytes are decoded incrementally via a 4-state finite-state machine (`StreamingByteDecoder`) so multi-byte UTF-8 sequences are buffered until completion rather than dropped byte-by-byte.

---

## 3. Multi-Timescale Adaptive Recurrent Memory (`PFAdaptiveMemoryV5` & `PFAdaptiveMemoryV6`)

Implemented in `Sources/PFNeural/PFAdaptiveMemoryV5.swift` (`V1`, 4 bands) and `Sources/PFNeural/PFUnifiedNeuralArchitectureV2_10M.swift` (`V2-10M`, 5 bands).

### 3.1 Numerically Stable Retention Identity & Memory Half-Life

Early formulations expressed continuous decay as $\alpha = \exp(-\text{softplus}(z))$. Because $\text{softplus}(z) = \ln(1 + e^z)$, Phase 22 proved and deployed the exact algebraic identity across all memory bands:

$$\alpha(z) = \exp\!\left(-\ln(1 + e^z)\right) = \frac{1}{1 + e^z} \equiv \sigma(-z) \in (0, 1)$$

eliminating FP32 `exp` overflow for large positive $z$. Setting $\alpha^k = \frac{1}{2}$ yields the exact retention half-life in bytes at zero input perturbation ($z = b_r$):

$$t_{1/2}(b_r) = \frac{\ln 2}{-\ln \sigma(-b_r)} = \frac{\ln 2}{\ln(1 + e^{b_r})}$$

### 3.2 Hierarchical Band Equations (`PFAdaptiveMemoryV6`, $B_d = 256$ per band)

At `<DOC_RESET>` ($c_t = 258$), a GPU mask $m_t = \mathbb{I}[c_t \neq 258] \in \{0, 1\}$ zeroes prior states prior to recurrence (`sPrev_t = m_t * s_{t-1}`). For each band $k \in \{\text{fast}, \text{mid}, \text{phrase}, \text{slow}, \text{ultra}\}$ with inter-band coupling $\tilde{u}_{k,t}$:

$$\begin{aligned}
a_{k,t} &= \sigma\!\left(-\left(x_t W_{R,k} + b_{R,k} + \tilde{u}_{k,t}\right)\right) \\
b_{k,t} &= \tanh(x_t W_{B,k} + b_{B,k}), \qquad g_{k,t} = \sigma(x_t W_{G,k} + b_{G,k}) \\
\tilde{s}_{k,t} &= a_{k,t} \odot s_{k,t-1} + g_{k,t} \odot b_{k,t} \\
s_{k,t} &= \frac{\tilde{s}_{k,t}}{\sqrt{\frac{1}{B_d}\sum_{i=1}^{B_d} \tilde{s}_{k,t,i}^2 + \epsilon}}, \qquad \epsilon = 10^{-5}
\end{aligned}$$

where inter-band couplings propagate faster summaries upward:
- **Fast Band** ($b_R = +1.50$, $t_{1/2} \approx 0.41\text{ B}$): $\tilde{u}_{\text{fast},t} = 0$
- **Mid Band** ($b_R = -0.50$, $t_{1/2} \approx 1.46\text{ B}$): $\tilde{u}_{\text{mid},t} = s_{\text{fast},t} W_{f\to m}$
- **Syntactic Phrase Band (`V2-10M`)** ($b_R = -3.52$, $t_{1/2} \approx 24.0\text{ B}$): $\tilde{u}_{\text{phrase},t} = s_{\text{mid},t} W_{m\to p}$
- **Slow Band** ($b_R = -2.50$, $t_{1/2} \approx 8.79\text{ B}$ base): $\tilde{u}_{\text{slow},t} = s_{\text{mid},t} W_{m\to s} + s_{\text{phrase},t} W_{p\to s}$
- **Ultra-Slow Band** ($b_R = -8.366$, $t_{1/2} \approx 2,980\text{ B}$): $\tilde{u}_{\text{ultra},t} = s_{\text{slow},t} W_{s\to u}$

---

## 4. Error-Corrective Associative Matrix Memory

Alongside vector bands, `PFAdaptiveMemoryV5` (`64 x 64`) and `PFAdaptiveMemoryV6` (`d_k = 128, d_v = 256`) maintain a bounded 2D associative state $M_t \in \mathbb{R}^{d_k \times d_v}$:

$$\begin{aligned}
k_t &= \tanh(x_t W_K) \in \mathbb{R}^{d_k}, \qquad v_t = \tanh(x_t W_V) \in \mathbb{R}^{d_v}, \qquad q_t = \frac{\tanh(x_t W_Q)}{\sqrt{d_k}} \in \mathbb{R}^{d_k} \\
w_t &= \sigma(x_t W_{\text{write}} + b_{\text{write}}) \in (0, 1), \qquad e_t = \sigma(x_t W_{\text{erase}} + b_{\text{erase}}) \in (0, 1)^{d_k} \\
M_t &= M_{t-1} \odot \left(\mathbf{1} - (w_t e_t) \mathbf{1}_{d_v}^\top\right) + w_t \left(k_t v_t^\top\right) \\
r_t &= q_t^\top M_t \in \mathbb{R}^{d_v}
\end{aligned}$$

The concatenated memory readout $u_t = [s_{\text{fast},t} \;\|\; s_{\text{mid},t} \;\|\; s_{\text{slow},t} \;\|\; s_{\text{ultra},t} \;\|\; r_t] \in \mathbb{R}^{d_m}$ ($d_m = 320$ in `V1`, $1280$ in `V2-10M`) is combined with the phrase residual (`V2-10M`), RMS-normalized, and blended with a residual highway ($\beta = 0.05$):

$$h_{\text{mem},t} = \gamma_{\text{state}} \odot \text{RMSNorm}\!\left(u_t + s_{\text{phrase},t} W_{\text{phraseOut}}\right) + \beta \odot u_{\text{prev},t}$$

During batched sequence training (`forwardSequenceFused`), all 17 input-dependent linear projections ($W_{R,\cdot}, W_{B,\cdot}, W_{G,\cdot}, W_K, W_V, W_Q, W_{\text{write}}, W_{\text{erase}}$) are concatenated along columns and executed as **one fused Metal GEMM** `[B*T, D] x [D, G]` prior to time-stepping.

---

## 5. Context-Modulated Hierarchical Computation & Adaptive Early Exit

In `PFUnifiedNeuralArchitectureV1`, hierarchical stages (`192 -> 288 -> 384`) transformed only $x_t$. `PFUnifiedNeuralArchitectureV2-10M` (`768 -> 1152 -> 1536`) injects recurrent memory context $h_{\text{mem},t}$ into every hierarchical stage via learnable elementwise gates $g^{(1)}, g^{(2)}, g^{(3)}$ (with a rank-$96$ bottleneck on Stage 3):

$$\begin{aligned}
h_t^{(1)} &= \max\!\left(0,\; x_t W_1 + b_1 + g^{(1)} \odot \tanh(h_{\text{mem},t} W_{m\to 1})\right) \in \mathbb{R}^{768} \\
h_t^{(2)} &= \max\!\left(0,\; h_t^{(1)} W_{1\to 2} + b_{1\to 2} + g^{(2)} \odot \tanh(h_{\text{mem},t} W_{m\to 2})\right) \in \mathbb{R}^{1152} \\
c_t^{(3)} &= \tanh(h_{\text{mem},t} W_{m\to \text{ctx}}) W_{\text{ctx}\to 3}, \qquad W_{m\to \text{ctx}} \in \mathbb{R}^{1280 \times 96} \\
h_t^{(3)} &= \max\!\left(0,\; h_t^{(2)} W_{2\to 3} + b_{2\to 3} + g^{(3)} \odot c_t^{(3)}\right) \in \mathbb{R}^{1536}
\end{aligned}$$

**Entropy-Guided Early Exit (Single-Step Inference)**: When `allowEarlyExit = true`, intermediate heads $z_t^{(s)} = h_t^{(s)} W_{\text{exit},s} + b_{\text{exit},s}$ ($s \in \{1, 2\}$) compute Shannon entropy $H(p_t^{(s)}) = -\sum_{v=0}^{263} p_{t,v}^{(s)} \ln(p_{t,v}^{(s)} + 10^{-9})$ and return immediately if $H(p_t^{(s)}) \le \tau_{\text{exit}}$ (`1.20` nats in `V1`, `1.10` nats in `V2-10M`).

---

## 6. Variance-Bounded Output Projection, Cross-Entropy & Dialogue Masking

The final representation $f_t = [h_t^{(3)} \;\|\; h_{\text{mem},t}] \in \mathbb{R}^{d_f}$ ($704$ in `V1`, $2816$ in `V2-10M`) undergoes LayerNorm followed by calibrated projection:

$$z_t = \text{LayerNorm}(f_t) W_{\text{out}} + b_{\text{out}} \in \mathbb{R}^{264}, \qquad W_{\text{out}} \sim \mathcal{N}\!\left(0, \left(\frac{0.05}{\sqrt{d_f}}\right)^2\right)$$

Bounding initial logit variance ($\sigma_z^2 \ll 0.15$) ensures untrained negative log-likelihood starts at the theoretical uniform entropy $\ln(264) \approx 5.5759$ nats rather than $\approx 10.65$ nats.

Given target bytes $y_{b,t} \in \{0, \dots, 263\}$ and optional combined validity/dialogue response mask $M_{b,t} \in \{0, 1\}$ (`0` on `<PAD>` and `<USER_TURN>` prompt tokens; `1` on `<ASSISTANT_TURN>` response tokens and standard prose):

$$\text{NLL}_{b,t} = \ln\!\left(\sum_{v=0}^{263} e^{z_{b,t,v}}\right) - z_{b,t,y_{b,t}}, \qquad \mathcal{L} = \frac{\sum_{b,t} M_{b,t} \, \text{NLL}_{b,t}}{\max\!\left(1, \sum_{b,t} M_{b,t}\right)}$$

---

## 7. TBPTT, GPU Gradient Clipping & 8-Bit `PFMetalOptimizerV2`

1. **Truncated Backpropagation Through Time (TBPTT)**: Sequences are streamed in `[B, K]` windows ($K = 128$). Across chunk boundaries, recurrent bands and associative matrices are materialized and re-wrapped as detached leaf `MLXArray` tensors so long-horizon context persists forward while autograd tape memory remains $O(K)$.
2. **GPU-Resident Global Gradient Clipping** (`Sources/PFTraining/GradientEngine.swift`): Global norm $\|g\|_2 = \sqrt{\sum_p \|g_p\|_2^2}$ and scaling factor $\min(1, G_{\max} / (\|g\|_2 + 10^{-6}))$ execute entirely as lazy Metal graph tensors without `.item()` host stalls.
3. **Calibrated 8-Bit Block-Quantized Optimizer** (`Sources/PFTraining/PFMetalOptimizerV2.swift`, block size $B_q = 32$):
   - Stores first moment $m$ and square-root second moment $s = \sqrt{v}$ in `Int8` tensors `qM, qV` with `Float32` per-block maxima `scaleM, scaleV` (`2.25` bytes/param vs. `8.0` bytes/param in FP32 AdamW $\implies \approx 71.88\%$ state memory reduction).
   - Applies bias correction $\hat{m}_t = m_t / (1 - \beta_1^t)$, $\hat{v}_t = v_t / (1 - \beta_2^t)$ with scale-invariant denominator protection:

$$\theta_t = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\max\!\left(\sqrt{\hat{v}_t} + \epsilon,\; 0.05\,|\hat{m}_t|\right)}$$

achieving $\cos(\Delta \theta_{\text{8bit}}, \Delta \theta_{\text{FP32}}) \approx 0.98$ in unit calibration tests.

---

## 8. Knowledge-Preserving Parameter Expansion (`874,425 -> 10,130,329`)

Implemented in `Sources/PFGrowth/UnifiedKnowledgeExpansion.swift`:

1. **Embedding Duplication ($k_{\text{in}} = 2$)**: $E_{\text{V2}} = [E_{\text{V1}} \;\|\; E_{\text{V1}}] \in \mathbb{R}^{264 \times 512}$.
2. **Subspace-Isometric $4\times$ Block Replication + Zero-Sum Symmetry Breaking**: For any source weight $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ expanded by $(k_{\text{in}}, k_{\text{out}})$, columns are replicated $k_{\text{out}}$ times with factor $\frac{1}{k_{\text{in}}}$ and rows are stacked in $(+\Delta_p, -\Delta_p)$ Gaussian pairs ($\Delta_p \sim \mathcal{N}(0, \epsilon_{\text{sym}}^2)$, $\epsilon_{\text{sym}} = 5 \times 10^{-4}$):

$$\sum_{i=1}^{k_{\text{in}}} \left(\frac{1}{k_{\text{in}}} W_{\text{rep}} + (-1)^{i-1}\Delta_{\lceil i/2 \rceil}\right) = W_{\text{rep}}$$

Because identical replicated vectors have identical mean and mean-square values, both `RMSNorm` and `LayerNorm` statistics remain invariant at $t=0$, while opposing $\pm\Delta_p$ blocks receive distinct gradients on step 1.
3. **Associative Matrix Inner-Product Compensation**: Expanding $d_k: 64 \to 128$ multiplies $q_t^\top k_t$ by $\frac{2}{\sqrt{2}} = \sqrt{2}$; setting `normGammaState[1024..<1280]` scaled accordingly and initializing new `V2` pathways (`wPhraseOut = 0`, `gateStage1/2/3 = 0`) yields $t=0$ validation NLL `2.219920` vs. source `2.219913` (`Mean JSD = 3.12e-7` nats).

---

## 9. Implemented vs. Conceptual / Future Architectures

- **Implemented & Active**: `PFUnifiedNeuralArchitectureV1` (`874,425` params), `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` params), `PFRT-1B-Parallel-Dense-27L` (`1,020,836,616` params — 27-layer affine parallel-scan architecture verified for runtime memory instantiation), `PFMetalOptimizerV2`, `UnifiedKnowledgeExpansion`, `PFAdaptiveCorpusScheduler`, `PFSustainedLearningEngineV3`.
- **Planned Research Proposals (Not Yet Implemented)**: Custom Metal parallel prefix-scan kernels for `PFAdaptiveMemoryV6`, and unified-family scaling beyond `10.13M` (`PFUnified-50M` through `PFUnified-1B`).
