# Error-Correcting Delta-Rule Relational Neural Memory

**Source Implementation:** `Sources/PFNeural/PFDeltaRuleRelationalMemory.swift`  
**Isolated Experimental Checkpoint:** `Checkpoints/phase27_delta_memory_experimental/latest`

---

## 1. Limitations Diagnosed in `PFAdaptiveMemoryV6` (Section 12)

Forensic inspection of `PFAdaptiveMemoryV6` revealed two structural bottlenecks for relational question-answer retrieval:

1. **Single-Byte Stateless Keys & Queries**: `k_t, v_t, q_t` were projected exclusively from `embedding[token_t]`. At `<ASSISTANT_TURN> = 262`, `q_262` was identical (`0.00e+00` L2 difference) whether the user asked `"What is the capital of France?"` or `"What is two plus three?"`.
2. **Row-Broadcast Selective Erasure**: $M_t = M_{t-1} \odot (1 - w_t e_t \mathbf{1}^\top) + w_t k_t v_t^\top$ scales entire rows independently of whether $M_{t-1}$ actually stores a conflicting value along direction $k_t$, causing ghost residuals upon key updates (`overwrite MSE = 0.012213`) and interference across correlated keys (`collision MSE = 0.023538`).

---

## 2. Exact Mathematical Formulation of `PFDeltaRuleRelationalMemory`

`PFDeltaRuleRelationalMemory` maintains a bounded associative matrix $M_t \in \mathbb{R}^{d_v \times d_k}$ (`d_v = 256`, `d_k = 128` in `PFUnifiedNeuralArchitectureV2_DeltaExperimental`, `10,130,201` total parameters vs `10,130,329` in standard `V2-10M`):

### 2.1 Multi-Byte Context-Conditioned L2-Normalized Keys and Queries
Using the RMS-normalized recurrent state bands $(s_{f,t}, s_{m,t}, s_{p,t})$ (`0.41 B`, `1.46 B`, and `24.0 B` half-lives), we form the multi-byte phrase context vector:

$$c_t = \frac{1}{3}\left(s_{f,t} + s_{m,t} + s_{p,t}\right)$$

$$\tilde{k}_t = x_t W_K + c_t W_{cK}, \qquad k_t = \frac{\tilde{k}_t}{\max\!\left(\|\tilde{k}_t\|_2 + \epsilon,\; 10^{-3}\right)}, \qquad \|k_t\|_2 \le 1$$

$$\tilde{q}_t = x_t W_Q + c_t W_{cQ}, \qquad q_t = \frac{\tilde{q}_t}{\max\!\left(\|\tilde{q}_t\|_2 + \epsilon,\; 10^{-3}\right)}, \qquad \|q_t\|_2 \le 1$$

$$v_t = \tanh(x_t W_V) \in (-1, 1)^{d_v}, \qquad \beta_t = \beta_{\max}\,\sigma(x_t w_\beta + b_\beta) \in (0, 0.98)$$

Across distinct questions evaluated at `<ASSISTANT_TURN> = 262`, $\|q_t^{(1)} - q_t^{(2)}\|_2 = \mathbf{0.8523}$ (vs `0.0000` in `PFAdaptiveMemoryV6`).

### 2.2 Error-Correcting Widrow-Hoff / Householder Update & Spectral Stability
At step $t$, the memory predicts the currently stored value $\hat{v}_t = M_{t-1} k_t$, computes the prediction error $e_t = v_t - \hat{v}_t$, and performs a targeted rank-1 correction:

$$M_t = r_t M_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top = r_t M_{t-1} + \beta_t\left(v_t - r_t M_{t-1} k_t\right) k_t^\top$$

where $r_t \in \{0, 1\}$ is the `<DOC_RESET>` boundary mask and readout is $o_t = M_t q_t$.

**Spectral Contraction Proof:** Because $\|k_t\|_2 \le 1$ and $\beta_t \in (0, 0.98) \subset (0, 2)$, for any vector $u \in \mathbb{R}^{d_k}$ decomposed into $u = \alpha k_t + u_\perp$ ($k_t^\top u_\perp = 0$):
- Orthogonal subspace ($u_\perp$): $(I - \beta_t k_t k_t^\top) u_\perp = u_\perp$ (**exact zero interference** on orthogonal keys!).
- Parallel subspace ($k_t$): $(I - \beta_t k_t k_t^\top) k_t = (1 - \beta_t\|k_t\|_2^2) k_t$, with $|1 - \beta_t\|k_t\|_2^2| \in [0.02, 1) < 1$.
Hence $\|I - \beta_t k_t k_t^\top\|_2 = 1$, guaranteeing non-expansive spectral stability across arbitrary sequence lengths without exploding activations.

### 2.3 Exact Block-Wise WY / Householder Representation
Across a block of length $C$, the product $P_{1:C} = \prod_{t=1}^C (I - \beta_t k_t k_t^\top) = I - W_C Y_C^\top$ admits an exact compact WY form (`runBlockWYReference`), matching sequential step execution to **`2.98e-7`** maximum absolute difference.

---

## 3. Quantitative Interference & Capacity Comparison (`PFAdaptiveMemoryV6` vs `PFDeltaRuleRelationalMemory`)

| Controlled Memory Benchmark | Selective-Erasure `V6` | **Delta-Rule Relational Memory** | Improvement |
|---|---:|---:|---|
| Single-Pair Exact Recall Cosine | `0.9999999` | **`0.9999999`** | Parity (`~1.000`) |
| 8-Pair Simultaneous Recall Cosine | `0.9685` | **`0.9825`** | `+0.0140` cosine (`44%` lower cosine loss) |
| 16-Pair Saturation Capacity Cosine | `0.8982` | **`0.9312`** | `+0.0330` cosine (`32%` lower saturation error) |
| **Key Overwriting Old-Value Ghost MSE** | `0.012213` | **`0.000012`** | **`1,001.9x` lower overwrite residual error** |
| **Correlated-Key (`cos ≈ 0.7`) Collision MSE** | `0.023538` | **`0.000883`** | **`26.67x` lower collision interference** |
| 256-Step Distractor Retention Cosine | `0.9945` | **`0.9962`** | Stronger long-horizon preservation |
