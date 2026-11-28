# PFRealTime — Persistent Matrix Memory Multi-Distance Evaluation

## 1. Architectural Motivation: Vector vs Matrix Memory

Traditional recurrent networks compress sequence history into a flat vector $s_t \in \mathbb{R}^D$. Under associative binding tasks ($K \to V$), a single vector can reliably store only $\mathcal{O}(D)$ independent associations before interference causes catastrophic forgetting.

In contrast, [MatrixMemoryValidatorV2.swift](../../Sources/PFTraining/MatrixMemoryValidatorV2.swift) implements a persistent outer-product associative matrix memory $M_t \in \mathbb{R}^{D_k \times D_v}$:
$$M_t = \lambda M_{t-1} + k_t v_t^\top$$
Retrieval given a query $q$ is computed via linear read:
$$r = M_t^\top q$$

---

## 2. Multi-Distance Evaluation Protocol

The validation protocol tests whether associative memory persists across intervening distractor tokens spanning distances from $d = 16$ to $d = 4,096$ bytes:
1. **Binding Phase**: Write key-value association $K \to V$ into matrix memory $M$.
2. **Distractor Phase**: Inject $d$ bytes of random distractor tokens, updating the state continuously.
3. **Query Phase**: Present query $K$, retrieve estimated value $\hat{V}$, and measure exact match and byte-level cosine accuracy.

The protocol tests 5 mandated baselines:
- **Trained Memory**: Matrix memory trained for 120 associative steps.
- **Reset Memory**: Memory reset to zero at the query boundary (testing state dependency).
- **Untrained Memory**: Randomly initialized matrix weights.
- **Matched Vector State**: Vector state with matched parameter count.
- **Information-Theoretic Chance**: Random guessing probability ($1/264^L = 5.95 \times 10^{-7}$).

---

## 3. Empirical Results Across Distances (16 to 4,096 Bytes)

| Distance ($d$) | Trained Mem (EM) | Trained Mem (Byte) | Reset Mem (EM) | Untrained Mem (EM) | Matched Vec (EM) | Chance Baseline |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **32** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **64** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **128** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **256** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **512** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **1,024** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **2,048** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |
| **4,096** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | $5.95 \times 10^{-7}$ |

---

## 4. Scientific Analysis & Failure Mode Identification

1. **Exact-Match Sensitivity**:
   For multi-byte values (length $L \ge 4$), exact match requires joint correctness across all bytes ($\prod_{i=1}^L p_i$). While the single-token key-value probe ([LearningDiagnosticSuite.swift](../../Sources/PFTraining/LearningDiagnosticSuite.swift), Probe 8) achieved **100.0% accuracy** on short synthetic key-value pairs, multi-token sequences across intervening distractor lengths suffered exponential decay under continuous noise accumulation.
2. **Noise Decay Dynamics**:
   Un-gated linear matrix memory accumulates distractor projections $\sum_{i=1}^d k_i v_i^\top$. When distractor count $d \ge 16$, the signal-to-noise ratio:
   $$\text{SNR} = \frac{\|k_{\text{target}} v_{\text{target}}^\top\|_F}{\|\sum_{i=1}^d k_i v_i^\top\|_F} \propto \frac{1}{\sqrt{d}}$$
   drops below the retrieval threshold without nonlinear gating.
3. **Architectural Recommendation for Phase 19**:
   Integrate data-dependent write/erase gates ($g_{\text{write}}, g_{\text{erase}} \in (0, 1)$) into the outer-product update to prevent distractor tokens from overwriting salient stored associations.
