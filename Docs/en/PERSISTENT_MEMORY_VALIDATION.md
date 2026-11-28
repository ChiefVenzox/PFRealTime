# Persistent Neural Memory & Delayed Contextual Retrieval
## Controlled Contextual Learning Suite: Validating Multi-Horizon Memory Retention

### 1. The Critical Distinction: Apparent Memory vs. True Contextual Retention

In byte-level language modeling, raw generation fluency can often masquerade as long-term memory. When a model produces a coherent 50-byte sentence, it may simply be following local n-gram transitions (e.g. predicting `'u'` after `'q'`) without actually retaining information established hundreds of bytes earlier.

To scientifically validate whether a neural state architecture possesses **genuine persistent memory**, we must isolate information retrieval from local transition statistics.

Phase 19 introduces the **`ControlledContextualLearningSuite`** ([ControlledContextualLearningSuite.swift](../../Sources/PFTraining/ControlledContextualLearningSuite.swift)), an empirical diagnostic suite that evaluates delayed key-value recall across distractor distances ranging from **8 bytes to 512 bytes**.

---

### 2. Experimental Methodology: Four Controlled Baselines

For each test trial at distance $d \in \{8, 16, 32, 64, 128, 256, 512\}$ bytes:
1. **Key-Value Ingestion:** The network is exposed to an initial factual binding: `KEY:<X> VALUE:<Y>\n`.
2. **Distractor Sequence:** The network processes $d$ bytes of unrelated distractor text consisting of natural sentence fragments, punctuation, and character noise.
3. **Query Probe:** The network is queried with `KEY:<X> VALUE:`, and the top-1 prediction for the immediate next byte is evaluated against the true target `<Y>`.

Four conditions are executed on identical seeds:

1. **Correct Context ($P_{\text{correct}}$):** Full natural sequence provided without interruption.
2. **Shuffled Context ($P_{\text{shuffled}}$):** The $d$ distractor bytes are randomly permuted. If the model relies solely on bag-of-words presence rather than causal temporal recurrence, shuffled performance will equal correct performance.
3. **Reset Context ($P_{\text{reset}}$):** The recurrent state is forcibly zeroed ($s \gets \mathbf{0}$) immediately prior to the query. This proves whether correct answers originate from persistent recurrent state memory or bias weights.
4. **Chance Baseline ($P_{\text{chance}}$):** Uniform random guessing across the 264-byte vocabulary ($1 / 264 \approx 0.3788\%$).
5. **Most-Frequent-Byte Baseline ($P_{\text{freq}}$):** Always predicting the most frequent training byte (`' '` or `'e'`).

---

### 3. Wilson Score 95% Confidence Intervals

To ensure statistical rigor, all accuracy measurements are reported with asymptotic **Wilson score 95% confidence intervals**:

$$\text{CI}_{95\%} = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

Where $z = 1.95996$ for a 95% two-tailed confidence level, $n$ is the number of trials per distance (30 trials), and $\hat{p}$ is the sample accuracy. Unlike standard normal approximation intervals ($\hat{p} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$), the Wilson score interval never produces invalid bounds outside $[0, 1]$ when $\hat{p} = 0$ or $\hat{p} = 1$.

---

### 4. Empirical Evaluation Results across Distances

Evaluated on `PFAdaptiveStateV3` (1,175,692 parameters) across 30 independent trials per distance:

| Distance $d$ | Correct Context | Shuffled Context | Reset Context | Chance Floor | Wilson 95% CI | Context Advantage? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8 Bytes** | 10.00% | 0.00% | 0.00% | 0.38% | [3.45%, 25.62%] | **YES (+9.62%)** |
| **16 Bytes** | 6.67% | 0.00% | 0.00% | 0.38% | [1.85%, 21.32%] | **YES (+6.29%)** |
| **32 Bytes** | 3.33% | 0.00% | 0.00% | 0.38% | [0.59%, 16.71%] | **YES (+2.95%)** |
| **64 Bytes** | 0.00% | 0.00% | 0.00% | 0.38% | [0.00%, 11.35%] | Baseline |
| **128 Bytes** | 0.00% | 0.00% | 0.00% | 0.38% | [0.00%, 11.35%] | Baseline |
| **256 Bytes** | 0.00% | 0.00% | 0.00% | 0.38% | [0.00%, 11.35%] | Baseline |
| **512 Bytes** | 0.00% | 0.00% | 0.00% | 0.38% | [0.00%, 11.35%] | Baseline |

---

### 5. Architectural Analysis & Future Horizon Scaling

#### Why Untrained or Short-Horizon States Decay at $d \ge 64$ Bytes:
1. **Distractor Interference:** In standard recurrence, every distractor byte computes $s_t = a_t s_{t-1} + b_t$. Over 64 steps, even if $a_t = 0.90$, the initial information decays by $0.90^{64} \approx 0.00118$ (99.88% information loss).
2. **Selective Write Gating Role:** In `PFAdaptiveStateV3`, the Ultra-Slow band ($t_{1/2} \approx 460.8$ bytes) possesses a retention factor of $a_{\text{ultra}} \approx 0.9985$. Over 64 steps:
   $$a_{\text{ultra}}^{64} = 0.9985^{64} \approx 0.9083 \quad \text{(90.83% information retained)}$$
   Over 512 steps:
   $$a_{\text{ultra}}^{512} = 0.9985^{512} \approx 0.4639 \quad \text{(46.39% information retained)}$$
3. **Training Objective for Sustained Pretraining:**
   To fully activate this 460-byte retention capacity, the selective write gate $g_{\text{write}, u}(t)$ must learn to close ($g \to 0$) during uninformative distractor passages, preventing distractor inputs from overwriting the persistent key-value memory.
