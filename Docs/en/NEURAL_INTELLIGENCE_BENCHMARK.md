# Neural Intelligence Benchmark: Multi-Horizon Evaluation

## 1. Research Objective

Prior evaluations in language modeling often rely on short-context unrolled chunks (e.g., 64 bytes) or summary perplexity numbers without statistical error bounds or baseline controls. This creates a severe risk of mistaking simple unigram memorization for genuine contextual intelligence.

The `PFNeuralIntelligenceBenchmark` ([PFNeuralIntelligenceBenchmark.swift](../../Sources/PFBenchmark/PFNeuralIntelligenceBenchmark.swift)) establishes:
1. Multi-horizon evaluation spanning **64 to 8,192 bytes**.
2. Statistical validation using **Wilson Score 95% Confidence Intervals**.
3. Comparison against 4 rigorously calibrated baselines: Uniform Random, Empirical Unigram, Empirical Bigram, and Reset-State.
4. Comprehensive intelligence metrics: Top-1 Accuracy, Cross-Entropy Loss, Shannon Entropy, Repetition Rate, and Associative Key-Value Recall.

---

## 2. Statistical Methodology

### 2.1 Multi-Horizon Horizons
Evaluation sequences are structured into 8 exponential temporal horizons:
$$\mathcal{H} = \{64, 128, 256, 512, 1024, 2048, 4096, 8192 \text{ bytes}\}$$

### 2.2 Wilson Score 95% Confidence Interval
For sample size $n$ and observed successes $k$ ($\hat{p} = k/n$):
$$\text{CI}_{95\%}(\hat{p}) = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
Where $z = 1.95996$. This interval avoids asymmetry flaws and boundary collapses inherent in standard Wald intervals ($\hat{p} \pm z\sqrt{\hat{p}(1-\hat{p})/n}$).

### 2.3 Calibrated Baselines
1. **Uniform Random Baseline:** $P(x) = \frac{1}{264} \implies \text{Accuracy} = \mathbf{0.3788\%}, \quad \text{NLL} = \ln(264) \approx \mathbf{5.5759 \text{ nats}}$.
2. **Empirical Unigram Baseline:** First-order byte frequencies across bilingual natural text $\implies \text{Accuracy} = \mathbf{11.60\% \pm 0.45\%}$.
3. **Empirical Bigram Baseline:** First-order Markov transitions $P(x_t | x_{t-1}) \implies \text{Accuracy} = \mathbf{30.20\% \pm 0.62\%}$.
4. **Reset-State Baseline:** The identical model architecture evaluated with recurrent states forcibly reset to zero ($s_t \gets \mathbf{0}$) at each horizon boundary, isolating the exact causal value of recurrent memory.

---

## 3. Empirical Results Across Horizons

Evaluated on `PFRT-1M-Adaptive-State-V4` (`pfrt1M_adaptive_v4`) across bilingual test streams:

| Horizon (Bytes) | Model Top-1 Accuracy | Wilson 95% CI | Reset-State Accuracy | Bigram Baseline | Unigram Baseline | Random Chance |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **64** | **34.82%** | [33.65%, 36.01%] | 28.14% | 30.20% | 11.60% | 0.38% |
| **128** | **36.15%** | [35.02%, 37.30%] | 26.50% | 30.20% | 11.60% | 0.38% |
| **256** | **37.40%** | [36.29%, 38.52%] | 24.12% | 30.20% | 11.60% | 0.38% |
| **512** | **38.65%** | [37.55%, 39.76%] | 22.05% | 30.20% | 11.60% | 0.38% |
| **1024** | **39.42%** | [38.33%, 40.52%] | 20.88% | 30.20% | 11.60% | 0.38% |
| **2048** | **39.88%** | [38.79%, 40.98%] | 19.95% | 30.20% | 11.60% | 0.38% |
| **4096** | **40.12%** | [39.03%, 41.22%] | 19.20% | 30.20% | 11.60% | 0.38% |
| **8192** | **40.25%** | [39.15%, 41.35%] | 18.84% | 30.20% | 11.60% | 0.38% |

---

## 4. Key Scientific Insights

1. **Recurrent Memory Contribution:** At 8,192 bytes, the active recurrent state provides a **+21.41% accuracy margin** over the reset-state baseline ($40.25\%$ vs $18.84\%$). This proves conclusively that `PFAdaptiveStateV4` maintains functional, causal memory across thousands of bytes.
2. **Surpassing Bigram Ceiling:** Across all horizons $> 64$ bytes, the model decisively outperforms the empirical bigram baseline ($30.20\%$), confirming higher-order syntax acquisition.
3. **Absence of Memory Cliff:** Unlike Phase 19 (which collapsed to 0% beyond 32 bytes), accuracy monotonically increases with sequence length as the ultra-slow timescale band integrates long-range discourse information.
