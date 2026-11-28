# PFRealTime — Persistent Neural Memory Dynamics and Empirical Recall Report

> **Languages / Diller:** [English](NEURAL_MEMORY_RESEARCH_REPORT.md) | [Türkçe](../tr/NEURAL_MEMORY_RESEARCH_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Phase 9 (Persistent Neural Memory — Priority 4)  
**Date:** November 27, 2026  
**Status:** Empirically Evaluated & Negative Results Documented  

---

## 1. Theoretical Motivation: Mitigating Compounding State Decay

In vanilla recurrent state equations, temporal decay or forgetting factors continuously degrade historical state:

$$S_t = (1 - \lambda) S_{t-1} + g_t \odot c_t$$

Over a distractor sequence of length $L$ where no salient information arrives, the initial stored vector $S_0$ decays exponentially:

$$\|S_L\| \propto (1 - \lambda)^L \cdot \|S_0\|$$

For typical decay factors such as $\lambda = 0.02$, information retention degrades rapidly across modest sequence lengths:
- At $L = 64$: $(1 - 0.02)^{64} = 0.2745$ (72.5% loss)
- At $L = 256$: $(1 - 0.02)^{256} = 0.0057$ (99.4% loss)
- At $L = 1024$: $(1 - 0.02)^{1024} = 1.05 \times 10^{-9}$ (Complete catastrophic amnesia)

### The `SelectiveMemoryCell` Hypothesis
To halt exponential decay, `SelectiveMemoryCell` introduces an input-conditioned write gate $w_t \in (0, 1)$:

$$w_t = \sigma(W_{write} x_t + b_{write})$$
$$S_t = (1 - w_t \odot g_t) \odot S_{t-1} + (w_t \odot g_t) \odot c_t$$

When non-salient noise or background distractor events arrive, the ideal write gate outputs $w_t \to 0$. In this regime:

$$(1 - 0) \cdot S_{t-1} = S_{t-1}$$

theoretically preserving stored memory across arbitrary sequence lengths without decay.

---

## 2. Associative Recall Empirical Evaluation

To test this mathematical hypothesis under strict scientific controls, a synthetic associative recall task was executed across lengths $L \in \{16, 32, 64, 128, 256, 512, 1024\}$:
1. **At $t=0$:** A randomized key vector $x_{key} \sim \mathcal{N}(0, I) \in \mathbb{R}^{64}$ is presented and written into the memory state $S_0 \in \mathbb{R}^{96}$.
2. **At $t \in [1, L]$:** $L$ distractor noise vectors $x_{noise} \sim \mathcal{N}(0, 0.01^2 I)$ are sequentially processed by the cell.
3. **At $t = L+1$:** The cosine similarity between the final state $S_L$ and the original key-encoded state $S_0$ is evaluated:

$$\text{CosineSim}(S_0, S_L) = \frac{\langle S_0, S_L \rangle}{\|S_0\| \cdot \|S_L\|}$$

### Measured Results

| Distractor Length $L$ | Measured State Retention ($\text{CosSim}$) | Standard Exponential Decay ($(0.98)^L$) | Information Preserved? |
| :---:| :---:| :---:| :--- |
| **16** | 0.0770 | 0.7238 | DEGRADED |
| **32** | 0.0155 | 0.5239 | DEGRADED |
| **64** | -0.2011 | 0.2745 | DEGRADED |
| **128** | -0.0995 | 0.0753 | DEGRADED |
| **256** | -0.0385 | 0.0057 | DEGRADED |
| **512** | -0.1372 | 0.0000 | DEGRADED |
| **1024** | -0.1601 | 0.0000 | DEGRADED |

---

## 3. Scientific Analysis & Preservation of Negative Results

In accordance with strict research integrity guidelines, we explicitly preserve this **negative result**:

### Why Did the Untrained Selective Memory Cell Fail to Preserve State?
1. **Uncalibrated Initial Gate Activations:** The cell weights were initialized from standard normal distributions ($W_{write} \sim \mathcal{N}(0, 1/\sqrt{d})$). For random low-magnitude inputs, the sigmoid activation produces:
   $$w_t = \sigma(W_{write} x_t + b_{write}) \approx \sigma(0) = 0.5$$
2. **Random Walk State Diffusion:** Because $w_t \approx 0.5$ at every step rather than $0.0$, the cell updates $50\%$ of its state on every distractor event. Over $L \ge 16$ steps, this repeated linear blending acts as a random walk in state space, completely decorrelating the final state $S_L$ from the initial memory $S_0$ ($\text{CosSim} \approx 0$).
3. **Core Scientific Conclusion:** **Selective write gating cannot function as a purely architectural inductive bias without explicit discriminative training.** The cell requires either:
   - Supervised or self-supervised task loss driving $w_t \to 0$ on non-salient tokens.
   - A strongly negative initial bias $b_{write} \ll -3.0$ enforcing a default "do-not-write" state until a high-magnitude salient event overrides the gate.

This finding directly guides the future Phase 10 curriculum training design.
