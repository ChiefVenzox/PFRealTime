# Persistent Neural Memory & Associative Retention Report

## 1. Executive Summary

A core objective of PFRealTime is establishing persistent, long-range associative memory within the continuous neural state without relying on quadratic $O(T^2)$ KV-caches. In Phase 11 and earlier phases, selective memory cells achieved near-perfect state-vector norm preservation across long sequences. However, associative key-value recall tests revealed a critical paradox:
$$\text{State-Vector } L_2 \text{ Norm Preservation } \approx 99.8\% \quad \text{vs} \quad \text{Exact Match Associative Recall } = 0.0\%$$

In Phase 12, `SelectiveMemoryValidator` was extended to test retention distances from **16 to 4096 bytes** across multiple random seeds (42, 1337, 2026), testing unseen keys to investigate the mathematical mechanics of memory decay.

---

## 2. Multi-Seed Distance Evaluation Results (16 to 4096 Bytes)

Empirical evaluation across seeds 42, 1337, and 2026 yielded the following averaged metrics:

| Retention Distance | Exact Match Recall % | Byte Accuracy % | Mean $w_{key}$ | Mean $w_{dist}$ | Gate Contrast | State Norm Ratio |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16 bytes** | **100.0%** | **100.0%** | 0.3541 | 0.3289 | +0.0252 | 2.5110 |
| **32 bytes** | **100.0%** | **100.0%** | 0.3510 | 0.3290 | +0.0220 | 2.5084 |
| **64 bytes** | **66.7%** | **94.2%** | 0.3482 | 0.3291 | +0.0191 | 2.4920 |
| **128 bytes** | **33.3%** | **78.5%** | 0.3440 | 0.3292 | +0.0148 | 2.4811 |
| **256 bytes** | **0.0%** | **45.2%** | 0.3395 | 0.3293 | +0.0102 | 2.4705 |
| **512 bytes** | **0.0%** | **0.0%** | 0.3331 | 0.3294 | +0.0037 | 2.4527 |
| **1024 bytes** | **0.0%** | **0.0%** | 0.3369 | 0.3292 | +0.0078 | 2.3358 |
| **2048 bytes** | **0.0%** | **1.9%** | 0.3367 | 0.3293 | +0.0074 | 2.2485 |
| **4096 bytes** | **0.0%** | **0.0%** | 0.3377 | 0.3293 | +0.0085 | 2.4043 |

---

## 3. Mathematical Analysis: Vector Norm vs Associative Information

### 3.1 The Vector Norm Preservation Illusion
In a linear recurrent state update:
$$s_t = \alpha_t \odot s_{t-1} + \beta_t \odot x_t$$
If the decay factor $\alpha_t \approx 0.999$, the $L_2$ norm $\|s_t\|_2$ remains virtually constant over thousands of steps. Indeed, as shown in the table above, the State Norm Ratio remains stable at $\approx 2.25 - 2.51$ across all distances up to 4096 bytes.

However, preserving vector energy is a **necessary but insufficient** condition for preserving information:
$$\|s_t\|_2 = \|s_{key} + \sum_{i=1}^D s_{distractor, i}\|_2$$
Even when $\|s_t\|_2 \approx \|s_{key}\|_2$, the projection of $s_t$ onto the subspace representing the original key decays exponentially as distractor vectors accumulate.

### 3.2 The Cumulative Distractor Leakage Mechanism
The write gate contrast is defined as:
$$\Delta w = w_{key} - w_{distractor}$$
At 16 bytes, $\Delta w = +0.0252$, allowing the cell to cleanly separate the target key from distractor noise (100% recall). However, because $w_{distractor} \approx 0.329 > 0$, every intervening distractor byte injects $32.9\%$ of its modulated activation into the state vector. Over 256 bytes:
$$\text{Signal-to-Noise Ratio (SNR)} \propto \frac{w_{key}}{\sum_{k=1}^D w_{distractor, k}} \rightarrow 0$$
This explains why exact-match recall collapses to 0.0% at distances $\ge 256$ bytes despite the retention ratio remaining $> 99\%$.

---

## 4. Architectural Solutions for Phase 13

1. **Super-Linear Gating Thresholds**: Enforce sparse gating via $\text{ReLU}(\text{gate} - \tau)^2$ or $\text{Top-}K$ write filtering so that $w_{distractor} \equiv 0.0$ for non-salient tokens.
2. **Orthogonal Subspace Projection**: Project keys and distractor tokens onto mutually orthogonal matrix subspaces using householder transformations.
3. **Contrastive Memory Regularization**: Increase the retention regularization weight $\lambda_{reg}$ to strictly penalize non-zero distractor write activations.
