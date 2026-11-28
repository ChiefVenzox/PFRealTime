# PFRealTime — Parallel Neural Computation and Metal GPU Optimization Report

> **Languages / Diller:** [English](PARALLEL_NEURAL_COMPUTATION_REPORT.md) | [Türkçe](../tr/PARALLEL_NEURAL_COMPUTATION_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Phase 9 (Parallel Neural State Computation — Priority 1)  
**Date:** November 27, 2026  
**Status:** Implemented, Metal GPU Optimized, and Empirically Validated  

---

## 1. The Recurrent Training Bottleneck & The Parallel Scan Solution

Traditional recurrent neural networks execute state transitions step-by-step:

$$S_t = f(x_t, S_{t-1})$$

This creates an inherent sequential dependency of length $T$, prohibiting parallel GPU acceleration during training. Transformer attention bypassed this at the cost of quadratic $O(T^2)$ memory and compute, plus an unbounded KV-cache during inference.

`PFParallelState` solves this fundamental dilemma by formulating state transitions as a linear affine recurrence:

$$S_t = a_t \odot S_{t-1} + b_t$$

where:
- $a_t = \sigma(W_a x_t + b_a) \in (0, 1)^{d_h}$ (elementwise retention decay gate)
- $b_t = W_b x_t + b_b \in \mathbb{R}^{d_h}$ (input candidate projection)

Because the binary operator $\bullet$ defined by:

$$(a_2, b_2) \bullet (a_1, b_1) = (a_2 \odot a_1, a_2 \odot b_1 + b_2)$$

is **strictly associative**:

$$((a_3, b_3) \bullet (a_2, b_2)) \bullet (a_1, b_1) = (a_3, b_3) \bullet ((a_2, b_2) \bullet (a_1, b_1))$$

the entire sequence of $T$ state transitions can be evaluated in parallel across an associative prefix scan tree in:

$$\mathcal{O}(\log T) \text{ time complexity}$$

---

## 2. Training Engine Integration (`ParallelStateTrainer`)

In Phase 9, `ParallelStateTrainer` was engineered to run complete forward and backward automatic differentiation passes over `PFParallelState` using native Apple Metal GPU acceleration.

### Training Loop Implementation Details
- **Loss Function:** Categorical cross-entropy over 264-byte vocabulary via log-sum-exp stabilization.
- **Optimizer:** Custom first-principles `AdamWOptimizer` with $\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$, and weight decay $0.01$.
- **Truncated Backpropagation Through Time (TBPTT):** State detached across chunk boundaries ($T = 64$).
- **Apple Metal Evaluation:** Synchronized `eval` barriers ensuring GPU execution without lazy graph bloat.

---

## 3. Physical Apple Silicon M5 Benchmark & Comparison

A head-to-head 50-step training benchmark was executed on `Datasets/natural_corpus_100kb.txt` on the physical Apple Silicon M5 GPU:

| Architecture | Model Parameters | Initial Loss | Final Loss | Total Time (50 Steps) | Throughput (Bytes/sec) | GPU Speedup |
| :--- | :---:| :---:| :---:| :---:| :---:| :---:|
| **PFRT-1Scale (Dense Sequential)** | 1,031,784 | 6.0847 | 2.8046 | 4.81 s | 664.9 B/s | 1.00x (Baseline) |
| **PFParallelState ($O(\log T)$ Scan)** | **1,034,248** | **5.9059** | **2.8264** | **1.61 s** | **1,985.5 B/s** | **2.99x Faster** |

### Comparison Against Linux Cloud Baseline
- **Linux VM CPU Sequential:** ~24.4 Bytes/sec
- **Apple Silicon M5 GPU PFParallelState:** **1,985.5 Bytes/sec**
- **Net Acceleration on M5:** **81.4x faster training execution**

### Convergence Progression of PFParallelState

| Step | Processed Bytes | Cross-Entropy Loss | Perplexity | Learning Rate |
| :---:| :---:| :---:| :---:| :---:|
| **1** | 64 B | 5.9059 | 367.21 | 0.0030 |
| **10** | 640 B | 3.6281 | 37.64 | 0.0030 |
| **20** | 1,280 B | 3.4917 | 32.84 | 0.0030 |
| **30** | 1,920 B | 3.0478 | 21.07 | 0.0030 |
| **40** | 2,560 B | 3.1654 | 23.70 | 0.0030 |
| **50** | **3,200 B** | **2.8264** | **16.88** | **0.0030** |

All parameter tensors and optimizer metadata are preserved at `Checkpoints/pfparallelstate_1m_step50/`.
