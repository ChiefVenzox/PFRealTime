# Phase 26 — Parallel Backward Propagation & Exact Adjoint VJP Validation

## 1. Exact Adjoint Derivations Implemented in Metal
Every custom Metal forward kernel in `PFMetalAssociativeScan.swift` is paired with an exact analytical Vector-Jacobian Product (`CustomFunction { Forward { ... } VJP { ... } }`):

1. **Reverse-Time Parallel Prefix Scan VJP (`pf_affine_single_block_scan_bwd`)**:
   For $s_t = (m_t a_t) s_{t-1} + b_t$, the adjoint recurrence $\lambda_t = g_t + (m_{t+1} a_{t+1}) \lambda_{t+1}$ is itself an affine linear recurrence in reverse time $u = T - 1 - t$! It is solved in $O(\log T)$ parallel depth in threadgroup SRAM, yielding $\frac{\partial \mathcal{L}}{\partial b_t} = \lambda_t$, $\frac{\partial \mathcal{L}}{\partial a_t} = \lambda_t m_t s_{t-1}$, and $\frac{\partial \mathcal{L}}{\partial s_0} = m_0 a_0 \lambda_0$.
2. **Zero-Atomic Two-Pass Matrix Memory VJP (`pf_matrix_memory_v6_bwd_bk` & `pf_matrix_memory_v6_bwd_bv`)**:
   Decomposes the reverse adjoint over `[B, 128, 256]` into a `(B * K)` pass reducing across `v = 0..<256` via `simd_sum` (for `d_key`, `d_query`, `d_eg`, `d_wg`, `d_initMat` using 64-step register checkpoints) and a companion `(B * V)` pass reducing across `k = 0..<128` (for `d_val`), achieving **zero atomic float contention** and **zero `[B, T, 128, 256]` DRAM allocation**.
3. **Exact `RMSNorm` Jacobian Band VJP (`pf_rms_band_exact_bwd`)**:
   Computes exact reverse gradients through $s_t = \text{un}_t \cdot r_t$ ($r_t = \text{rsqrt}(\frac{1}{D}\|\text{un}_t\|_2^2 + \epsilon)$) via:
   $$\nabla_{\text{un}_t} \mathcal{L} = r_t \Big( g_{s_t} - s_t \cdot \frac{1}{D}\sum_{d=1}^{D} g_{s_t,d}\, s_{t,d} \Big)$$

## 2. Measured Gradient & Parameter-Update Equivalence

| Validation Benchmark | Max Abs Grad Error | Relative L2 Grad Error | Gradient Cosine Similarity | Finite-Diff Error |
|---|---:|---:|---:|---:|
| Short Affine Scan (`T=32, B=2`) | `9.31e-10` | `8.90e-8` | `1.0000000` | `1.42e-4` ($h=10^{-3}$) |
| Standard + `<DOC_RESET>` (`T=128, B=4`) | `4.66e-10` | `9.92e-8` | `1.0000001` | — |
| Multi-Block Scan (`T=640, B=2`) | `4.66e-10` | `8.86e-8` | `1.0000000` | — |
| Long Sequence Scan (`T=1024, B=2`) | `1.86e-9` | `1.15e-7` | `1.0000001` | — |
| Near-Zero Retention ($a \approx 10^{-4}$) | `4.66e-10` | `2.47e-8` | `1.0000001` | — |
| Near-One Retention ($a \approx 0.9997$) | `5.96e-7` | `4.12e-7` | `0.99999994` | — |
| **Full `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` params)** | — | **`7.37e-4` (`0.074%`)** | **`0.99999976`** | **1-Step `PFMetalOptimizerV2` Max Weight Diff: `3.94e-4`** |

Zero `NaN` or `Inf` gradients occurred across all `2,779` production training steps (`numericalAnomalies = 0`). Classification: **Validated**.
