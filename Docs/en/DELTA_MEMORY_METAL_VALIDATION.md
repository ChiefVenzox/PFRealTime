# Native Apple Metal Acceleration & Exact Adjoint VJP Validation for Delta-Rule Memory

**Source Implementations:** `Sources/PFNeural/PFDeltaRuleRelationalMemory.swift`, `Sources/PFNeural/PFMetalAssociativeScan.metal`  
**Automated Unit Test:** `Phase27ComprehensiveTests.testDeltaRuleMetalEquivalenceExactVJPAndParameterBudget`

---

## 1. Custom Metal Kernel Design on Apple Silicon M5 (Section 13)

To train `[B, T, d_v=256, d_k=128]` Delta-Rule relational memory natively on Apple Silicon Metal without materializing `[B, T, 256, 128]` intermediate trajectory tensors in device DRAM (`which would consume 512 MB per forward pass at [4 × 1024]`):

1. **Register-Resident Forward Kernel (`pf_delta_rule_memory_fwd`)**:
   - Grid `(d_v, B, 1)` with threadgroup size `(128, 1, 1)` (`1` thread per key dimension `j ∈ 0..<d_k`, `1` threadgroup per matrix row `(b, i)`).
   - Each thread holds a **single FP32 register** `float m_ij` representing $M_t[b, i, j]$ across all $t = 0 \dots T-1$.
   - At each step $t$, `simd_sum` + `threadgroup_barrier` reduces $\hat{v}_{t,i} = \sum_j m_{ij} k_{t,j}$ in on-chip registers/SRAM, updates `m_ij += beta_t * (v_{t,i} - v_hat) * k_{t,j}`, reduces $o_{t,i} = \sum_j m_{ij} q_{t,j}$, and writes compact segment checkpoints every $K = 32$ steps (`32x` memory reduction!).
2. **Zero-Atomic Row-Grouped Segmented Reverse-Time Adjoint Kernel (`pf_delta_rule_memory_bwd`)**:
   - Groups $R = 8$ rows per threadgroup (`threadgroups = (ceil(d_v / 8), B, 1)`) so every thread accumulates partial cotangents across $8$ rows in registers before writing row-group partials cleanly without global floating-point atomic contention.
   - Replays each $K = 32$-step segment forward in registers from its saved checkpoint, then executes the exact reverse-time adjoint equations:
     - $G \leftarrow G + g_{o,t} q_t^\top$, $\quad \nabla q_t = M_t^\top g_{o,t}$
     - $u_t = G k_t$, $\quad \nabla v_t = \beta_t u_t$, $\quad \nabla \beta_t = u_t^\top e_t$
     - $\nabla k_t = \beta_t \left(G^\top e_t - M_{\text{prev}}^\top u_t\right)$
     - $G \leftarrow r_t \left(G - \beta_t u_t k_t^\top\right)$

---

## 2. Numerical Equivalence, Finite-Difference & Latency Benchmarks

All 6 mandatory Section 13 validation checks passed (`allMetalChecksPassed = true`):

| Validation Check | Measured Value | Acceptance Threshold | Status |
|---|---:|---:|---|
| **Metal Forward vs IEEE-754 Sequential Output Max Diff** | **`2.8126e-7`** | `< 1.0e-4` | **PASS** |
| **Metal Forward vs Sequential Final State $M_T$ Max Diff** | **`3.5763e-7`** | `< 1.0e-4` | **PASS** |
| **Compact WY / Householder Block Form vs Sequential Max Diff** | **`2.9802e-7`** | `< 1.0e-4` | **PASS** |
| **Metal Backward VJP vs Sequential Autodiff Cosine Similarity** | **`1.0000000`** | `> 0.9999` | **PASS** |
| **Metal Backward VJP Relative L2 Error** | **`1.7888e-7`** | `< 1.0e-4` | **PASS** |
| **Central Finite-Difference Numerical Gradient Max Error** | **`1.6806e-6`** | `< 5.0e-3` | **PASS** |
| **Incremental `forwardStep` vs Fused `forwardSequence` Logit Diff** | **`4.4987e-4`** *(TF32 matmul)* | `< 2.0e-3` | **PASS** |
| **Execution Latency (`[B=4, T=128, d_v=128, d_k=64]`)** | **`17.89 ms → 2.46 ms`** | Faster than sequential | **`7.26x` Speedup** |

*(Engineering Note Discovered During Validation)*: On Apple Silicon M5, `MLX.matmul` defaults to `TF32` (`10-bit` mantissa, `~7.8e-4` single-op precision), which initially produced an apparent `7.83e-4` discrepancy against our full IEEE-754 `FP32` (`24-bit` mantissa) Metal kernel. Evaluating the sequential and WY references in exact IEEE-754 FP32 confirmed true `2.81e-7` hardware-level precision.
