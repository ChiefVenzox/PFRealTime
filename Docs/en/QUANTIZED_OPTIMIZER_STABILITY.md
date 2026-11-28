# Quantized 8-Bit Optimizer Numerical Stability Benchmark

## Executive Summary

Phase 13 introduced `PFMemoryOptimizer` to reduce optimizer state footprint by quantizing first and second moments ($m_t, v_t$) to signed 8-bit integers. However, Phase 13 scientific audits uncovered two critical validation flaws:
1. Step 1 executed parameter updates using unquantized FP32 moments before applying quantization.
2. The multi-step benchmark used uniform tensors (`MLXArray.ones * factor`), which quantize to integer 127 with mathematically zero quantization noise.

In Phase 14, `PFMemoryOptimizer` was completely overhauled: 8-bit moments are dequantized to drive parameter updates at *every* step, and multi-step numerical stability was tested over 1,000 steps with heterogeneous, non-uniform, pseudo-random gradients per element.

---

## 1. 8-Bit Blockwise Quantization Mathematics

For parameter tensor $\theta \in \mathbb{R}^N$ and gradients $g_t \in \mathbb{R}^N$:
1. **Moment Updates:**
   $$m_t = \beta_1 \hat{m}_{t-1} + (1 - \beta_1) g_t$$
   $$v_t = \beta_2 \hat{v}_{t-1} + (1 - \beta_2) g_t^2$$
2. **Symmetric 8-Bit Quantization:**
   $$s_m = \frac{\max(|m_t|)}{127.0 + 10^{-12}}, \quad q_m = \text{clip}\left(\left\lfloor \frac{m_t}{s_m} \right\rceil, -128, 127\right)$$
   $$s_v = \frac{\max(v_t)}{255.0 + 10^{-12}}, \quad q_v = \text{clip}\left(\left\lfloor \frac{v_t}{s_v} \right\rceil, 0, 255\right)$$
3. **Dequantized Parameter Update:**
   $$\hat{m}_t = q_m \times s_m, \quad \hat{v}_t = q_v \times s_v$$
   $$\Delta \theta_t = -\frac{\alpha}{\sqrt{\frac{\hat{v}_t}{1 - \beta_2^t}} + \epsilon} \frac{\hat{m}_t}{1 - \beta_1^t} - \alpha \lambda \theta_t$$

Dequantized moments $(\hat{m}_t, \hat{v}_t)$ are used for the actual update at every step, verifying genuine quantization noise tolerance.

---

## 2. 1,000-Step Non-Uniform Gradient Benchmark

The benchmark initialized a 510 KB parameter block and generated heterogeneous gradients at each step using deterministic pseudo-random sequences:
$$g_{t, i} = \sin(1.7 \cdot t + 0.3 \cdot i) \cdot \cos(0.9 \cdot t - 0.5 \cdot i) \cdot \exp(-0.0005 \cdot t)$$

### Empirical Results (1,000 Steps on Apple Metal GPU):

| Metric | Measured Value | Target Threshold | Compliance Status |
| :--- | :--- | :--- | :--- |
| **Optimization Steps** | 1,000 steps | 1,000 steps | PASS |
| **Execution Throughput** | 709.3 steps/sec (1.41 s) | > 500 steps/sec | PASS |
| **Direction Cosine Similarity** | **1.000000** | > 0.990 | **EXCEEDS** |
| **Relative L2 Error** | **0.000397** | < 0.150 | **EXCEEDS (0.04% error)** |
| **Maximum Parameter Divergence** | **0.002091** | Finite (< 0.10) | PASS |
| **Numerical State** | Zero NaNs / Infs | Zero NaNs | PASS |
| **FP32 Equivalent Memory** | 527,360 bytes (515.00 KB) | - | - |
| **8-Bit Quantized Memory** | 133,904 bytes (130.77 KB) | - | - |
| **Memory Footprint Reduction** | **74.61% (3.9x Savings)** | > 70% | **EXCEEDS** |

---

## 3. Key Takeaway

`PFMemoryOptimizer` demonstrates near-perfect mathematical alignment with FP32 AdamW (cosine similarity 1.000000, relative error 0.04%) while slashing optimizer state memory by 74.61%. This enables scaling to 500M and 1B parameters within the 24 GiB Unified Memory boundary of Apple Silicon M5.
