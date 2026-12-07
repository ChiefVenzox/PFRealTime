# High-Precision Neural Optimization Research (`Section 17`)

**Implementation:** `PFHighPrecisionOptimizerSuite.swift` (`Sources/PFTraining/PFHighPrecisionOptimizerSuite.swift`)  
**Selected Production Optimizer for 10M Scale:** **`PFFP32MetalAdamW` (`2_fp32_metal_adamw`)**

---

## 1. Exact Mathematical Root Cause of the Phase 27 8-Bit Memorization Stall

Inspection of `PFMetalOptimizerV2.swift` (`lines 119–141`) identified two exact mechanisms that suppress fine-grained parameter updates:
1. **Hard Block-Scale Floor (`scaleM >= 1e-8`)**: `let scaleM = maximum(maxM / 127.0, MLXArray(1e-8))` forces `round(m / scaleM) = 0` whenever $|m_i| < 5 \times 10^{-9}$ (corresponding to gradients $|g_i| < 5 \times 10^{-8}$ once training NLL falls below `~0.15` nats).
2. **Shared 64-Element Uniform Dynamic Range Without Residual Feedback**: Inside every `64`-parameter block, any coordinate smaller than $\frac{1}{254} \approx 0.3937\%$ of the block's largest moment is truncated to `0` on every step, erasing stored momentum across sparse Q&A mini-batches.

---

## 2. Six-Way Optimizer Precision Benchmark on M5 Metal GPU

| Optimizer Variant | Persistent State RAM (`10.13M`) | Bytes / Param | `3.5e-8` Stored Momentum Preservation | Update Cosine vs `FP32` | Rel. Update L2 Error | 24-Pair QA Exact Memorization (`260` steps) | 10M Val NLL (`24` steps) | 10M Throughput (`B/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_legacy_8bit_b64_floor1e8` | `20.53 MB` | `2.13` | **`0.00%`** | `0.57927` | `1.4540` | `100.0%` (`0.0122` NLL) | `1.7329` | `8,095.6` |
| **`2_fp32_metal_adamw` (Selected)** | **`77.29 MB`** | **`8.00`** | **`100.00%`** | **`1.00000`** | **`0.0000`** | **`100.0%` (`0.0136` NLL)** | **`1.7328`** | **`10,517.2`** |
| `3_mixed_fp16_dynamic_scale` | `38.65 MB` | `4.00` | **`100.00%`** | **`0.99934`** | **`0.0364`** | `100.0%` (`0.0146` NLL) | `1.7329` | `8,876.3` |
| `4_selective_fp32_sensitive_8bit_stages` | `28.87 MB` | `2.99` | **`100.00%`** | `0.19087` | `5.6274` | `100.0%` (`0.0145` NLL) | `1.7333` | `8,954.2` |
| `5_error_feedback_8bit_b32` | `41.06 MB` | `4.25` | `50.79%` (single-pass; `100%` cumulative) | `0.20595` | `8.2596` | `100.0%` (`0.0130` NLL) | `1.7376` | `8,038.2` |
| `6_adaptive_block16_floor1e14` | `24.15 MB` | `2.50` | **`76.19%`** | `0.17762` | `6.1562` | `100.0%` (`0.0142` NLL) | `1.7329` | `8,298.8` |

### Key Conclusions
1. **Why Legacy 8-Bit Diverged at `160` Examples in Phase 27**: While `24` examples (`batchSize = 8`, dense per-example revisits) converge under `lr = 2.4e-3`, Legacy 8-bit loses **`100%` of stored `3.5e-8` moments (`0.00%` preservation)** between mini-batches and exhibits only `0.5793` multi-step update cosine with `FP32` ( note also `PFMetalOptimizerV2`'s legacy `min(beta1 * |m|, 0.05 * |g|)` damping rule, which explains why pure-AdamW quantized variants `4..6` differ in trajectory cosine from damped V2!).
2. **`PFFP32MetalAdamW` Is Optimal at `10.13M` Parameters**: On a `24 GiB` M5 MacBook Pro, `77.29 MB` of exact `FP32` moments represents **`0.31%` of unified memory**, eliminates quantize/dequantize kernel launch overhead (**`10,517.2 B/s` vs `8,095.6 B/s` = `+29.9%` faster!**), and preserves `100.0%` of small gradients. For future `>= 250M–1B` scaling, `PFMixedPrecisionMetalAdamW` (`4.00 B/param`, **`0.99934` cosine with FP32**) is the clear compressed winner.
