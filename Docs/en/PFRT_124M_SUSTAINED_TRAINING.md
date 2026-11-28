# PFParallelState-124M Extended Native Metal GPU Training Report

## Executive Summary

As part of the Phase 14 scaling campaign, `PFParallelState-124M` was subjected to an extended 50-step native Metal GPU training sequence on the authentic multi-domain natural language corpus. The objective was to verify numerical stability, gradient norm dynamics, memory residency, and execution throughput at the 124 million parameter scale on physical Apple Silicon M5 hardware (24 GiB Unified Memory).

---

## 1. Architectural Configuration

| Parameter | Specification |
| :--- | :--- |
| **Model Class** | `PFParallelStateModel` |
| **Number of Layers ($L$)** | 12 |
| **Model Dimension ($D_{in}$)** | 768 |
| **State Dimension ($D_{state}$)** | 1,792 |
| **Vocabulary Size ($V$)** | 264 (256 raw bytes + 8 control tokens) |
| **Exact Registered Parameters** | **126,499,080 parameters** |
| **Target Scale Alignment** | +2.02% vs 124M target (within $\pm 5\%$) |
| **Hardware Target** | Apple Silicon M5 (10-Core CPU, Metal GPU, 24 GiB Unified Memory) |
| **Execution Framework** | Pure Swift 6 + MLX-Swift 0.31.6 |

---

## 2. Training Trajectory & Empirical Dynamics (50 Steps)

The model was trained using AdamW with learning rate $3 \times 10^{-4}$, weight decay $0.01$, and label smoothing $\epsilon = 0.05$ on sequence batches of 64 bytes:

| Step Interval | Training Loss | Update Norm $\|\Delta \theta)\|$ | Step Latency (ms) | Peak Memory Status |
| :--- | :--- | :--- | :--- | :--- |
| **Step 10 / 50** | 4.6328 | 0.7993 | 310.4 ms | Stable (< 4.5 GB) |
| **Step 20 / 50** | 3.6072 | 0.3159 | 292.1 ms | Stable (< 4.5 GB) |
| **Step 30 / 50** | 3.2913 | 0.1352 | 311.3 ms | Stable (< 4.5 GB) |
| **Step 40 / 50** | 3.6282 | 0.0667 | 290.8 ms | Stable (< 4.5 GB) |
| **Step 50 / 50** | **4.1850** | **0.0449** | **311.5 ms** | Stable (< 4.5 GB) |

### Aggregate Performance:
- **Total Duration:** 15.49 seconds for 50 optimization steps.
- **Mean Step Latency:** 309.7 ms per step.
- **Throughput:** ~206.6 bytes/second on 64-byte sequences.
- **Gradient Stability:** The parameter update norm declined smoothly from 0.7993 to 0.0449 without exploding or vanishing gradients. Zero NaNs or Infs occurred.
- **Checkpoint Artifact:** Serialized to `Checkpoints/pfparallelstate_124m_phase14_extended/`.

---

## 3. Scaling Assessment

The 124M model demonstrates steady training throughput on the physical M5 GPU, with latency scaling approximately linearly with parameter count relative to the 10M (24 ms) and 50M (88 ms) architectures. Bounded unified memory residency confirms that 124M training fits comfortably within local physical limits.
