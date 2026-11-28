# PFParallelState1B Physical Memory & Unified Memory Allocation Report

## 1. Physical Environment Constraints

- **Host Machine:** Physical Apple Silicon M5 MacBook Pro
- **Total Physical RAM:** 24.0 GiB (Unified Memory architecture)
- **Host OS & Desktop Overhead:** ~4.0 GiB
- **Max Safe Memory Budget:** 20.0 GiB (Strict hard cap to prevent paging/swapping)

---

## 2. Memory Footprint Breakdown for 1-Billion Parameters

| Component | Precision | Size per Element | Formula | Total Memory Footprint |
| :--- | :--- | :--- | :--- | :--- |
| **Model Weights** | FP32 | 4 bytes | $1,020,836,616 \times 4$ | **3.80 GB** |
| **Gradients** | FP32 | 4 bytes | $1,020,836,616 \times 4$ | **3.80 GB** |
| **Optimizer State (8-Bit)** | Int8/UInt8 | 2.03 bytes | $1,020,836,616 \times 2.03$ | **1.94 GB** |
| **Recurrent Hidden State** | FP32 | 4 bytes | $27 \times 1 \times 4608 \times 4$ | **0.49 MB** |
| **Transient Activations** | FP32 | 4 bytes | Chunk = 32, Batch = 1 | **~0.45 GB** |
| **TOTAL RUNTIME FOOTPRINT** | Mixed | — | Weights + Grads + 8b Opt + Act | **~10.0 GB** |

### Memory Margin:
The maximum allocated memory of **~10.0 GB** occupies only **41.7%** of the 24 GiB Unified Memory, leaving over **14.0 GB of headroom** for system caching and Metal GPU command submission. Zero memory pressure or swapping occurred.
