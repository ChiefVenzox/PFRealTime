# Computational Scaling Analysis: From Micro to One Billion Parameters

## 1. Complete Architectural Scaling Matrix

Across Phases 1–15, PFRealTime has evolved from a 100K proof-of-concept to a full One-Billion parameter native foundation architecture:

| Scale ID | Profile / Architecture | Layers $L$ | Dimension $D_{in}$ | State $D_{state}$ | Verified Parameters | Weight RAM (FP32) | Hardware Mode |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Micro** | Single-Layer Recurrence | 1 | 64 | 64 | **46,472** | 0.18 MB | CPU / Metal |
| **1M** | Deep Stacked RNN | 4 | 160 | 240 | **1,031,784** | 3.94 MB | Metal GPU |
| **1M (Scan)**| Wide Associative Scan | 1 | 352 | 512 | **1,034,248** | 3.95 MB | Metal GPU |
| **1M (V3)** | Sparse MoE + Matrix V2 | 4 | 240 | 240 | **1,004,520** | 3.83 MB | Metal GPU |
| **10M** | Stacked Parallel State | 4 | 1024 | 1792 | **10,299,656** | 39.29 MB | Metal GPU |
| **50M** | Stacked Parallel State | 6 | 1024 | 2048 | **50,927,880** | 194.27 MB | Metal GPU |
| **124M** | Stacked Parallel State | 12 | 1024 | 2560 | **126,499,080** | 482.56 MB | Metal GPU |
| **500M** | Stacked Parallel State | 24 | 1536 | 3456 | **510,778,632** | 1.90 GB | Metal GPU |
| **1B** | Stacked Parallel State | 27 | 2048 | 4608 | **1,020,836,616** | **3.80 GB** | Metal GPU |

---

## 2. Scaling Laws: Parameters vs Training Throughput

| Scale | Parameters | Chunk Length | Batch Size | Step Latency (Metal) | Byte Throughput |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1M** | 1.03M | 64 | 1 | ~14.5 ms | **4,413.8 Bytes/s** |
| **10M** | 10.30M | 64 | 1 | ~22.8 ms | **2,807.0 Bytes/s** |
| **50M** | 50.93M | 64 | 1 | ~78.4 ms | **816.3 Bytes/s** |
| **124M** | 126.50M | 64 | 1 | ~240.5 ms | **266.1 Bytes/s** |
| **500M** | 510.78M | 32 | 1 | ~1,007.0 ms | **31.8 Bytes/s** |
| **1B** | 1,020.84M | 32 | 1 | ~39,480.0 ms | **0.81 Bytes/s** |

### Insights:
- Linear state recurrence maintains constant $\mathcal{O}(1)$ inference memory across all scales.
- At 1B scale, pure associative parallel scan on Apple Metal remains fully stable and within single-chip memory bounds.
