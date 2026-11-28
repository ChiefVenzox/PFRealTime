# PFRealTime — Model Scaling Roadmap Toward 1 Billion Parameters Report

> **Languages / Diller:** [English](MODEL_SCALING_REPORT.md) | [Türkçe](../tr/MODEL_SCALING_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Phase 9 (Model Scaling & Unified Memory Planning — Priority 6)  
**Date:** November 27, 2026  
**Status:** Architecturally Formulated & Mathematically Validated  

---

## 1. Unified Memory Hardware Constraints

Scaling neural architectures on a physical Apple Silicon MacBook Pro M5 operates under specific physical memory bounds:

- **Total Available Unified Memory:** 24.0 GB (LPDDR5X, Shared between CPU, GPU, Neural Engine, and macOS)
- **Safe Operating Headroom for macOS System:** $\approx 4.0\text{--}6.0$ GB
- **Dedicated Training Budget for PFRealTime:** $\approx 18.0\text{--}20.0$ GB

Unlike discrete GPU clusters (where activations and parameters must cross PCIe buses between host RAM and VRAM), Apple Silicon Unified Memory allows the Metal GPU and CPU to access identical memory addresses without replication.

---

## 2. Complete Model Scaling Accounting Table

The scaling table below calculates exact parameter counts, FP32 master weights, BF16 computational weights, AdamW optimizer state footprint, and training viability on 24 GB Unified Memory:

| Model Profile | Parameters | FP32 Master Weights | BF16 Weights | AdamW States (1st + 2nd Moments) | Total Training Memory (FP32 + AdamW + Grads) | Viability on 24 GB Unified Memory |
| :--- | ---:| ---:| ---:| ---:| ---:| :--- |
| **PFRT-Micro** | 117,192 | 0.45 MB | 0.22 MB | 0.89 MB | **1.79 MB** | Native Real-Time (<2 GB) |
| **PFRT-1M** | 1,032,904 | 3.94 MB | 1.97 MB | 7.88 MB | **15.76 MB** | Native Real-Time (<2 GB) |
| **PFRT-10M** | 10,321,640 | 39.37 MB | 19.69 MB | 78.75 MB | **157.50 MB** | Native Real-Time (<2 GB) |
| **PFRT-50M** | 50,407,016 | 192.29 MB | 96.14 MB | 384.58 MB | **769.16 MB** | Native Real-Time (<2 GB) |
| **PFRT-124M** | 123,676,792 | 471.79 MB | 235.89 MB | 943.58 MB | **1.88 GB** | Native Real-Time (<2 GB) |
| **PFRT-500M** | 500,751,240 | 1,910.21 MB | 955.11 MB | 3,820.43 MB | **7.64 GB** | Comfortable (<10 GB) |
| **PFRT-1B** | 1,005,169,704 | 3,834.42 MB | 1,917.21 MB | 7,668.84 MB | **15.34 GB** | Viable in FP32 / Ideal in BF16 (~8 GB) |

---

## 3. Engineering Roadmap: From 1M to 1 Billion Parameters

### Phase A: 10M to 50M Parameters (FP32 Native)
- **Layers:** $L = 8 \to 12$
- **Hidden Dimension:** $d_h = 560 \to 1,024$
- **Memory Footprint:** $< 800$ MB total training footprint.
- **Compute Strategy:** Full FP32 master weights and FP32 AdamW states. TBPTT chunk length $T = 128$.

### Phase B: 124M Parameters (GPT-2 Small Equivalent Budget)
- **Layers:** $L = 12$, Hidden Dimension: $d_h = 1,536$, Embedding: $d_{emb} = 1,024$.
- **Memory Footprint:** $\approx 1.88$ GB.
- **Throughput Projection:** $\approx 450$ Bytes/sec on M5 Metal GPU.

### Phase C: 500M to 1 Billion Parameters (BF16 Mixed Precision)
- **Memory Optimization Requirements:**
  1. **BF16 Computation:** Store weights and activations in Bfloat16, halving memory bandwidth and doubling GPU ALU throughput.
  2. **Fused Metal Kernels:** Fuse affine state recurrence $(a_t \odot S_{t-1} + b_t)$ directly in Metal shading language to eliminate intermediary tensor allocations.
  3. **Activation Checkpointing:** Discard intermediate forward activation tensors during parallel prefix scan and recompute them on-the-fly during backpropagation, reducing activation memory from $O(L \cdot T \cdot d_h)$ to $O(\sqrt{T} \cdot d_h)$.
  4. **Dynamic Sparse Routing (PFAdaptiveCompute):** By scaling from 4 to 16 expert groups with Top-2 routing, active parameter evaluation is restricted to $\approx 125\text{M}$ parameters per byte event, preserving sub-millisecond inference latencies even on the 1B parameter architecture.
