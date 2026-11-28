# Native Apple Silicon M5 & Metal GPU Performance Report (Phase 10)

> **Languages / Diller:** [English](NATIVE_METAL_PERFORMANCE_REPORT.md) | [Türkçe](../tr/NATIVE_METAL_PERFORMANCE_REPORT.md)

**Hardware:** Apple Silicon MacBook Pro M5 (10-Core CPU, 10-Core GPU, 16-Core Neural Engine)  
**Memory:** 24 GB Unified Memory (Shared CPU/GPU Address Space)  
**OS & Metal:** macOS 26.7.3 (Darwin 25.6.0), Apple Metal 32023.922  
**Milestone:** Phase 10  
**Date:** November 27, 2026  

---

## 1. Executive Summary

Phase 10 establishes authoritative, empirically verified performance metrics on physical Apple Silicon M5 hardware. We resolve previous GPU memory profiling ambiguities, conduct precise time-to-first-byte (TTFB) breakdowns, and benchmark training throughput across single-step inference, parallel associative scans, and scaled 10M models.

---

## 2. MLX Peak Memory Investigation & Root Cause Resolution

In Phase 9, an initial memory reading reported `MLX.Memory.peakMemory = 0.01 MB`. Phase 10 conducted a dedicated runtime audit to clarify this metric:

### Empirical Audit:
1. **At Program Launch (Before Tensor Operations)**:
   - `MLX.Memory.activeMemory`: **0.04 MB**
   - `MLX.Memory.peakMemory`: **0.04 MB**
   - `MLX.Memory.cacheMemory`: **0.00 MB**
2. **Immediately Post 10.5 MB Normal Tensor Allocation (`[2048, 1280]`)**:
   - `MLX.Memory.activeMemory`: **10.04 MB**
   - `MLX.Memory.peakMemory`: **10.04 MB**
   - `MLX.Memory.cacheMemory`: **0.00 MB**

### Root Cause Analysis:
- **Sampling Timing**: In Phase 9, the memory query occurred during cold startup before training batch allocations. Once tensors are actively instantiated, `MLX.Memory.peakMemory` immediately and accurately reflects Metal allocations ($10.04\text{ MB} = 0.04\text{ baseline} + 10.00\text{ tensor}$).
- **Metal Buffer Reuse (`cacheMemory`)**: MLX manages a persistent device buffer pool. When intermediate tensors are deallocated, their memory returns to `cacheMemory` rather than operating system heap, allowing subsequent training steps to execute with zero OS allocation overhead.
- **Physical RSS vs GPU Unified Memory**: Process Kernel RSS (130.64 MB during PFRT-10M training) includes the Swift runtime, dynamic libraries, and Mach-O binaries, while MLX memory specifically isolates GPU tensor allocations.

---

## 3. End-to-End Latency & True TTFB Breakdown

To avoid confusing sampling overhead with neural computation, True Time-to-First-Byte (TTFB) is measured across its two constitutive phases:

| Profile | True TTFB (End-to-End) | Neural State Step Latency | Logit Sampling Latency | Sampling Fraction | Throughput (Bytes/s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PFRT-Micro** | **0.818 ms** | 0.609 ms | 0.209 ms | 25.5% | 1,222.5 B/s |
| **PFRT-1M** | **0.809 ms** | 0.618 ms | 0.191 ms | 23.6% | 1,236.1 B/s |

Both architectures comfortably achieve **sub-millisecond latency** ($<1\text{ ms}$ TTFB), validating PFRealTime's suitability for continuous, interactive audio/text streams on Apple Silicon.

---

## 4. Single-Step Inference Across Ablation Modes

Benchmarked on identical hardware across the 5 `PFUnifiedState` configurations:

| Configuration | Total Parameters | Active Parameters | Single Step Latency (ms) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Full Unified Architecture** | 1,150,581 | 696,981 | **1.914 ms** | All 4 sub-systems active |
| **Ablation: No Routing** | 1,150,065 | 696,465 | **0.908 ms** | Dense expert evaluation |
| **Ablation: No Adaptive Rep** | 951,532 | 497,932 | **0.691 ms** | Direct byte embedding |
| **Ablation: No Selective Memory** | 944,821 | 491,221 | **0.992 ms** | Fast state only |
| **Ablation: Pure Parallel Baseline**| 745,256 | 291,656 | **0.305 ms** | Maximum raw speed |

---

## 5. Sustained Metal GPU Training Throughput

- **`PFParallelState` Sustained (200 Steps)**: **6,373.8 Bytes/second** on Metal GPU (Blelloch scan).
- **`PFUnifiedState` (50 Steps)**: **542.3 Bytes/second** on Metal GPU.
- **`PFRT-10M` Pilot (50 Steps)**: **301.6 Bytes/second** on Metal GPU ($212.23\text{ ms / step}$).
