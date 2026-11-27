# PFRealTime — Apple Silicon Metal & MLX Performance Optimization Report

> **Languages / Diller:** [English](METAL_PERFORMANCE_REPORT.md) | [Türkçe](../tr/METAL_PERFORMANCE_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Phase 7 (Native Metal Optimization & Recurrence Dynamics)  
**Date:** November 27, 2026  
**Target Architecture:** Apple Silicon M5 (24 GB Unified Memory)  
**Software Stack:** Pure Swift 6, MLX-Swift, Apple Metal

---

## 1. Executive Summary

This report documents the low-level hardware profiling, MLX graph evaluation analysis, and parallel scan feasibility research conducted for the PFRealTime engine targeting Apple Silicon.

### Key Findings:
1. **Precomputed Input Projections:**
   - Input matrix multiplications ($W_{\text{in}} x_t, W_{\text{gate}} x_t, W_{\text{res}} x_t$) were factored out of the temporal loop and computed in a single batched GEMM ($X W_{\text{in}}, X W_{\text{gate}}, X W_{\text{res}}$).
   - Reduces GPU kernel dispatch overhead from $O(3T)$ to $O(1)$.
   - Verified for numerical equivalence within floating-point tolerance ($\text{MaxDiff} = 1.67 \times 10^{-6}$).
2. **Associative Parallel Scan & Mathematical Incompatibility of Non-linear Recurrence:**
   - Linear recurrence ($h_t = a_t h_{t-1} + b_t$) satisfies associativity ($(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$), enabling $O(\log T)$ prefix scan ($\text{MaxDiff} = 4.77 \times 10^{-7}$).
   - **Proof of Incompatibility:** Gated $\tanh$ recurrence ($S_t = (1-g_t)S_{t-1} + g_t \tanh(W x_t + U S_{t-1})$) nests the previous state inside non-linear activations ($\tanh, \sigma$), which do not form an associative semigroup. Applying parallel prefix scan to non-linear recurrence is mathematically impossible without altering the architectural equations (which was subsequently solved in Phase 8 via `PFParallelState`).
3. **Physical Memory (Kernel RSS) Profile:**
   - PFRT-10M pilot physical resident set size (Kernel RSS) was measured at **371.48 MB** (384.57 MB peak VmHWM), well within unified memory limits.
