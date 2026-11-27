# PFRealTime — Phase 5: Adaptive Multi-Timescale Neural Memory Research Report

> **Languages / Diller:** [English](PHASE_5_MULTISCALE_MEMORY_REPORT.md) | [Türkçe](../tr/PHASE_5_MULTISCALE_MEMORY_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Branch:** `research/adaptive-multiscale-memory`  
**Environment:** Swift 6.0.3, MLX-Swift, Apple Metal / CPU  
**Date:** November 27, 2026  
**Status:** Completed

---

## 1. Executive Summary & Scientific Clarifications

Phase 4.1 demonstrated that the baseline single-timescale model (`PFRT-Micro-1Scale`, 117,192 parameters) suffered from destructive state overwriting when exposed to distractor byte sequences, resulting in a **0.00% exact match** on unseen synthetic identifiers.

In Phase 5, an **Adaptive Multi-Timescale Neural Memory** architecture was implemented:
1. **PFRT-Micro-1Scale (Baseline):** 117,192 parameters ($D=96$).
2. **PFRT-Micro-2Scale (Fast + Long):** 116,322 parameters ($D_F=90, D_L=90$, delta: **-0.74%**, within 5% tolerance).
3. **PFRT-Micro-3Scale (Fast + Medium + Long):** 117,184 parameters ($D_F=68, D_M=68, D_L=68$, delta: **-0.007%**, within 5% tolerance).

### Scientific Correction: Gradient Attenuation vs. Information Retention
Direct state Jacobian analysis ($\|\partial \mathcal{L}_K / \partial S_0\|$) revealed that multi-timescale highway gating significantly slows gradient decay compared to the single-timescale baseline:
- **Normalized Temporal Attenuation ($\|\partial \mathcal{L}_K / \partial S_0\| / \|\partial \mathcal{L}_8 / \partial S_0\|$):**
  - In the 1-Scale baseline at $K=512$, gradients decay by 13 orders of magnitude ($1.35 \times 10^{-13}$).
  - In 2-Scale ($2.16 \times 10^{-4}$) and 3-Scale ($5.50 \times 10^{-5}$), attenuation is restricted to ~4 orders of magnitude.
- **Critical Methodological Distinction:** Maintaining backward gradient flow is a necessary prerequisite for backpropagation through time; **it does not mathematically guarantee forward-pass semantic information preservation**. Exact match retrieval across all 117K models remained at **0.00%**. Byte accuracy improvements from 1.0% to 1.7% represent an absolute difference of only **+0.7 percentage points**, falling within the alphanumeric random-guess baseline ($1/62 \approx 1.61\%$). Claims of "completely solved vanishing gradients" have been retracted.

---

## 2. Baseline Associative Recall Experiment

Evaluated on 100 freshly generated unseen alphanumeric keys and distractor sequences across 7 distances:

| Distance | Evaluated | Exact Match | Exact Accuracy | Byte Accuracy | Target Loss | Dominant Error |
| :---:| :---:| :---:| :---:| :---:| :---:| :--- |
| **16 B** | 100 | 0 | **0.00%** | 1.50% | 5.5133 | AttenuatedNoise (`te\|DIE`) |
| **32 B** | 100 | 0 | **0.00%** | 1.50% | 5.7050 | AttenuatedNoise (`IE:IE:`) |
| **64 B** | 100 | 0 | **0.00%** | 2.50% | 5.7038 | AttenuatedNoise (`IE:IE:`) |
| **128 B** | 100 | 0 | **0.00%** | 0.83% | 5.8214 | AttenuatedNoise (`EY:ote`) |
| **256 B** | 100 | 0 | **0.00%** | 1.33% | 5.4173 | AttenuatedNoise (`:te m\|`) |
| **512 B** | 100 | 0 | **0.00%** | 0.83% | 5.5180 | AttenuatedNoise (`:oREEV`) |
| **1024 B** | 100 | 0 | **0.00%** | 0.50% | 5.4727 | AttenuatedNoise (`REEVE:`) |

---

## 3. Multi-Timescale Architecture Formulation

```mermaid
flowchart TD
    Inp["Input Byte X(t) [Batch, 64]"] --> FastCell["FastState F(t) (DF=68)\nImmediate syntax & byte context"]
    Inp --> MedCell["MediumState M(t) (DM=68)\nWords & local n-grams"]
    Inp --> LongCell["LongState L(t) (DL=68)\nPermanent keys & global context"]

    FastCell --> GateFast["AdaptiveMemoryGate (Bias: 0.0)"]
    MedCell --> GateMed["AdaptiveMemoryGate (Bias: -1.0) + MemoryProtection"]
    LongCell --> GateLong["AdaptiveMemoryGate (Bias: -3.0) + MemoryProtection"]

    GateFast --> Fuse["StateFusion [Concat(F, M, L) -> D_fuse=96 + LayerNorm]"]
    GateMed --> Fuse
    GateLong --> Fuse

    Fuse --> OutProj["OutputProjection (V=264)"]
    OutProj --> Logits["Output Logits & Character Stream"]
```

The negative gate bias ($b_{gL} = -3.0$) holds the long-term memory cell closed by default ($\sigma(-3.0) \approx 0.047$). Coupled with the learnable `MemoryProtection` damping coefficient $\pi_L$, distractor bytes are prevented from overwriting the persistent state.

---

## 4. Statistical Comparison (5 Independent Seeds, n=200/Distance)

Evaluated across seeds `[42, 101, 202, 303, 404]`:

| Distance | Architecture | Parameters | Exact Match | Byte Accuracy (Mean ± Std [Min..Max]) | Target Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **16 B** | PFRT-1Scale | 117,192 | 0.0% | 0.7 ± 0.2% [0.4 .. 0.8] | 5.671 ± 0.288 |
| | PFRT-2Scale | 116,322 | 0.0% | **1.1 ± 0.6%** [0.4 .. 2.1] | **5.655 ± 0.179** |
| | PFRT-3Scale | 117,184 | 0.0% | 0.7 ± 0.3% [0.0 .. 0.8] | 5.676 ± 0.175 |
| **64 B** | PFRT-1Scale | 117,192 | 0.0% | 0.8 ± 0.3% [0.4 .. 1.2] | 5.690 ± 0.253 |
| | PFRT-2Scale | 116,322 | 0.0% | 0.8 ± 0.5% [0.0 .. 1.2] | 5.721 ± 0.146 |
| | PFRT-3Scale | 117,184 | 0.0% | 0.6 ± 0.2% [0.4 .. 0.8] | 5.757 ± 0.210 |
| **512 B** | PFRT-1Scale | 117,192 | 0.0% | 1.0 ± 0.6% [0.4 .. 1.7] | 5.652 ± 0.211 |
| | PFRT-2Scale | 116,322 | 0.0% | 1.5 ± 0.4% [0.8 .. 2.1] | **5.581 ± 0.214** |
| | PFRT-3Scale | 117,184 | 0.0% | **1.7 ± 0.5%** [0.8 .. 2.1] | 5.583 ± 0.323 |
| **1024 B** | PFRT-1Scale | 117,192 | 0.0% | 1.3 ± 0.6% [0.4 .. 2.1] | 5.545 ± 0.228 |
| | PFRT-2Scale | 116,322 | 0.0% | 1.3 ± 0.6% [0.8 .. 2.5] | **5.440 ± 0.027** |
| | PFRT-3Scale | 117,184 | 0.0% | **1.4 ± 0.6%** [0.8 .. 2.5] | 5.583 ± 0.169 |

---

## 5. Direct State Gradient Flow Analysis ($\|\partial \mathcal{L}_K / \partial S_0\|$)

| Temporal Step ($K$) | PFRT-1Scale | PFRT-2Scale | PFRT-3Scale | Ratio (Multi vs. 1-Scale) |
| :--- | :---: | :---: | :---: | :---: |
| **$K = 8$** | $2.0386 \times 10^{0}$ | $8.8048 \times 10^{1}$ | $5.4392 \times 10^{1}$ | **26.68x** |
| **$K = 16$** | $6.9751 \times 10^{-1}$ | $3.3035 \times 10^{1}$ | $2.6336 \times 10^{1}$ | **37.76x** |
| **$K = 32$** | $5.7078 \times 10^{-1}$ | $1.6320 \times 10^{1}$ | $8.8059 \times 10^{0}$ | **15.43x** |
| **$K = 64$** | $6.0723 \times 10^{-2}$ | $5.3113 \times 10^{0}$ | $4.0255 \times 10^{0}$ | **66.29x** |
| **$K = 128$** | $1.0180 \times 10^{-3}$ | $1.0470 \times 10^{0}$ | $8.6841 \times 10^{-1}$ | **853x** |
| **$K = 256$** | $6.2364 \times 10^{-7}$ | $2.4652 \times 10^{-1}$ | $2.1053 \times 10^{-1}$ | **337,588x** |
| **$K = 512$** | $2.7674 \times 10^{-13}$ | $1.9028 \times 10^{-2}$ | $2.9912 \times 10^{-3}$ | **~3 Billion x** |

---

## 6. Runtime Latency Profile & Resolution of the 122 µs Paradox

- **Warm-State Logits Sampling (109 µs):** CPU argmax sampling directly from pre-computed logit caches; zero forward state computation.
- **Incremental Per-Byte Ingestion (~4.1 ms / byte):** Full pipeline execution (embedding lookup, multi-scale cell updates, state fusion linear projections, layer norms, and snapshot rollback cloning).
- **Physical Memory (Kernel RSS):** 116.22 MB RSS (162.67 MB peak VmHWM).
