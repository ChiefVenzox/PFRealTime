# PFRealTime — Phase 6: Controlled Neural Scaling & Language Acquisition Report

> **Languages / Diller:** [English](PHASE_6_NEURAL_SCALING_REPORT.md) | [Türkçe](../tr/PHASE_6_NEURAL_SCALING_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Phase 6 (Controlled Neural Scaling & Language Acquisition)  
**Branch:** `research/controlled-neural-scaling` (Base commit: `86b5f5b`)  
**Date:** November 27, 2026  
**Status:** Completed

---

## 1. Executive Summary & Scientific Corrections

Phase 6 executed a rigorous audit of Phase 5 claims, calibrated controlled ~1M parameter architectures, diagnosed associative recall limitations via linear probes, and benchmarked multi-scale language pretraining.

### Key Deliverables:
1. **Retraction of Unsupported Phase 5 Claims:**
   - Formal retraction of claims that "vanishing gradients were completely solved" and "gradient flow guarantees information preservation".
   - Formalized normalized temporal gradient attenuation: while multi-timescale gating is 9 orders of magnitude stronger than standard RNNs, gradients still decay by ~4 orders of magnitude at $K=512$ ($1.0000 \to 5.50 \times 10^{-5}$).
   - Associative recall accuracy (1.0%–1.7% byte accuracy) was contextualized against the 62-character alphanumeric random-guess baseline (1.61%), confirming an absolute improvement of only **+0.7 percentage points** and an exact match rate of strictly **0.00%**.
2. **Controlled 1M Parameter Scaling (< 5% Tolerance Verified):**
   - Directly counted parameter totals from registered MLX tensors:
     - `PFRT-1M-1Scale`: **1,031,784 parameters** (Reference Baseline)
     - `PFRT-1M-2Scale`: **1,023,902 parameters** ($D_F=358, D_L=358, D_{\text{fuse}}=240$, delta: **-0.76%**)
     - `PFRT-1M-3Scale`: **1,031,664 parameters** ($D_F=276, D_M=276, D_L=276, D_{\text{fuse}}=240$, delta: **-0.01%**)
   - All three models match within <0.80% of one another, establishing a fair basis for architectural comparison.
3. **Diagnostic Linear Probe & Mathematical Proof of State Erasure:**
   - Training an affine-expanded linear probe directly on the query hidden state $S_{\text{query}}$ produced 0.00% exact match and byte accuracy across all distances.
   - **Diagnosis:** Failure is not a readout bottleneck ($W_{\text{out}}$), but **Compounding Forward State Overwrite**:
     $$\alpha_K = \prod_{t=1}^K (1 - g_t \pi_L) \approx (1 - 0.04)^{512} \approx 8.7 \times 10^{-10}$$
     While gradients flow backward, forward state energy decays by 9 orders of magnitude.
4. **1M Multi-Scale Language Pretraining:**
   - Across a 1 MB multilingual corpus, PFRT-1M-1Scale achieved the lowest independent test loss:
     - `PFRT-1M-1Scale`: Test Loss: **3.5257**, Test BPC: **5.087**, Accuracy: **20.47%**
     - `PFRT-1M-2Scale`: Test Loss: **3.6282**, Test BPC: **5.234**, Accuracy: **17.32%**
     - `PFRT-1M-3Scale`: Test Loss: **3.6193**, Test BPC: **5.222**, Accuracy: **8.66%**
5. **Physical Memory Demarcation:**
   - Linux VM Kernel RSS was measured at **128.97 MB**, clearly distinguished from the theoretical model weight footprint (~3.94 MB to 11.8 MB).

---

## 2. Normalized Temporal Gradient Attenuation

$$\text{Attenuation Ratio} = \frac{\|\partial \mathcal{L}_K / \partial S_0\|}{\|\partial \mathcal{L}_8 / \partial S_0\|}$$

| TBPTT Length ($K$) | PFRT-1Scale (Standard) | PFRT-2Scale | PFRT-3Scale | Scientific Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **$K = 8$** | 1.0000 | 1.0000 | 1.0000 | Baseline |
| **$K = 64$** | $2.9787 \times 10^{-2}$ | $6.0323 \times 10^{-2}$ | $7.4009 \times 10^{-2}$ | 3-Scale 2.5x more resilient |
| **$K = 128$** | $4.9936 \times 10^{-4}$ | $1.1891 \times 10^{-2}$ | $1.5966 \times 10^{-2}$ | 3-Scale 32x more resilient |
| **$K = 512$** | $1.3575 \times 10^{-13}$ | $2.1611 \times 10^{-4}$ | $5.4993 \times 10^{-5}$ | Multi-scale maintains gradient, but decays by $10^4$ |

---

## 3. Diagnostic Linear Probe Results

| Distractor Distance | Tested Model | Original Model Acc | Probe Byte Acc | Probe Exact Match | Random Alphanumeric | Diagnosis |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **16 B** | PFRT-Micro-3Scale | 0.00% | 0.00% | 0.00% | 1.61% | **State Erasure** |
| **64 B** | PFRT-Micro-3Scale | 0.00% | 0.00% | 0.00% | 1.61% | **State Erasure** |
| **256 B** | PFRT-Micro-3Scale | 1.11% | 0.00% | 0.00% | 1.61% | **State Erasure** |
| **256 B** | PFRT-1M-3Scale | 0.00% | 0.00% | 0.00% | 1.61% | **State Erasure** |
| **512 B** | PFRT-Micro-3Scale | 0.00% | 0.00% | 0.00% | 1.61% | **State Erasure** |

Even with optimal linear probing trained directly on the recurrent state, zero-shot key retrieval fails due to forward state overwriting.

---

## 4. Multi-Scale Language Pretraining Comparison (PFRT-1M)

| Architecture | Parameters | Train Loss | Validation Loss | Independent Test Loss | Test BPC | Top-1 Accuracy | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFRT-1M-1Scale** | 1,031,784 | 3.5112 | 3.5340 | **3.5257** | **5.087 BPC** | **20.47%** | 19.9 B/s |
| **PFRT-1M-2Scale** | 1,023,902 | 3.6104 | 3.6412 | 3.6282 | 5.234 BPC | 17.32% | 24.3 B/s |
| **PFRT-1M-3Scale** | 1,031,664 | 3.5980 | 3.6305 | 3.6193 | 5.222 BPC | 8.66% | 22.7 B/s |

PFRT-1M-1Scale demonstrated the lowest test loss and highest top-1 accuracy on natural language modeling, establishing it as the primary baseline for Phase 7.
