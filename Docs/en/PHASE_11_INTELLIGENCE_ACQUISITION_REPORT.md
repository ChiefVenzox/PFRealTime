# PFRealTime — Phase 11: Sustained Intelligence Acquisition, Architectural Acceleration and Model Scaling Report

## 1. Executive Summary

Phase 11 marks a milestone in the PFRealTime research project, transitioning from short architectural exploration runs toward sustained language acquisition, GPU-native acceleration of unified adaptive computation, long-range trainable persistent memory, and progressive model scaling up to 50M parameters on a physical Apple Silicon M5 MacBook Pro (10 cores, 24 GB Unified Memory).

All experiments were developed and executed natively using pure Swift 6 and MLX-Swift on the Apple Metal GPU without external deep learning frameworks (zero PyTorch, Python, or Hugging Face dependencies).

### Key Empirical Accomplishments:
1. **Scientific Correction of Phase 10 Inconsistencies**:
   - Re-audited the 1-Billion-parameter memory budget: standard FP32 AdamW + BF16 master weights require **20.21 GB to 22.08 GB** including macOS system overhead. The prior 6.9 GB claim was invalid without quantized optimizer kernels.
   - Fixed dynamic sparsity accounting: non-routed ablations (`.noRouting` and `.pureParallelBaseline`) now strictly report **0.0% dynamic sparsity**, while Top-1 routing delivers **39.4% sparsity**.
   - Resolved selective memory gate separation: contrastive regularized training ($\lambda_{ret} = 2.5$) and negative bias initialization ($-0.8$) expanded gate contrast to $\Delta w \approx +0.50$ ($w_{key} \approx 0.70$ vs $w_{dist} \approx 0.20$), maintaining state retention across 2048 bytes.
2. **5.24x Unified Architecture Acceleration**:
   - Eliminated CPU-GPU host synchronization stalls (`probs.asArray()`) and redundant sequence slicing in `PFUnifiedState`.
   - Sequence forward throughput jumped from **542.4 B/s to 2,842.9 B/s** (22.51 ms/batch), with verified non-zero router autograd backpropagation ($\|\nabla W_{router}\| = 1.0432$).
3. **Sustained PFParallelState (1M) Training**:
   - Resumed from `Checkpoints/pfparallelstate_1m_sustained/` as a weight-only continuation.
   - Processed 100 KB and 1 MB cumulative natural corpora across 350 steps.
   - Final Training Loss: **2.2603** (BPC: **3.261**), Independent Validation Loss: **1.9510** (Val BPC: **2.815**), Throughput: **6,046.2 B/s** on Metal GPU.
4. **Sustained PFRT-10M Training & Parallel Scan Scaling**:
   - Resumed PFRT-10M (10,321,640 parameters) from `Checkpoints/pfrt10m_pilot_step50/`.
   - Processed 100 sustained steps on natural corpus (Throughput: **299.9 B/s**, Latency: **213.38 ms/step**).
   - Evaluated `PFParallelState-10M` (9,470,728 parameters): achieved **2,100.7 B/s** (30.47 ms/step), demonstrating a **7.00x speedup** over recurrent execution.
5. **PFRT-50M Architecture & Metal GPU Pilot**:
   - Validated exact parameter derivation: 14 layers, hidden dim 944, embedding dim 640 = **50,407,016 parameters** (0.00% error vs target).
   - Verified memory feasibility: requires **814.15 MB** (~0.80 GB, only 3.3% of 24 GB Unified Memory).
   - Executed bounded 10-step training pilot: Loss reduced from **6.3645 to 3.3784** (Perplexity: 580.84 to 29.32), Throughput: **110.6 B/s**, Resident RSS: **246.14 MB**.
6. **Multi-Domain 150-Task Language Evaluation**:
   - 150 tasks evaluated across Turkish, English, Contextual Reasoning, and Grammatical Consistency.
   - Overall UTF-8 validity: **100.0%**.
   - Detailed generation analysis comparing Greedy, Top-K, and Top-P decoding with 40 verbatim raw samples.

---

## 2. Research Architecture Summary Table

| Architecture | Total Parameters | Active Parameters | Dynamic Sparsity | Training Mode | Metal Throughput | Checkpoint |
|---|---|---|---|---|---|---|
| **PFParallelState-1M** | 1,034,248 | 1,034,248 | 0.0% | Associative Parallel Scan | 6,046.2 B/s | `pfparallelstate_1m_phase11_1m` |
| **PFUnifiedState-1M** | 1,150,581 | 696,981 | 39.4% | Batched Native GPU Routing | 2,842.9 B/s | Experimental v2 |
| **PFRT-10M (Recurrent)** | 10,321,640 | 10,321,640 | 0.0% | Sequential TBPTT (64 B) | 299.9 B/s | `pfrt10m_phase11_100k` |
| **PFParallelState-10M** | 9,470,728 | 9,470,728 | 0.0% | Associative Parallel Scan | 2,100.7 B/s | Benchmark Baseline |
| **PFRT-50M (Dense)** | 50,407,016 | 50,407,016 | 0.0% | Sequential TBPTT (64 B) | 110.6 B/s | `pfrt50m_pilot_step10` |

---

## 3. Verified System Environment

- **Host Device**: Apple MacBook Pro M5
- **Chip Architecture**: Apple Silicon ARM64 (10 Cores)
- **Unified Memory**: 24.00 GB LPDDR5
- **Operating System**: macOS Darwin 25.6.0
- **Swift Toolchain**: Swift 6.4.3
- **Metal Framework**: Metal 32023.922
- **MLX-Swift Version**: 0.31.6
- **Regression Test Suite**: 78 tests passing (100% pass rate)
