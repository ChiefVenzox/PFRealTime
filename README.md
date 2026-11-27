# PFRealTime — Real-Time Stateful Neural Engine

[![Language](https://img.shields.io/badge/Language-Swift%206-orange.svg)](https://swift.org)
[![Framework](https://img.shields.io/badge/Framework-MLX--Swift-blue.svg)](https://github.com/ml-explore/mlx-swift)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Apple%20Silicon%20%7C%20Linux-black.svg)]()
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/Tests-55%2F55%20Passing-brightgreen.svg)]()

> **Languages / Diller:** [English](README.md) | [Türkçe](README.tr.md)

---

## 1. Project Objective

**PFRealTime** investigates an alternative to conventional request-based language model architectures by developing an **experimental, real-time, stateful neural stream processing engine** built completely from scratch using **Swift 6, MLX-Swift, and Apple Metal / CPU acceleration**.

Inspired by the immediate processing behavior of audio DSP hardware and keyboard interrupt pipelines, the engine receives, converts, processes, and responds to incoming data **incrementally at the byte level** rather than waiting for an entire sequence to be completed.

This is a pure research and engineering project:
- **No Python, Hugging Face, PyTorch, or TensorFlow.**
- **No pretrained weights, tokenizers, or external LLM APIs.**
- **No Transformer attention or quadratic KV-cache.**
- **All neural parameters initialized from scratch.**

---

## 2. Core Architectural Principles

- **Pure Swift 6 & MLX-Swift**: First-principles implementation of tensor computation, automatic differentiation, and GPU/CPU acceleration.
- **Universal 128-Bit Event Protocol**: High-throughput binary serialization (`Timestamp: UInt64`, `InputType: UInt32`, `InputValue: UInt32`) with 0.698 µs serialization latency and lock-free ring buffers.
- **Tokenizer-Free UTF-8 Byte Engine**: Direct byte-level processing over a 264-token vocabulary ($256$ raw UTF-8 bytes + $8$ explicit control tokens), ensuring lossless multi-language support (Turkish, English, code, math symbols, emojis) without out-of-vocabulary anomalies.
- **Parallel State Recurrence (`PFParallelState`)**: A linear affine state recurrence ($S_t = a_t \odot S_{t-1} + b_t$) solved in $O(\log T)$ parallel time complexity during training via an associative prefix scan, while retaining deterministic $O(1)$ step computation for real-time inference.
- **Selective Memory Dynamics**: Gated write modulation ($w_t$) that filters non-salient distractors and preserves state magnitude across 16 to 1024 bytes.
- **Bounded Persistent State ($O(1)$ Memory)**: Operates without a growing KV-cache. Persistent memory footprint is fixed at 768 bytes per instance regardless of sequence length.
- **Function-Preserving Model Expansion**: Zero-initialized residual layers enabling depth expansion ($L: 2 \to 4$) with proven multi-seed numerical equivalence ($\text{MaxDiff} < 1.0 \times 10^{-6}, \text{MSE} < 1.3 \times 10^{-14}$) and active backward gradient propagation.

---

## 3. Architecture Overview

```text
Raw Binary Event (128-bit)
         ↓
Input Token & Delta-Time Extraction
         ↓
Trainable Byte Embedding (V=264 -> d_model)
         ↓
Temporal Gated Decay (Optional: alpha = exp(-softplus(lambda) * tau))
         ↓
Recurrent Stateful Cells (Layer 1 ... L)
   [Option A: Standard Micro Recurrence]
     - u = W_in * x
     - r = W_state * S_prev
     - g = sigmoid(W_gate * x + U_gate * S_prev + b_gate)
     - c = tanh(u + r + b_state)
     - S_new = (1 - g) * S_prev + g * c
   [Option B: PFParallelState Associative Prefix Scan]
     - a_t = sigmoid(W_a * x_t + b_a)
     - b_t = W_b * x_t + b_b
     - S_t = a_t ⊙ S_{t-1} + b_t  (Solved in O(log T) parallel scan)
   - Residual connection + LayerNorm
         ↓
External Gated Feedforward Block: Y_t = GELU(S_t) ⊙ sigmoid(W_gate * x_t + b_gate)
         ↓
Output Projection (d_model -> V=264 Logits)
         ↓
Autoregressive Sampling (Greedy, Temp, Top-K, Nucleus Top-P)
         ↓
Streaming Incremental UTF-8 FSM (Multi-byte Unicode & Turkish characters)
```

---

## 4. Model Scaling Profiles

| Profile | Layers ($L$) | Hidden Dim ($D_H$) | Embedding Dim ($D_{\text{emb}}$) | Registered Parameters | Target Role |
| :--- | :---:| :---:| :---:| :---:| :--- |
| **PFRT-Micro** | 2 | 192 | 128 | **106,632** | Algorithmic verification, edge, unit tests |
| **PFRT-1M** | 4 | 240 | 160 | **1,031,784** | Micro-corpus language acquisition |
| **PFRT-10M** | 8 | 560 | 384 | **10,321,640** | Multilingual text & stream modeling |
| **PFRT-50M** | 16 | 1280 | 768 | **~52M** | Deep temporal modeling |
| **PFRT-124M** | 24 | 1600 | 1024 | **~125M** | Real-time desktop intelligence |
| **PFRT-500M** | 32 | 2560 | 1536 | **~500M** | High-capacity conversational intelligence |
| **PFRT-1B** | 40 | 3584 | 2048 | **~1.03B** | Advanced synthesis & complex reasoning |

---

## 5. Research Milestones Summary

| Milestone | Key Objectives & Empirical Findings | Documentation |
| :--- | :--- | :--- |
| **Phase 4.1: Scientific Audit** | Corrected byte-only BPC metrics, evaluated n-gram baselines, discovered linear state erasure across 16–1024B distances. | [EN](Docs/en/PHASE_4_1_AUDIT_REPORT.md) \| [TR](Docs/tr/PHASE_4_1_AUDIT_REPORT.md) |
| **Phase 5: Multi-Scale Memory** | Implemented 1-Scale, 2-Scale, 3-Scale temporal decay; bounded state dynamics; eliminated gradient vanishing claims. | [EN](Docs/en/PHASE_5_MULTISCALE_MEMORY_REPORT.md) \| [TR](Docs/tr/PHASE_5_MULTISCALE_MEMORY_REPORT.md) |
| **Phase 6: Neural Scaling** | Scaled to 1M parameters; verified parameter budgets within 5%; observed lowest test loss on PFRT-1M-1Scale. | [EN](Docs/en/PHASE_6_NEURAL_SCALING_REPORT.md) \| [TR](Docs/tr/PHASE_6_NEURAL_SCALING_REPORT.md) |
| **Phase 7: Language Generation** | Precomputed projections; isolated 98% greedy repetition loop; audited Metal GPU claims vs VM CPU measurements. | [EN](Docs/en/PHASE_7_LANGUAGE_GENERATION_REPORT.md) \| [TR](Docs/tr/PHASE_7_LANGUAGE_GENERATION_REPORT.md) |
| **Phase 8: Neural Convergence & Parallel State** | Resolved mode collapse (repetition 98% → 0.0%, 100% valid UTF-8); verified `PFParallelState` $O(\log T)$ prefix scan; multi-seed growth. | [EN](Docs/en/PHASE_8_NEURAL_CONVERGENCE_REPORT.md) \| [TR](Docs/tr/PHASE_8_NEURAL_CONVERGENCE_REPORT.md) |

---

## 6. Quick Start

### Build with Swift 6
```bash
swift build
```

### Run Full Test Suite (55 Tests)
```bash
swift test
```

### Run Phase 8 Verification Suite
```bash
swift run pfcli phase8
```

### Interactive Real-Time REPL
```bash
swift run pfcli interactive --profile micro
```

### Single-Batch Overfitting Verification
```bash
swift run pfcli overfit --profile micro --epochs 150
```

---

## 7. Project Documentation Structure

All architectural and research documentation is maintained bilingually under `Docs/en/` and `Docs/tr/`:

```text
Docs/
├── en/                                     # English Documentation (Primary)
│   ├── ARCHITECTURE.md                     # Comprehensive technical specification
│   ├── PHASE_4_1_AUDIT_REPORT.md           # Baseline scientific audit
│   ├── PHASE_5_MULTISCALE_MEMORY_REPORT.md # Multi-scale memory dynamics
│   ├── PHASE_6_NEURAL_SCALING_REPORT.md    # Controlled 1M neural scaling
│   ├── PHASE_7_LANGUAGE_GENERATION_REPORT.md # Language generation & diagnostics
│   ├── PHASE_8_NEURAL_CONVERGENCE_REPORT.md  # Convergence & parallel state report
│   ├── MODE_COLLAPSE_ROOT_CAUSE.md         # Mode collapse root cause analysis
│   ├── PARALLEL_STATE_MATHEMATICS.md       # Associative prefix scan mathematics
│   ├── M5_NATIVE_BENCHMARK_REPORT.md       # Apple Silicon & VM benchmark profile
│   └── FUNCTION_PRESERVING_GROWTH_REPORT.md # Depth expansion formalization
└── tr/                                     # Türkçe Dokümantasyon
    ├── ARCHITECTURE.md
    ├── PHASE_4_1_AUDIT_REPORT.md
    ├── PHASE_5_MULTISCALE_MEMORY_REPORT.md
    ├── PHASE_6_NEURAL_SCALING_REPORT.md
    ├── PHASE_7_LANGUAGE_GENERATION_REPORT.md
    ├── PHASE_8_NEURAL_CONVERGENCE_REPORT.md
    ├── MODE_COLLAPSE_ROOT_CAUSE.md
    ├── PARALLEL_STATE_MATHEMATICS.md
    ├── M5_NATIVE_BENCHMARK_REPORT.md
    └── FUNCTION_PRESERVING_GROWTH_REPORT.md
```

---

## 8. License

MIT License. Developed for advanced research in real-time stateful neural computation.
