# PFRealTime — Real-Time Stateful Neural Engine

> **A real-time, stateful artificial intelligence engine built from scratch using Swift 6, MLX-Swift, and Apple Metal / CPU acceleration.**

PFRealTime investigates an alternative to traditional request-based large language model architectures by developing a **continuously operating neural stream processor**. Inspired by the immediate processing behavior of audio DSP hardware and keyboard interrupt pipelines, the engine receives, converts, processes, and responds to incoming data **incrementally at the byte level** rather than waiting for an entire input sequence.

---

## Key Features

- **Pure Swift 6 & MLX-Swift**: First-principles implementation of tensor computation, automatic differentiation, and accelerated GPU/CPU execution.
- **Zero Pretrained Weights or Fallbacks**: All neural parameters are initialized from scratch with orthogonal, Xavier, or He distributions.
- **Tokenizer-Free Byte Engine**: Lossless UTF-8 byte stream processing across the 256 byte vocabulary plus 8 explicit control tokens ($V = 264$).
- **Bounded Persistent State ($O(1)$ Step Memory)**: Operates without an ever-growing KV cache. State updates are computed incrementally in $O(1)$ memory per step.
- **Universal 128-Bit Event Protocol**: High-throughput binary serialization (`Timestamp: UInt64`, `InputType: UInt32`, `InputValue: UInt32`) with lock-free ring buffers and backpressure management.
- **Temporal Processing & Dynamic State Decay**: Optional bounded temporal decay $\alpha(t) = \exp(-\text{softplus}(\lambda) \cdot \tau(t))$ that separates typing speed from semantic understanding.
- **Dual Execution Modes**: Mathematically equivalent full-sequence batched mode (for training / TBPTT) and incremental step mode (for sub-millisecond real-time inference).
- **Interactive Runtime & Replay**: Continuous streaming generation, temperature / Top-K / Top-P sampling, and state rollback for input corrections (backspaces).

---

## Architecture Overview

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
  - u = W_in * x
  - r = W_state * S_prev
  - g = sigmoid(W_gate * x + U_gate * S_prev + b_gate)
  - c = tanh(u + r + b_state)
  - S_new = (1 - g) * S_prev + g * c
  - Residual connection + LayerNorm
         ↓
Output Projection (d_model -> V=264 Logits)
         ↓
Autoregressive Sampling (Greedy, Temp, Top-K, Top-P)
         ↓
Streaming Incremental UTF-8 FSM (Multi-byte Unicode & Turkish characters)
```

---

## Model Profiles

| Profile | Layers | Hidden Dim | Embedding Dim | Approx Parameters | Target |
|---|---:|---:|---:|---:|---|
| **PFRT-Micro** | 2 | 192 | 128 | **~100K** | Immediate verification, edge, unit tests |
| **PFRT-1M** | 4 | 384 | 256 | **~1.1M** | Micro-corpus language acquisition |
| **PFRT-10M** | 8 | 768 | 512 | **~10.2M** | Text and code stream modeling |
| **PFRT-50M** | 16 | 1280 | 768 | **~52M** | Deep temporal modeling |
| **PFRT-124M** | 24 | 1600 | 1024 | **~125M** | Desktop real-time assistant |
| **PFRT-500M** | 32 | 2560 | 1536 | **~500M** | High-capacity conversational intelligence |
| **PFRT-1B** | 40 | 3584 | 2048 | **~1.03B** | Advanced synthesis & complex reasoning |

---

## Quick Start

### Build with Swift 6
```bash
swift build
```

### Run Tests
```bash
swift test
```

### Run Real-Time Interactive CLI
```bash
swift run pfcli interactive --profile micro
```

### Run Single-Batch Overfitting Verification
```bash
swift run pfcli overfit --profile micro --epochs 150
```

---

## Project Structure

```text
PFRealTime/
├── Package.swift
├── README.md
├── ARCHITECTURE.md
├── RESEARCH.md
├── Sources/
│   ├── PFCore/            # 128-bit event protocol, codec, ring buffer, config
│   ├── PFByteEngine/      # Lossless byte encoder/decoder, streaming UTF-8 FSM
│   ├── PFNeural/          # Recurrent state cell, temporal gates, PFRealTimeModel
│   ├── PFTraining/        # TBPTT trainer, AdamW, loss function, dataset engine
│   ├── PFRuntime/         # Persistent inference runtime, sampling, state manager
│   ├── PFGrowth/          # Model expansion and weight migration
│   ├── PFBenchmark/       # Latency, throughput, and memory benchmarks
│   └── PFCLI/             # Command-line interface and interactive REPL
└── Tests/
    ├── PFCoreTests/
    ├── PFByteEngineTests/
    ├── PFNeuralTests/
    ├── PFTrainingTests/
    └── PFRuntimeTests/
```

---

## License
MIT License. Developed for research in stateful real-time neural computation.
