# PFRealTime — Real-Time Stateful Neural Engine
## System Architecture & Technical Specification

> **Languages / Diller:** [English](Docs/en/ARCHITECTURE.md) | [Türkçe](Docs/tr/ARCHITECTURE.md)

---

### 1. Executive Summary & Core Philosophy

**PFRealTime** is an experimental, real-time, stateful artificial intelligence engine designed from first principles. Unlike conventional request-based Large Language Models (LLMs) that require entire sequences to be batched and buffered before quadratic-complexity attention mechanisms are computed, PFRealTime functions as a **continuously operating neural stream processor**.

Inspired by hardware audio digital signal processing (DSP) pipelines and low-latency interactive input handling (e.g., keyboard interrupt controllers), PFRealTime processes incoming events **incrementally at the byte level** as they arrive. The neural state is persistent across event boundaries, eliminating the need to re-encode the entire historical sequence or maintain an ever-growing Key-Value (KV) cache.

#### Strict Non-Derivative Paradigm
- **Pure Swift 6 & MLX-Swift**: Tensor math, automatic differentiation, and GPU acceleration.
- **No External Weights or Pretrained Models**: Initialized entirely from scratch with well-characterized statistical distributions (Xavier/He/orthogonal initializers).
- **No Tokenizer Dependency**: Direct byte-level processing over the 256 standard byte vocabulary augmented with explicit control IDs.
- **True Recurrence over Growing Contexts**: Bounded persistent state memory $O(1)$ per time-step during inference.
- **Deterministic and Lossless**: Bidirectional event serialization and streaming UTF-8 state machines.

---

### 2. Foundational Mathematical Formalization

The conceptual operational formula:
$$A[64\text{-bit}] + g = C$$
$$C[32+32\text{-bit}] + S \times T[64\text{-bit}] = E$$

is formalized into a rigorous continuous discrete-time dynamical system with learned continuous representations.

#### 2.1 Variables Definition
- $t \in \mathbb{N}$: Discrete sequence step index.
- $A(t) \in [0, 2^{64}-1]$: Monotonic timestamp in microseconds or nanoseconds representing physical arrival time.
- $g(t)$: Raw input signal (raw byte, control code, revision marker, or external audio token).
- $C(t) = \text{Pack32}(\text{type}, \text{value})$: 64-bit packed payload composed of a 32-bit `InputType` and 32-bit `InputValue`.
- $\Delta A(t) = A(t) - A(t-1) \ge 0$: Elapsed wall-clock time between consecutive events ($\Delta A(0) = 0$).
- $\tau(t) \in [0, 1]$: Normalized, numerically stable temporal delta:
  $$\tau(t) = \tanh\left(\frac{\Delta A(t)}{\tau_0}\right) \quad \text{or} \quad \log\left(1 + \frac{\Delta A(t)}{\tau_0}\right)$$
  where $\tau_0 > 0$ is a configurable time scale.
- $X(t) \in \mathbb{R}^{d_{\text{in}}}$: Continuous learned embedding representation combining event token identity and optional temporal representation:
  $$X(t) = \text{Embed}(C(t)) + \mathbb{I}_{\text{temporal}} \cdot W_{\text{time}} \cdot \phi(\Delta A(t))$$
- $S(t) \in \mathbb{R}^{d_s}$: Persistent neural state vector at step $t$.
- $T(t) \in \mathbb{R}^{V}$: Logit distribution over the output vocabulary $V$ ($V = 256 + N_{\text{control}}$).
- $E(t) \in \{0, \dots, V-1\}$: Discrete emitted byte or control event sampled from $\text{Softmax}(T(t) / \beta)$.

#### 2.2 Discrete State Transition Dynamics
For an $L$-layer stateful recurrent neural architecture with layer indices $l \in \{1, \dots, L\}$:

At layer $l$:
1. **Input**: $h^{(0)}(t) = X(t)$.
2. **Optional Temporal Gated Decay**:
   $$\lambda^{(l)} \in \mathbb{R}^{d_s} \quad (\text{learnable decay parameter})$$
   $$\alpha^{(l)}(t) = \exp\left(-\text{softplus}(\lambda^{(l)}) \cdot \tau(t)\right) \in (0, 1]^{d_s}$$
   $$\tilde{S}^{(l)}(t-1) = \alpha^{(l)}(t) \odot S^{(l)}(t-1)$$
   *(When temporal processing is disabled, $\alpha^{(l)}(t) \equiv \mathbf{1}$ and $\tilde{S}^{(l)}(t-1) = S^{(l)}(t-1)$).*

3. **Gated State Candidate & Update**:
   $$u^{(l)}(t) = W_u^{(l)} h^{(l-1)}(t)$$
   $$r^{(l)}(t) = W_r^{(l)} \tilde{S}^{(l)}(t-1)$$
   $$g^{(l)}(t) = \sigma\left(W_g^{(l)} h^{(l-1)}(t) + U_g^{(l)} \tilde{S}^{(l)}(t-1) + b_g^{(l)}\right)$$
   $$c^{(l)}(t) = \tanh\left(u^{(l)}(t) + r^{(l)}(t) + b_s^{(l)}\right)$$
   $$S^{(l)}(t) = \left(1 - g^{(l)}(t)\right) \odot \tilde{S}^{(l)}(t-1) + g^{(l)}(t) \odot c^{(l)}(t)$$

4. **Residual Inter-layer Propagation & Normalization**:
   $$h^{(l)}(t) = \text{LayerNorm}\left(S^{(l)}(t) + h^{(l-1)}(t)\right)$$

5. **Output Projection**:
   $$T(t) = W_{\text{out}} h^{(L)}(t) + b_{\text{out}} \in \mathbb{R}^{V}$$
   $$P(E(t) = k \mid S(t)) = \frac{\exp(T_k(t) / \beta)}{\sum_{j=1}^V \exp(T_j(t) / \beta)}$$

---

### 3. Universal 128-Bit Binary Event Protocol

To achieve high-throughput, low-allocation ingestion, the transport format is a fixed-size 16-byte (128-bit) binary struct aligned to 64-bit boundaries.

```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       Timestamp (UInt64)                      |
|                           [Bit 0..63]                         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       InputType (UInt32)                      |
|                           [Bit 0..31]                         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      InputValue (UInt32)                      |
|                           [Bit 0..31]                         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
Total width = 16 bytes (128 bits)
```

#### Event Type Taxonomy
| Value (`UInt32`) | Identifier | Description |
|---|---|---|
| `0x00000000` | `.rawByte` | Standard UTF-8 raw byte (`InputValue` in `0x00..0xFF`). |
| `0x00000001` | `.numeric` | Direct numeric primitive (integer or fixed-point index). |
| `0x00000002` | `.symbol` | Special syntax / math operator identifier. |
| `0x00000003` | `.control` | Engine control signal (interrupt, halt, sync). |
| `0x00000004` | `.sequenceBoundary` | Explicit boundary (End of Request / EOS marker). |
| `0x00000005` | `.audioSample` | Reserved for discrete audio codebook token. |
| `0x00000006` | `.generateRequest` | Trigger output generation mode. |
| `0x00000007` | `.stateReset` | Hard reset of persistent neural state to zero. |
| `0x00000008` | `.inputRevision` | Backspace / edit revision indicator. |

#### Thread-Safe Lock-Free Ring Buffer
- Power-of-2 fixed capacity ring buffer (`EventRingBuffer`).
- Atomic head/tail indices with memory ordering semantics for zero-allocation producer-consumer event transport.
- Built-in backpressure strategies: `dropOldest`, `blockProducer`, or `errorOnOverflow`.

---

### 4. Lossless Tokenizer-Free Byte Engine

Conventional LLMs rely on subword tokenizers (BPE, WordPiece, Unigram) that introduce tokenizer artifacts, language biases, multi-character boundaries, and huge embedding matrices (32K - 128K vocabulary sizes).

PFRealTime operates directly on raw bytes:
- **Base Byte Range**: 256 possible byte values ($0 \dots 255$).
- **Control Tokens**:
  - `ID 256`: `<PAD>`
  - `ID 257`: `<EOS>` (Sequence Boundary)
  - `ID 258`: `<RESET>` (State Reset)
  - `ID 259`: `<REVISION>` (Input Revision / Backspace)
  - `ID 260`: `<GENERATE>` (Trigger Response)
  - `ID 261`: `<MASK>` (Auxiliary masking)
- **Total Vocabulary Size**: $V = 264$.

#### Incremental UTF-8 Decoding State Machine
Streaming output byte-by-byte cannot naively call `String(bytes:encoding:)` because multi-byte Unicode codepoints (such as Turkish characters `ğ`, `ş`, `ı`, `ç`, `ö`, `ü`, and 4-byte emojis `🚀`) arrive one byte at a time.
An incremental finite state machine (FSM) tracks the expected continuation bytes:
- 1-byte sequence: `0xxxxxxx` (ASCII $0 \dots 127$) $\to$ Emits Unicode scalar immediately.
- 2-byte sequence: `110xxxxx 10xxxxxx` $\to$ Buffers byte 1, emits on byte 2.
- 3-byte sequence: `1110xxxx 10xxxxxx 10xxxxxx` $\to$ Emits on byte 3.
- 4-byte sequence: `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` $\to$ Emits on byte 4.
- Invalid bytes: Fallback replacement character `\u{FFFD}` without crashing or dropping subsequent valid bytes.

---

### 5. Persistent Neural Model Architecture

```text
               +----------------------------------+
               | Raw Binary Event (128-bit)       |
               +-----------------+----------------+
                                 |
                                 v
               +-----------------+----------------+
               | Token & Delta-Time Extraction    |
               +-----------------+----------------+
                                 |
                                 v
               +-----------------+----------------+
               | Trainable Embedding Layer        |
               | (V=264 -> d_model)               |
               +-----------------+----------------+
                                 |
                                 v
       +--------------------------------------------------+
       | Recurrent Stateful Block Layer 1                 |
       |  - Optional Temporal Decay (alpha)               |
       |  - State Gate (g) & Candidate (c)                |
       |  - Persistent State S1 (retained across steps)   |
       |  - Residual connection + LayerNorm               |
       +-------------------------+------------------------+
                                 |
                                 v
       +--------------------------------------------------+
       | Recurrent Stateful Block Layer L                 |
       |  - Persistent State SL                           |
       +-------------------------+------------------------+
                                 |
                                 v
               +-----------------+----------------+
               | Output Projection Layer          |
               | (d_model -> V=264 Logits)        |
               +-----------------+----------------+
                                 |
                                 v
               +-----------------+----------------+
               | Temperature / Top-K / Top-P      |
               | Sampling Engine                  |
               +-----------------+----------------+
                                 |
                                 v
               +-----------------+----------------+
               | Streaming Incremental UTF-8 FSM  |
               +----------------------------------+
```

#### Dual Execution Modes
1. **Full-Sequence (Training / Evaluation)**:
   Takes tensor shape `[Batch, SequenceLength, 1]`, processes along the temporal dimension using vectorized loops or scan operations, returning logits `[Batch, SequenceLength, VocabSize]` and updated state `[Layers, Batch, HiddenDim]`.
2. **Incremental Single-Step (Real-Time Inference)**:
   Takes tensor shape `[Batch, 1]` or single event, updates persistent state in-place:
   $$S(t) \leftarrow F_\theta(S(t-1), X(t))$$
   Produces single-step logit vector `[Batch, VocabSize]` with zero historical recomputation.

---

### 6. Memory & Computational Complexity Analysis

#### 6.1 Inference Complexity (Per Token / Event)
| Metric | Standard Transformer | Linear Attention / Mamba | **PFRealTime Stateful Engine** |
|---|---|---|---|
| **Step Time Complexity** | $O(N)$ (where $N$ is context length) | $O(1)$ | **$O(1)$** |
| **Step Memory Allocation** | $O(N)$ (KV Cache growth) | $O(1)$ (Fixed state) | **$O(1)$ (Bounded persistent state)** |
| **Total Sequence Time ($N$ steps)** | $O(N^2)$ | $O(N)$ | **$O(N)$** |
| **State Memory Footprint** | Grows with $N \cdot d \cdot L$ | Fixed $(d_s \times L)$ | **Fixed $(L \times d_s \times \text{sizeof(Float32)})$** |

For `PFRT-Micro` ($L=2, d_s=192$):
- Persistent state size = $2 \times 192 \times 4 \text{ bytes} = 1.536 \text{ KB}$ per batch item!
- For 100,000 steps, KV cache in Transformer would require hundreds of megabytes; PFRealTime stays strictly at **1.5 KB**.

#### 6.2 Training Complexity (Backpropagation Through Time — TBPTT)
- Truncated chunk length: $K$ (e.g., $64 \dots 256$ bytes).
- Forward pass time: $O(K \cdot L \cdot d_s^2)$.
- Backward pass time: $O(K \cdot L \cdot d_s^2)$.
- Detached state between chunks allows streaming through millions of bytes with constant GPU memory envelope!

---

### 7. Progressive Model Scaling Profiles

| Profile Name | Layers ($L$) | Hidden Dim ($d_s$) | Embedding Dim ($d_{\text{in}}$) | Approx Parameters | Target Usage |
|---|---:|---:|---:|---:|---|
| **PFRT-Micro** | 2 | 192 | 128 | **~100K** | Immediate verification, edge, unit tests |
| **PFRT-1M** | 4 | 384 | 256 | **~1.1M** | Micro-corpus language acquisition |
| **PFRT-10M** | 8 | 768 | 512 | **~10.2M** | Multi-lingual text & code modeling |
| **PFRT-50M** | 16 | 1280 | 768 | **~52M** | Deep temporal modeling & reasoning |
| **PFRT-124M** | 24 | 1600 | 1024 | **~125M** | Desktop real-time assistant |
| **PFRT-500M** | 32 | 2560 | 1536 | **~500M** | High-capacity conversational intelligence |
| **PFRT-1B** | 40 | 3584 | 2048 | **~1.03B** | Advanced synthesis & complex reasoning |

Every profile calculates its precise parameter count directly from registered MLX tensors at runtime.

---

### 8. Implementation Roadmap (Phases 1 to 7)

- **Phase 1 — Mathematical Foundation & Architecture Specification**: Formal equations, complexity proofs, documentation (`ARCHITECTURE.md`, `RESEARCH.md`).
- **Phase 2 — Binary Event Protocol & Byte Engine**: 128-bit event struct, ring buffer, lossless UTF-8 incremental streaming decoder, round-trip tests.
- **Phase 3 — Micro Neural Model (~100K)**: Initialized stateful architecture, MLX forward/backward loops, single-batch overfitting, gradient flow verification, incremental vs full sequence numerical equivalence.
- **Phase 4 — Language Learning & Native Dataset Engine**: Native Swift streaming dataset loader, cross-entropy loss, AdamW optimizer, TBPTT training loop.
- **Phase 5 — Persistent Real-Time Runtime & Interactive CLI**: Live event ingestion, persistent state updates, interactive terminal REPL, state rollback / backspace replay.
- **Phase 6 — Architectural Research**: Temporal decay ablation, state gate variations, residual variations.
- **Phase 7 — Progressive Model Scaling**: Profile expansion up to 124M+ parameters.
