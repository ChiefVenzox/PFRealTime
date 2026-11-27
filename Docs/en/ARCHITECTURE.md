# PFRealTime — Real-Time Stateful Neural Engine
## System Architecture & Technical Specification

> **Languages / Diller:** [English](ARCHITECTURE.md) | [Türkçe](../tr/ARCHITECTURE.md)

---

### 1. Executive Summary & Core Philosophy

**PFRealTime** is an experimental, real-time, stateful artificial intelligence engine designed from first principles. Unlike conventional request-based Large Language Models (LLMs) that require entire sequences to be batched and buffered before quadratic-complexity attention mechanisms are computed, PFRealTime functions as a **continuously operating neural stream processor**.

Inspired by hardware audio digital signal processing (DSP) pipelines and low-latency interactive input handling (e.g., keyboard interrupt controllers), PFRealTime processes incoming events **incrementally at the byte level** as they arrive. The neural state is persistent across event boundaries, eliminating the need to re-encode the entire historical sequence or maintain an ever-growing Key-Value (KV) cache.

#### Strict Non-Derivative Paradigm
- **Pure Swift 6 & MLX-Swift**: Tensor math, automatic differentiation, and GPU acceleration.
- **No External Weights or Pretrained Models**: Initialized entirely from scratch with well-characterized statistical distributions (Xavier/He/orthogonal initializers).
- **No Tokenizer Dependency**: Direct byte-level processing over the 256 standard byte vocabulary augmented with explicit control IDs ($V = 264$).
- **True Recurrence over Growing Contexts**: Bounded persistent state memory $O(1)$ per time-step during inference.
- **Deterministic and Lossless**: Bidirectional event serialization and streaming UTF-8 state machines.
- **Parallel State Computation**: Linear recurrence admitting $O(\log T)$ associative prefix scan training without abandoning $O(1)$ real-time step streaming.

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
- $T(t) \in \mathbb{R}^{V}$: Logit distribution over the output vocabulary $V$ ($V = 256 + N_{\text{control}} = 264$).
- $E(t) \in \{0, \dots, V-1\}$: Discrete emitted byte or control event sampled from $\text{Softmax}(T(t) / \beta)$.

#### 2.2 Discrete State Transition Dynamics
Two complementary recurrent formulations are implemented:

##### Option A: Standard Micro Gated Recurrence
For layer $l \in \{1, \dots, L\}$:
1. **Input**: $h^{(0)}(t) = X(t)$.
2. **Optional Temporal Gated Decay**:
   $$\alpha^{(l)}(t) = \exp\left(-\text{softplus}(\lambda^{(l)}) \cdot \tau(t)\right) \in (0, 1]^{d_s}$$
   $$\tilde{S}^{(l)}(t-1) = \alpha^{(l)}(t) \odot S^{(l)}(t-1)$$
3. **Gated State Candidate & Update**:
   $$u^{(l)}(t) = W_u^{(l)} h^{(l-1)}(t)$$
   $$r^{(l)}(t) = W_r^{(l)} \tilde{S}^{(l)}(t-1)$$
   $$g^{(l)}(t) = \sigma\left(W_g^{(l)} h^{(l-1)}(t) + U_g^{(l)} \tilde{S}^{(l)}(t-1) + b_g^{(l)}\right)$$
   $$c^{(l)}(t) = \tanh\left(u^{(l)}(t) + r^{(l)}(t) + b_s^{(l)}\right)$$
   $$S^{(l)}(t) = \left(1 - g^{(l)}(t)\right) \odot \tilde{S}^{(l)}(t-1) + g^{(l)}(t) \odot c^{(l)}(t)$$

##### Option B: PFParallelState Associative Linear Recurrence
To resolve sequential training bottlenecks, `PFParallelState` formulates recurrence as a strictly input-dependent linear affine map:
$$a_t = \sigma(W_a x_t + b_a) \in (0, 1)^{d_s}, \quad b_t = W_b x_t + b_b \in \mathbb{R}^{d_s}$$
$$S_t = a_t \odot S_{t-1} + b_t$$
Using the associative property $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$, sequence training is evaluated in $O(\log T)$ via parallel prefix scan. Non-linear expressive power is provided outside the recurrence:
$$Y_t = \text{GELU}(S_t) \odot \sigma(W_{\text{gate}} x_t + b_{\text{gate}})$$

---

### 3. Universal 128-Bit Binary Event Protocol

Fixed-size 16-byte (128-bit) binary struct aligned to 64-bit boundaries:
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

Event serialization overhead is empirically measured at **0.698 µs** per event, capable of ingesting over 1.4 million events per second.

---

### 4. Lossless Tokenizer-Free Byte Engine

Direct byte-level processing over 264 discrete token IDs:
- Bytes `0...255`: Raw UTF-8 bytes.
- Token `256`: `<PAD>`
- Token `257`: `<EOS>` (Sequence Boundary)
- Token `258`: `<RESET>` (State Reset)
- Token `259`: `<REVISION>` (Input Revision / Backspace)
- Token `260`: `<GENERATE>` (Trigger Response)
- Token `261`: `<MASK>` (Auxiliary masking)

Streaming incremental UTF-8 FSM handles partial multi-byte sequences (Turkish characters, emojis) and invalid bytes gracefully with `\u{FFFD}` recovery.

---

### 5. Memory & Computational Complexity

| Metric | Standard Transformer | Linear Attention / Mamba | **PFRealTime Stateful Engine** |
| :--- | :--- | :--- | :--- |
| **Inference Step Time** | $O(N)$ (Context length) | $O(1)$ | **$O(1)$** |
| **Inference Step Memory** | $O(N)$ (KV Cache growth) | $O(1)$ (Fixed state) | **$O(1)$ (Fixed state)** |
| **Sequence Training Time** | $O(N^2)$ (Attention) | $O(N)$ | **$O(N)$ or $O(\log N)$ parallel** |
| **State Memory Footprint** | Grows indefinitely | Fixed $(d_s \times L)$ | **Fixed: $L \times d_s \times 4$ bytes** |

For `PFRT-Micro` ($L=2, d_s=96$), state footprint is strictly **768 bytes**.

---

### 6. Model Scaling Profiles

| Profile Name | Layers ($L$) | Hidden Dim ($d_s$) | Embedding Dim ($d_{\text{in}}$) | Registered Parameters | Target Usage |
| :--- | :---:| :---:| :---:| :---:| :--- |
| **PFRT-Micro** | 2 | 192 | 128 | **106,632** | Immediate verification, edge, unit tests |
| **PFRT-1M** | 4 | 240 | 160 | **1,031,784** | Micro-corpus language acquisition |
| **PFRT-10M** | 8 | 560 | 384 | **10,321,640** | Multilingual text & stream modeling |
| **PFRT-50M** | 16 | 1280 | 768 | **~52M** | Deep temporal modeling & reasoning |
| **PFRT-124M** | 24 | 1600 | 1024 | **~125M** | Desktop real-time assistant |
| **PFRT-500M** | 32 | 2560 | 1536 | **~500M** | High-capacity conversational intelligence |
| **PFRT-1B** | 40 | 3584 | 2048 | **~1.03B** | Advanced synthesis & complex reasoning |
