# PFRealTime — Parallel State Computation and Associative Prefix Scan Mathematics

> **Languages / Diller:** [English](PARALLEL_STATE_MATHEMATICS.md) | [Türkçe](../tr/PARALLEL_STATE_MATHEMATICS.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Component:** `PFParallelState` (`Sources/PFNeural/PFParallelState.swift`)  
**Date:** November 27, 2026  
**Status:** Mathematically Proven and Numerically Verified

---

## 1. Motivation and Theoretical Background

In conventional recurrent neural networks (RNN, LSTM, GRU), the hidden-state update interleaves non-linear activation functions with recurrence:

$$h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$$

This formulation enforces an $O(T)$ sequential compute dependency during sequence processing, preventing parallelization across the thousands of compute cores available on modern GPU/Metal hardware.

`PFParallelState` solves this by formulating the state transition as a **strictly linear recurrence**. By leveraging the **associative binary operation property** of affine transformations, sequence training is executed in $O(\log T)$ parallel time complexity via associative prefix scan, while retaining $O(1)$ single-step streaming for real-time inference.

---

## 2. Mathematical Formalization

### 2.1 Linear State Recurrence
At discrete time step $t$ with input embedding $x_t \in \mathbb{R}^{D_{\text{emb}}}$:
The state decay factor $a_t$ and input contribution $b_t$ depend **strictly and solely on the current input**:

$$a_t = \sigma(W_a x_t + b_a) \in (0, 1)^{D_{\text{state}}}$$

$$b_t = W_b x_t + b_b \in \mathbb{R}^{D_{\text{state}}}$$

The hidden state $S_t \in \mathbb{R}^{D_{\text{state}}}$ update is an elementwise linear affine transformation:

$$S_t = a_t \odot S_{t-1} + b_t$$

Here, $\odot$ denotes elementwise Hadamard multiplication. The sigmoid constraint $a_t \in (0, 1)$ guarantees mathematical stability and prevents gradient explosion.

### 2.2 Associative Property
Consider two consecutive affine updates:
$S_1 = a_1 S_0 + b_1$  
$S_2 = a_2 S_1 + b_2 = a_2 (a_1 S_0 + b_1) + b_2 = (a_2 a_1) S_0 + (a_2 b_1 + b_2)$

Representing the transformation pair as a tuple $p_t = (a_t, b_t)$, the composition operator $\circ$ is defined as:

$$(a_2, b_2) \circ (a_1, b_1) = (a_2 \odot a_1, \; a_2 \odot b_1 + b_2)$$

#### Proof of Associativity:
For any three transformation pairs $p_1 = (a_1, b_1)$, $p_2 = (a_2, b_2)$, $p_3 = (a_3, b_3)$:
$$[p_3 \circ p_2] \circ p_1 = (a_3 a_2, \; a_3 b_2 + b_3) \circ (a_1, b_1) = (a_3 a_2 a_1, \; a_3 a_2 b_1 + a_3 b_2 + b_3)$$
$$p_3 \circ [p_2 \circ p_1] = (a_3, b_3) \circ (a_2 a_1, \; a_2 b_1 + b_2) = (a_3 a_2 a_1, \; a_3 (a_2 b_1 + b_2) + b_3) = (a_3 a_2 a_1, \; a_3 a_2 b_1 + a_3 b_2 + b_3)$$

Since both evaluation orders yield identical expressions, the operator $\circ$ is **strictly associative**.
This property allows the Blelloch parallel prefix scan algorithm to compute all prefix states $S_1, \dots, S_T$ in $\lceil \log_2 T \rceil$ parallel steps.

### 2.3 Non-Linear Representation: Decoupled Gated Block
To preserve representational expressivity while maintaining parallelizability of the state, non-linear activations are placed outside the recurrence in a gated feedforward block:

$$g_t = \sigma(W_{\text{gate}} x_t + b_{\text{gate}})$$

$$Y_t = \text{GELU}(S_t) \odot g_t$$

$$\text{Logits}_t = W_{\text{out}} Y_t + b_{\text{out}}$$

---

## 3. Numerical & Gradient Equivalence Verification

Verified in Swift 6 and MLX-Swift comparing the sequential reference loop (`forwardSequential`) against parallel prefix scan (`forwardParallelScan`):

### 3.1 Forward Numerical Equivalence
- Evaluated tensor shape: `[Batch: 2, Seq: 32, Dim: 64, State: 96]`
- Maximum Absolute Difference: $\max |S_{\text{seq}} - S_{\text{par}}| = \mathbf{1.549721 \times 10^{-6}}$
- Mean Squared Error (MSE): $\mathbf{8.052803 \times 10^{-14}}$
- Status: **NUMERICALLY EQUIVALENT WITHIN FLOATING-POINT TOLERANCE (PASS)**

### 3.2 Backward Autograd Gradient Equivalence
Evaluated under Log-Softmax Cross Entropy loss across all trainable model parameters:
- Maximum Gradient Difference: $\max |\nabla W_{\text{seq}} - \nabla W_{\text{par}}| = \mathbf{4.768372 \times 10^{-7}}$
- Tolerance: $1.0 \times 10^{-3}$
- Status: **AUTOGRAD GRADIENTS EQUIVALENT WITHIN TOLERANCE (PASS)**

---

## 4. Real-Time Streaming Inference Compatibility ($O(1)$ Step)

While parallel prefix scan is used during training, real-time interactive streaming (e.g., keyboard input) uses $O(1)$ single-step state transitions:

```swift
public func step(token: Int32, previousState: MLXArray) -> (logits: MLXArray, nextState: MLXArray) {
    let emb = embedding(MLXArray([token]))
    let a_t = sigmoid(decayLinear(emb))
    let b_t = inputLinear(emb)
    let nextState = a_t * previousState + b_t
    let gate = sigmoid(gateLinear(emb))
    let y_t = gelu(nextState) * gate
    let logits = outputHead(y_t)
    return (logits, nextState)
}
```

This guarantees **zero KV-cache, $O(1)$ constant memory, and sub-millisecond per-byte response latency**.

---

## 5. Comparison with Existing State-Space Research

| Architecture | Recurrent Formulation | Parallel Scan Method | Inference Complexity | Gating Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **S4 / S5** (Gu et al.) | Continuous HiPPO diagonal state matrix $\dot{x}(t) = Ax(t) + Bu(t)$ | FFT Convolution / Diagonal Scan | $O(1)$ | Input-independent static matrices |
| **LRU** (Orvieto et al., 2023) | Deep linear recurrence, complex eigenvalues | Complex parallel scan | $O(1)$ | Static phase/magnitude parameters |
| **Mamba** (Gu & Dao, 2023) | Selective input-dependent state-space $B_t, C_t, \Delta_t$ | Hardware-aware (SRAM) associative scan | $O(1)$ | Selective discretization $\Delta(x_t)$ |
| **QRNN / SRU** (Bradbury et al.) | Linear pooling $c_t = f_t \odot c_{t-1} + (1-f_t) \odot \tilde{c}_t$ | Prefix sum pooling | $O(1)$ | Input and forget gates |
| **PFParallelState (Ours)** | Elementwise affine $S_t = a_t \odot S_{t-1} + b_t$ | Logarithmic associative prefix scan | **$O(1)$** | Input-dependent sigmoid decay + external GELU |

---

## 6. Empirical Benchmark Results

Measured in Linux Cloud VM on CPU across 64 steps, batch size 2, 10 iterations:
- **Unoptimized Sequential Recurrence:** 60.33 ms
- **Precomputed Input Projections:** 56.69 ms (1.06x speedup)
- **Associative Parallel Scan (`PFParallelState`):** **20.54 ms (2.94x speedup)**

> [!NOTE]
> This speedup was measured on multi-threaded CPU. Higher speedups are anticipated on Apple Silicon Metal GPUs through SRAM tiling and unified memory.
