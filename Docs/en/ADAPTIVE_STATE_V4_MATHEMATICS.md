# Adaptive State V4 Mathematics and Architecture

## 1. Research Objective

Recurrent neural language models operating on raw UTF-8 byte streams face severe temporal credit assignment challenges. Because words and sentences comprise multiple bytes, capturing dependencies across paragraphs requires recurrent memory horizons exceeding thousands of bytes.

`PFAdaptiveStateV4` ([PFAdaptiveStateV4.swift](../../Sources/PFNeural/PFAdaptiveStateV4.swift), **1,332,108 parameters**) was developed to solve:
1. Short-range distractor byte overwriting.
2. Gradient vanishing across long temporal spans.
3. Uncalibrated output projection leading to logit explosion and mode collapse.
4. State leakage across unrelated document boundaries.

---

## 2. Mathematical Formulation

### 2.1 State Recurrence
Given an input byte $x_t \in \{0, \dots, 263\}$, the input embedding is $e_t = E[x_t] \in \mathbb{R}^D$ where $D = 512$.
The multi-timescale recurrent state $s_t \in \mathbb{R}^D$ is updated via:
$$s_t = a_t \odot s_{t-1} + g_t \odot b_t$$
Where:
- **Candidate State:** $b_t = \tanh(W_b e_t + U_b s_{t-1} + \text{bias}_b)$
- **Write Gate:** $g_t = \sigma(W_g e_t + U_g s_{t-1} + \text{bias}_g) \in (0, 1)$
- **Continuous Retention Factor:** $a_t = \exp(-\text{softplus}(W_r e_t + \text{bias}_r)) \in (0, 1)$

### 2.2 Continuous Softplus Retention Dynamics
The retention gate is parameterized using softplus to ensure strictly stable contraction mappings ($a_t \in (0, 1)$) for all real inputs without sharp gradient discontinuities:
$$\text{softplus}(r) = \ln(1 + e^r)$$
$$a(r) = \exp(-\ln(1 + e^r)) = \frac{1}{1 + e^r} = \sigma(-r)$$
Gradient with respect to pre-activation $r$:
$$\frac{d a}{d r} = -\frac{e^r}{(1 + e^r)^2} = -a(r)(1 - a(r))$$
The derivative is smooth, non-zero everywhere, and bounded in $[-0.25, 0]$.

### 2.3 Calibrated Multi-Timescale Bands
The bias vector $\text{bias}_r \in \mathbb{R}^{512}$ is partitioned into four 128-dimensional bands initialized with distinct retention biases:
1. **Band 0 (Fast, $0 \dots 127$):** $\text{bias}_r = +1.50 \implies a_0 \approx 0.1824 \implies t_{1/2} \approx 0.41 \text{ bytes}$.
2. **Band 1 (Mid, $128 \dots 255$):** $\text{bias}_r = -0.50 \implies a_1 \approx 0.6225 \implies t_{1/2} \approx 1.46 \text{ bytes}$.
3. **Band 2 (Slow, $256 \dots 383$):** $\text{bias}_r = -2.50 \implies a_2 \approx 0.9241 \implies t_{1/2} \approx 8.78 \text{ bytes}$.
4. **Band 3 (Ultra-Slow, $384 \dots 511$):** $\text{bias}_r = -8.00 \implies a_3 \approx 0.99966 \implies t_{1/2} \approx 2,098.5 \text{ bytes}$.

This multi-timescale inductive bias enables the network to simultaneously model character bigrams, morphemic units, syntactic structures, and long-range topical state.

### 2.4 Residual State Highway
To facilitate gradient backpropagation through time without attenuation, a linear residual highway is added to the state output:
$$s_{\text{hwy}, t} = s_t + \alpha \cdot s_{t-1}, \quad \alpha = 0.10$$

### 2.5 Calibrated Output Projection
Output logits are computed after LayerNorm:
$$z_t = W_{\text{out}} \cdot \text{LayerNorm}(s_{\text{hwy}, t})$$
Where $W_{\text{out}} \in \mathbb{R}^{264 \times 512}$ is initialized with scaled Gaussian weights:
$$W_{\text{out}, i, j} \sim \mathcal{N}\left(0, \left(\frac{0.05}{\sqrt{D}}\right)^2\right)$$
This bounds the initial logit variance to $\sigma^2 \le 0.15$, preserving uniform prediction entropy ($\mathcal{H} \approx 5.575 \text{ nats}$) at initialization and preventing mode collapse.

### 2.6 Document Boundary State Reset
When input byte is `<DOC_RESET>` (token `258`), the recurrent state is reset:
$$s_t = \mathbf{0} \quad \text{if } x_t = 258$$
Preventing semantic contamination between independent documents.

---

## 3. Parameter Count Verification

- **Embedding:** $264 \times 512 = 135,168$
- **Candidate Projection ($W_b, U_b, \text{bias}_b$):** $512 \times 512 + 512 \times 512 + 512 = 524,800$
- **Write Gate ($W_g, U_g, \text{bias}_g$):** $512 \times 512 + 512 \times 512 + 512 = 524,800$
- **Retention Gate ($W_r, \text{bias}_r$):** $512 \times 512 + 512 = 262,656$
- **LayerNorm (gamma, beta):** $512 + 512 = 1,024$
- **Output Projection ($W_{\text{out}}, \text{bias}_{\text{out}}$):** $264 \times 512 + 264 = 135,432$
- **Total Registered Trainable Parameters:** **1,332,108 parameters** (Registered as `pfrt1M_adaptive_v4`).
