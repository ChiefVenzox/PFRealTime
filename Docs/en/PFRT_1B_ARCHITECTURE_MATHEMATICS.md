# PFParallelState1B Architecture & Mathematical Foundations

## 1. Mathematical Architecture Specification

`PFParallelState1B` is an independently designed, multi-layer linear associative recurrence model scaled to the 1-Billion parameter threshold.

### Hyperparameters:
- **Number of Recurrent Layers:** $L = 27$
- **Input / Layer Dimension:** $D_{in} = 2048$
- **Recurrent State Dimension:** $D_{state} = 4608$
- **Vocabulary Size:** $V = 264$ (256 raw bytes + 8 control tokens)

---

## 2. Layer-by-Layer Mathematical Operations

For layer $l \in \{1, \dots, L\}$ and input sequence $X \in \mathbb{R}^{B \times T \times D_{in}}$:

1. **Gating and Input Projections:**
   $$A_t = \sigma(X_t W_A + b_A) \in \mathbb{R}^{B \times D_{state}}$$
   $$B_t = X_t W_B + b_B \in \mathbb{R}^{B \times D_{state}}$$
   $$G_t = \sigma(X_t W_{gate} + b_{gate}) \in \mathbb{R}^{B \times D_{state}}$$

2. **Associative Linear Recurrence:**
   $$S_t = A_t \odot S_{t-1} + B_t \in \mathbb{R}^{B \times D_{state}}$$

3. **Gated Output Projection with Residual Connection:**
   $$Y_t = (S_t \odot G_t) W_{proj} + b_{proj} \in \mathbb{R}^{B \times D_{in}}$$
   $$H_t = \text{LayerNorm}(X_t + Y_t) \in \mathbb{R}^{B \times D_{in}}$$

---

## 3. Exact Parameter Accounting

- **Token Embedding:** $V \times D_{in} = 264 \times 2048 = 540,672$
- **Output LM Head:** $D_{in} \times V + V = 2048 \times 264 + 264 = 540,936$
- **Per-Layer Parameters:**
  - $W_A, W_B, W_{gate} \in \mathbb{R}^{2048 \times 4608}$: $3 \times 9,437,184 = 28,311,552$
  - $b_A, b_B, b_{gate} \in \mathbb{R}^{4608}$: $3 \times 4608 = 13,824$
  - $W_{proj} \in \mathbb{R}^{4608 \times 2048}$: $9,437,184$
  - $b_{proj} \in \mathbb{R}^{2048}$: $2048$
  - $\gamma, \beta \in \mathbb{R}^{2048}$: $2 \times 2048 = 4096$
  - **Total Per Layer:** $37,768,704$ parameters
- **27 Layers Total:** $27 \times 37,768,704 = 1,019,755,008$
- **Total Registered Parameters:**
  $$1,019,755,008 + 540,672 + 540,936 = \mathbf{1,020,836,616 \text{ parameters}}$$
  $$\text{Deviation from } 1.0\text{B} = \frac{1,020,836,616 - 1,000,000,000}{1,000,000,000} = \mathbf{+2.08\%} \quad (\text{Target: } \pm 5.0\%)$$
