# Mathematical Foundations of Adaptive Associative Matrix Memory

## Theoretical Overview

Standard recurrence and scalar state spaces ($S_t \in \mathbb{R}^D$) suffer from inner-product interference: when new information is added additively ($S_t = \lambda S_{t-1} + h_t$), retrieving past tokens requires taking inner products with stored vectors. As sequence length $T$ grows, the signal-to-noise ratio drops as $\mathcal{O}(1/\sqrt{T})$, resulting in catastrophic forgetting of precise associations over long horizons.

`PFAdaptiveMatrixMemory` replaces scalar/vector state representations with an associative outer-product matrix memory:
$$M_t \in \mathbb{R}^{D_v \times D_k}$$
where key projection dimension $D_k = 32$ and value projection dimension $D_v = 32$. The persistent state is represented as a compact $32 \times 32$ floating-point matrix, guaranteeing a strictly bounded constant memory footprint:
$$\text{Memory} = 32 \times 32 \times 4\text{ bytes} = 4,096\text{ bytes}$$

---

## 1. Mathematical Formulation

At step $t$, given the token representation $x_t \in \mathbb{R}^{D_{in}}$:

### 1.1 Projections & Gating
1. **Key Projection:**
   $$k_t = \text{LayerNorm}(W_k x_t + b_k) \in \mathbb{R}^{D_k}, \quad \|k_t\|_2 \approx 1$$
2. **Value Projection:**
   $$v_t = W_v x_t + b_v \in \mathbb{R}^{D_v}$$
3. **Retention Gate (Forgetting Factor):**
   $$\lambda_t = \sigma(W_\lambda x_t + b_\lambda) \in (0, 1)$$
4. **Adaptive Write Gate:**
   $$\eta_t = \sigma(W_\eta x_t + b_\eta) \in (0, 1)$$

### 1.2 State Update Dynamics: Outer-Product vs Error-Corrective Delta Mode
`PFAdaptiveMatrixMemory` supports two update modes:

#### Mode A: Outer-Product Associative Update
$$M_t = \lambda_t M_{t-1} + \eta_t (v_t \otimes k_t^\top)$$
where $\otimes$ denotes the outer product $(v \otimes k)_{ij} = v_i k_j$.

#### Mode B: Error-Corrective Delta Rule Update
In the delta rule formulation, the memory first performs an associative read with key $k_t$:
$$\hat{v}_t = M_{t-1} k_t$$
The memory state is updated only by the *unpredicted residual* (the difference between incoming value and retrieved prediction):
$$\Delta M_t = (v_t - \hat{v}_t) \otimes k_t^\top$$
$$M_t = \lambda_t M_{t-1} + \eta_t \Delta M_t$$

If key $k_t$ already maps accurately to $v_t$, the residual $v_t - \hat{v}_t \approx 0$, preventing capacity saturation and memory degradation.

---

## 2. Associative Read Mechanism

Given a query key $q_t \in \mathbb{R}^{D_k}$:
$$\hat{v}_t = M_t q_t \in \mathbb{R}^{D_v}$$

Because keys are normalized ($\|k\|_2 \approx 1$ and $\mathbb{E}[k_i^\top k_j] \approx 0$ for $i \neq j$):
$$M_t q_t \approx \sum_{s \le t} \lambda^{t-s} \eta_s v_s (k_s^\top q_t)$$
When $q_t = k_m$, the dot product $k_m^\top k_m \approx 1$ isolates value $v_m$, while orthogonal distractor keys produce near-zero crosstalk.

---

## 3. Computational Complexity Comparison

| Mechanism | State Dimensions | Per-Step Memory | Per-Step Compute | Context Scaling |
| :--- | :--- | :--- | :--- | :--- |
| **Standard KV Cache** | $L \times T \times D$ | $\mathcal{O}(T)$ (Unbounded) | $\mathcal{O}(T)$ | Quadratic $\mathcal{O}(T^2)$ |
| **Vector Selective Memory** | $D = 96$ | 384 bytes | $\mathcal{O}(D)$ | Linear $\mathcal{O}(T)$ |
| **PFAdaptiveMatrixMemory** | $32 \times 32$ | **4,096 bytes (Strictly $O(1)$)** | **$\mathcal{O}(D_v D_k)$ (Constant)** | **Strictly Linear $\mathcal{O}(T)$** |

The matrix representation provides associative capacity proportional to $\min(D_v, D_k) = 32$ orthogonal patterns, allowing long-term retention across thousands of sequence steps without token caching.
