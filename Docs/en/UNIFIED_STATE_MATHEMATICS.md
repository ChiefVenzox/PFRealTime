# Mathematical Foundations of the Unified Adaptive State Machine (PFUnifiedState)

> **Languages / Diller:** [English](UNIFIED_STATE_MATHEMATICS.md) | [Türkçe](../tr/UNIFIED_STATE_MATHEMATICS.md)

**Architecture:** `PFUnifiedState`  
**Milestone:** Phase 10  
**Authors:** PFRealTime Neural Intelligence Team  
**Date:** November 27, 2026  

---

## 1. High-Level Mathematical Pipeline

The `PFUnifiedState` architecture unifies learned hierarchical data representation, dynamic conditional routing, parallel associative state computation, and selective persistent neural memory into an unbroken, strictly causal mathematical state sequence:

$$e_t \xrightarrow{} x_t \xrightarrow{} (b_t, m_t) \xrightarrow{} r_t, k^* \xrightarrow{} s_t \xrightarrow{} (w_t, M_t) \xrightarrow{} \hat{y}_t$$

Where:
1. $e_t = (v_t, \tau_t, \text{flags}_t) \in \mathcal{E}$ represents the 128-bit incoming event.
2. $x_t \in \mathbb{R}^{d_{byte}}$ is the dense byte embedding of token $v_t \in \{0, \dots, 263\}$.
3. $b_t \in (0, 1)$ is the dynamic boundary probability and $m_t \in \mathbb{R}^{d_{macro}}$ is the macro state representation.
4. $r_t \in \mathbb{R}^K$ and $k^* = \arg\max_k r_{t,k}$ represent Top-1 adaptive expert routing.
5. $s_t \in \mathbb{R}^{d_{state}}$ is the fast parallel associative state computed via prefix scan.
6. $w_t \in (0, 1)^{d_{mem}}$ and $M_t \in \mathbb{R}^{d_{mem}}$ represent the selective persistent neural memory.
7. $\hat{y}_t \in \mathbb{R}^{264}$ is the next-byte output prediction logit distribution.

---

## 2. Formal Layerwise State Transitions

### 2.1. Learned Hierarchical Representation (PFAdaptiveRepresentation)
The byte embedding $x_t = W_{emb}[v_t]$ feeds a recurrent byte cell and a causal dynamic boundary detector:

$$\tilde{h}_t^{byte} = \tanh(W_x x_t + U_x h_{t-1}^{byte} + \beta_x)$$
$$b_t = \sigma(W_{bound} x_t + U_{bound} h_{t-1}^{byte} + \beta_{bound})$$

The continuous macro-state $m_t$ transitions dynamically as a function of the boundary probability $b_t$:

$$m_t = (1 - b_t) \odot m_{t-1} + b_t \odot \tanh(W_m \tilde{h}_t^{byte} + U_m m_{t-1} + \beta_m)$$

When $b_t \to 0$, the macro state persists unchanged ($m_t \approx m_{t-1}$); when $b_t \to 1$ (indicating a word or morpheme boundary), the macro state undergoes an active semantic update.

### 2.2. Differentiable Top-1 Adaptive Routing (PFAdaptiveCompute)
Given joint state features $z_t = [x_t; m_t] \in \mathbb{R}^{d_{byte} + d_{macro}}$, the router produces expert logits:

$$r_t = W_{router} z_t + \beta_{router} \in \mathbb{R}^K$$
$$P_t = \text{softmax}(r_t)$$
$$k^* = \arg\max_{k \in \{1, \dots, K\}} r_{t,k}$$

To guarantee load balancing across all $K$ experts and avoid degenerate routing collapse during training, an auxiliary load-balancing loss $\mathcal{L}_{aux}$ is added to the objective:

$$\mathcal{L}_{aux} = \alpha_{aux} \cdot K \sum_{k=1}^K f_k \cdot \bar{P}_k$$

Where $f_k = \frac{1}{T} \sum_{t=1}^T \mathbb{I}(k^* = k)$ is the empirical routing fraction and $\bar{P}_k = \frac{1}{T} \sum_{t=1}^T P_{t,k}$ is the mean soft probability assigned to expert $k$.

### 2.3. Parallel Associative State Scan (PFParallelState)
The routed signal $u_t = E_{k^*}(z_t)$ drives a continuous linear state recurrence:

$$s_t = A_t \odot s_{t-1} + B_t \odot u_t$$

Where decay gate $A_t = \sigma(W_a u_t + \beta_a) \in (0, 1)^{d}$ and input projection $B_t = \tanh(W_b u_t + \beta_b)$.

#### Associative Binary Operator:
For any sequence of affine operators $(A_i, B_i u_i)$, the composition operator $\bullet$ is defined as:

$$(A_j, b_j) \bullet (A_i, b_i) = (A_j \odot A_i, A_j \odot b_i + b_j)$$

Because $\bullet$ satisfies associativity:
$$((A_k, b_k) \bullet (A_j, b_j)) \bullet (A_i, b_i) = (A_k, b_k) \bullet ((A_j, b_j) \bullet (A_i, b_i))$$
The sequence $s_1, s_2, \dots, s_T$ is computed in parallel across the sequence dimension on Apple Metal GPU in $O(\log T)$ time complexity using Blelloch prefix scan.

### 2.4. Selective Persistent Neural Memory (SelectiveMemoryCell)
To prevent catastrophic forgetting across thousands of bytes, the parallel state $s_t$ interacts with the persistent memory vector $M_t$:

$$w_t = \sigma(W_{write} s_t + U_{write} M_{t-1} + \beta_{write}) \in (0, 1)^{d_{mem}}$$
$$\tilde{M}_t = \tanh(W_{cand} s_t + \beta_{cand})$$
$$M_t = (1 - w_t) \odot M_{t-1} + w_t \odot \tilde{M}_t$$

The output projection combines the fast parallel state and the persistent memory:

$$o_t = \text{LayerNorm}([s_t; M_t])$$
$$\hat{y}_t = W_{out} o_t + \beta_{out} \in \mathbb{R}^{264}$$

---

## 3. Proof of Strict Causal Correctness

**Theorem 1 (Causal Isolation).** *For all $t \in [1, T]$, the predicted output distribution $\hat{y}_t$ is strictly conditionally independent of future tokens $v_{t+1}, \dots, v_T$ given $v_1, \dots, v_t$.*

*Proof.*  
1. Byte embedding $x_t$ depends solely on token $v_t$.
2. In the representation layer, $b_t$ and $m_t$ depend only on $x_t$, $h_{t-1}^{byte}$, and $m_{t-1}$. By induction, $m_t = \phi(v_1, \dots, v_t)$.
3. The router inputs $z_t = [x_t; m_t]$ contain no terms with index $> t$.
4. The associative scan operator $(A_t, b_t)$ aggregates elements strictly over the prefix indices $1, \dots, t$. The causal upper triangle in sequence interactions is strictly zero.
5. In the memory update, $w_t$ and $\tilde{M}_t$ depend on $s_t$ and $M_{t-1}$.
6. Therefore, $\frac{\partial \hat{y}_t}{\partial v_{t+k}} = 0$ for all $k \ge 1$. Future-byte leakage is impossible. $\blacksquare$

---

## 4. Parameter and Computational Complexity

- **Total Parameter Count**: $1,150,581$ parameters.
- **Active Parameters per Event**: $696,981$ parameters.
- **Dynamic Sparsity**: $1.0 - \frac{696,981}{1,150,581} = 39.42\%$.
- **Inference Complexity per Event**: $O(d_{byte} d_{macro} + d_{macro} + d_{expert} + d_{mem}) \approx O(d)$, independent of context length $T$ (constant $O(1)$ state update memory and time).
