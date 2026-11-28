# PFRealTime — Multi-Timescale Recurrent State Mathematics

## 1. Formulation of Multi-Timescale Linear Recurrence

Standard linear state-space models and recurrent neural architectures update a hidden state vector $S_t \in \mathbb{R}^D$ according to:
$$S_t = \Lambda_t \odot S_{t-1} + (1 - \Lambda_t) \odot (W_B x_t)$$
where $\Lambda_t \in (0, 1)^D$ is an element-wise retention gate vector, $x_t \in \mathbb{R}^E$ is the input representation at step $t$, and $W_B \in \mathbb{R}^{D \times E}$ is the input projection matrix.

In [PFAdaptiveStateV2.swift](../../Sources/PFNeural/PFAdaptiveStateV2.swift), the state is partitioned into three distinct temporal bands:
$$S_t = \begin{bmatrix} S_t^{(\text{fast})} \\ S_t^{(\text{mid})} \\ S_t^{(\text{slow})} \end{bmatrix}, \quad D = D_{\text{fast}} + D_{\text{mid}} + D_{\text{slow}}$$

---

## 2. Mathematical Derivation of Retention Gate Half-Life

For a constant retention scalar $\lambda \in (0, 1)$, recursive application over $t$ steps yields:
$$S_t = \lambda^t S_0$$
The retention half-life $t_{1/2}$ is defined as the number of time steps (or bytes) required for the influence of an initial state $S_0$ to decay to exactly half its magnitude ($S_{t_{1/2}} = 0.5 S_0$):
$$\lambda^{t_{1/2}} = 0.5$$
Taking the natural logarithm of both sides:
$$t_{1/2} \cdot \ln(\lambda) = \ln(0.5) = -\ln(2)$$
Solving for $t_{1/2}$:
$$t_{1/2} = \frac{\ln(0.5)}{\ln(\lambda)} = \frac{-\ln(2)}{\ln(\lambda)}$$

### Continuous Softplus Parameterization
In `PFAdaptiveStateV2`, the retention decay is parameterized through an unconstrained logit $r(t) \in \mathbb{R}$:
$$a(t) = \exp(-\text{softplus}(r(t))) = \exp\left(-\ln(1 + e^{r(t)})\right) = \frac{1}{1 + e^{r(t)}} = \sigma(-r(t))$$
Taking the logarithm:
$$\ln(a(t)) = -\text{softplus}(r(t))$$
Substituting into the half-life equation:
$$t_{1/2} = \frac{-\ln(2)}{-\text{softplus}(r(t))} = \frac{\ln(2)}{\text{softplus}(r(t))}$$

---

## 3. Calibrated Temporal Bands & Empirical Roles

The base logits $r$ in `PFAdaptiveStateV2` are initialized to establish distinct temporal decay horizons:

| Temporal Band | Dimension ($D_k$) | Initial Logit ($r_k$) | $\text{softplus}(r_k)$ | Retention $a_k$ | Half-Life ($t_{1/2}$) | Architectural Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fast Band** | 170 | $+1.0$ | $1.313$ | $0.269$ | **0.53 bytes** | Sub-byte transition filtering |
| **Mid Band** | 170 | $-0.9$ | $0.354$ | $0.702$ | **1.96 bytes** | Morphemic & local word context |
| **Slow Band** | 172 | $-3.5$ | $0.030$ | $0.970$ | **23.0 bytes** | Clause & sentence-level persistence |

---

## 4. Feedforward Cross-Timescale Coupling

Unlike uncoupled parallel states, `PFAdaptiveStateV2` implements unidirectional feedforward information flow:
$$\tilde{x}_t^{(\text{mid})} = x_t + W_{\text{fast}\to\text{mid}} S_t^{(\text{fast})}$$
$$\tilde{x}_t^{(\text{slow})} = x_t + W_{\text{mid}\to\text{slow}} S_t^{(\text{mid})}$$

This guarantees that rapid local transitions inform mid-level grammatical groupings, which in turn condition long-term discourse representations without introducing cyclic recurrent dependencies that would break parallel prefix scan formulation.

---

## 5. Inductive Bias vs Cognitive Claims Disclosure

Scientific precision requires careful attribution:
- The multi-timescale recurrence mathematically imposes distinct frequency filters on the temporal sequence.
- Assigning names such as "sub-word", "morpheme", or "syntax" reflects the **inductive engineering hypothesis** behind the choice of half-lives.
- This design provides architectural inductive bias that speeds up learning, but does not constitute proof of emergent modular cognitive specialization.
