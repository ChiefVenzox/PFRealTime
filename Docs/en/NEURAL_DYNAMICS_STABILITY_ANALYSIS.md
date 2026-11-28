# Neural Dynamics Stability & Mathematical Analysis Report

**Author:** PFRealTime Autonomous Research Core  
**Environment:** Apple Silicon MacBook Pro M5 (10 Cores, 24 GiB Unified Memory, macOS Darwin 25.6.0)  
**Verification Date:** November 28, 2026  
**Artifact Link:** [Docs/en/NEURAL_DYNAMICS_STABILITY_ANALYSIS.md](../../Docs/en/NEURAL_DYNAMICS_STABILITY_ANALYSIS.md)

---

## 1. Mathematical Derivation of Retention Factor & Half-Life

In continuous-time recurrent dynamics, the decay rate is parameterized by retention logits $r \in \mathbb{R}$. To enforce strict contractivity ($a \in (0, 1)$) and avoid numerical underflow, PFRealTime formulates the retention factor as:

$$ a = \exp(-\text{softplus}(r)) = \exp(-\ln(1 + e^r)) = \frac{1}{1 + e^r} $$

The continuous half-life $t_{1/2}$ (in bytes) represents the distance over which an impulse attenuates to half its magnitude ($a^{t_{1/2}} = 0.5$):

$$ t_{1/2} \cdot \ln(a) = \ln(0.5) = -\ln(2) \implies t_{1/2} = \frac{\ln(2)}{-\ln(a)} = \frac{\ln(2)}{\text{softplus}(r)} $$

### Theoretical vs Empirical Band Properties

| Temporal Band | Bias $b_r$ | Softplus $(b_r)$ | Retention $a$ | Half-Life $t_{1/2}$ (Bytes) | Functional Scale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fast Band** | $+1.5000$ | $1.7014$ | $0.1824$ | **$0.4074\text{ B}$** | Sub-byte token / ASCII encoding |
| **Mid Band** | $-0.5000$ | $0.4741$ | $0.6225$ | **$1.4621\text{ B}$** | Character n-grams / morphology |
| **Slow Band** | $-2.5000$ | $0.07889$ | $0.9241$ | **$8.7863\text{ B}$** | Word & phrase level context |
| **Ultra-Slow (Phase 20)** | $-8.0000$ | $0.0003354$ | $0.999665$ | **$2,066.59\text{ B}$** | Document-level narrative retention |
| **Ultra-Slow (Phase 21)** | $-8.3661$ | $0.0002326$ | $0.999767$ | **$2,980.00\text{ B}$** | Exact 3,000-byte context horizon |

---

## 2. Stability of the Residual Highway Projection

A critical architectural audit examined the residual highway formulation in `PFAdaptiveStateV4`:

$$ s_{\text{hwy}} = s(t) + \beta \cdot s(t-1), \quad \beta = 0.1 $$

### Contractivity Proof
If $s_{\text{hwy}}$ were fed back into the recurrent loop, the state transition would be:
$$ s(t+1) = a(t) \cdot s_{\text{hwy}} + (1 - a(t)) \cdot x(t) = a(t) \cdot s(t) + 0.1 \cdot a(t) \cdot s(t-1) + \dots $$
For $a(t) \to 1.0$, the characteristic polynomial $\lambda^2 - \lambda - 0.1 = 0$ yields eigenvalues $\lambda_1 \approx 1.0916 > 1.0$, which induces exponential state divergence ($\lambda^{100} \approx 6,000$).

**Code Audit Result:**
In `Sources/PFNeural/PFAdaptiveStateV4.swift` (lines 346 & 434) and `PFAdaptiveMemoryV5.swift`, $s_{\text{hwy}}$ is strictly an **output projection path**:
$$ y_t = W_{\text{out}} \cdot [h_3(t), s_{\text{hwy}}(t)] $$
while the next recurrent state receives the normalized contraction:
$$ s_{\text{next}} = a_t \odot s_t + (1 - a_t) \odot \tilde{s}_t $$
Because $s_{\text{hwy}}$ is feedforward, the recurrence spectrum is strictly bounded by $\max |a_t| < 1.0$, guaranteeing asymptotic Lyapunov stability.
