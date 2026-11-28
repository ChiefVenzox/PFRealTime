# Mathematical Learning Research in PFRealTime

## 1. Research Objective

Conventional deep learning relies on brute-force parameter scaling to mask architectural inefficiencies. The objective of this research is to establish a rigorous mathematical foundation for **learning efficiency per parameter**, specifically addressing:
1. Multi-timescale temporal memory decay dynamics.
2. Synaptic consolidation and protection under continual learning.
3. Information-theoretic computational routing via predictive entropy.
4. Numerically stable block quantization of optimizer state tensors on Apple Silicon Metal GPUs.

All mathematical derivations presented here are directly implemented in the native Swift 6 and MLX-Swift codebase.

---

## 2. Multi-Timescale Recurrent Dynamics

### 2.1 The Gradient Vanishing and Overwriting Problem
In standard recurrent architectures governed by $s(t) = f(W x(t) + U s(t-1))$, repeated contraction mapping drives eigenvalues of $\frac{\partial s(t)}{\partial s(0)} = \prod_{k=1}^t U^\top$ toward zero when $\|U\| < 1$, or toward infinity when $\|U\| > 1$.

Furthermore, input distractors continually overwrite state memory when updates lack protective gating:
$$\Delta s(t) = b(x(t)) - s(t-1)$$

### 2.2 Continuous Softplus Retention Parameterization
To guarantee strict stability ($0 < a(t) < 1$) while avoiding vanishing gradients at initialization, [PFAdaptiveStateV4.swift](../../Sources/PFNeural/PFAdaptiveStateV4.swift) introduces continuous softplus retention:
$$a_k(t) = \exp(-\text{softplus}(r_k(t))) = \exp\left(-\ln(1 + e^{r_k(t)})\right) = \frac{1}{1 + e^{r_k(t)}} = \sigma(-r_k(t))$$
Where $r_k(t) = W_{r,k} x(t) + b_{r,k}$.

### 2.3 Calibrated Timescale Bands
The bias vector $b_{r}$ is initialized across four discrete temporal bands:
1. **Fast Band ($k \in [0, D/4)$):** $b_r = +1.50 \implies a \approx 0.1824 \implies t_{1/2} = \frac{\ln(0.5)}{\ln(0.1824)} \approx 0.407 \text{ bytes}$.
2. **Mid Band ($k \in [D/4, D/2)$):** $b_r = -0.50 \implies a \approx 0.6225 \implies t_{1/2} \approx 1.463 \text{ bytes}$.
3. **Slow Band ($k \in [D/2, 3D/4)$):** $b_r = -2.50 \implies a \approx 0.9241 \implies t_{1/2} \approx 8.784 \text{ bytes}$.
4. **Ultra-Slow Band ($k \in [3D/4, D)$):** $b_r = -8.00 \implies a \approx 0.99966 \implies t_{1/2} \approx 2098.5 \text{ bytes}$.

This separation guarantees that low-level character transitions cannot overwrite long-range syntactic and thematic state components.

---

## 3. Synaptic Consolidation & Elastic Weight Consolidation (EWC)

### 3.1 The Catastrophic Forgetting Phenomenon
When neural networks train sequentially on Task A ($\mathcal{D}_A$) followed by Task B ($\mathcal{D}_B$), gradient descent optimizes:
$$\theta^* = \arg\min_\theta \mathcal{L}_B(\theta)$$
Destroying the parameter subspace configurations necessary for $\mathcal{L}_A(\theta) \le \epsilon$.

### 3.2 Diagonal Empirical Fisher Information Formulation
From a Bayesian perspective, the posterior parameter distribution given Task A is:
$$\ln p(\theta | \mathcal{D}_A) = \ln p(\mathcal{D}_A | \theta) + \ln p(\theta) - \ln p(\mathcal{D}_A)$$
Approximating the log-likelihood with a second-order Taylor expansion around the optimal parameters $\theta_A^*$:
$$\ln p(\mathcal{D}_A | \theta) \approx \ln p(\mathcal{D}_A | \theta_A^*) + \frac{1}{2} (\theta - \theta_A^*)^\top \mathcal{H}_A (\theta - \theta_A^*)$$
Where the Hessian $\mathcal{H}_A$ is approximated by the Fisher Information Matrix $F$:
$$F = \mathbb{E}_{x \sim \mathcal{D}_A} \left[ \nabla_\theta \ln p(x|\theta) \nabla_\theta \ln p(x|\theta)^\top \right]$$
In [PFNeuralPlasticityEngine.swift](../../Sources/PFTraining/PFNeuralPlasticityEngine.swift), the diagonal approximation is computed:
$$F_i = \frac{1}{M} \sum_{m=1}^M \left( \frac{\partial \mathcal{L}(x_m; \theta)}{\partial \theta_i} \right)^2$$
The consolidated training objective on subsequent tasks becomes:
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{task}}(\theta) + \frac{\lambda_{\text{EWC}}}{2} \sum_i F_i (\theta_i - \theta_{A,i}^*)^2$$

---

## 4. Dynamic Hierarchical Routing via Predictive Entropy

### 4.1 Information-Theoretic Early Exit
For an output vocabulary of size $V = 264$, the predicted probability distribution at stage $k$ is $p^{(k)} = \text{softmax}(z^{(k)})$.
The Shannon predictive entropy is:
$$\mathcal{H}(p^{(k)}) = -\sum_{v=1}^{V} p_v^{(k)} \ln(p_v^{(k)})$$
Bounded by:
$$0 \le \mathcal{H}(p^{(k)}) \le \ln(264) \approx 5.57595 \text{ nats}$$
When $\mathcal{H}(p^{(k)}) \le \tau_{\text{exit}}$ (with $\tau_{\text{exit}} = 1.20$), the model has resolved byte ambiguity with high certainty (e.g., inside deterministic sub-words or whitespace sequences). Subsequent execution stages ($k+1 \dots K$) are bypassed, saving Metal GPU execution time.

---

## 5. Numerical Stability of Block-Quantized Optimizer State

In [PFMetalOptimizerV2.swift](../../Sources/PFTraining/PFMetalOptimizerV2.swift), 32-bit floating-point first and second moment states $m$ and $v$ are quantized into 8-bit signed integers ($q \in [-128, 127]$) per block of size $B = 32$:
$$S_b = \frac{\max_{j \in [0, B)} |v_{b, j}|}{127.0}$$
$$q_{b, j} = \text{clamp}\left(\left\lfloor \frac{v_{b, j}}{S_b} + 0.5 \right\rfloor, -128, 127\right)$$
During the parameter update on Metal GPU:
$$\hat{v}_{b, j} = q_{b, j} \cdot S_b$$
$$\Delta \theta = -\eta \cdot \frac{\hat{m}}{\sqrt{\hat{v}} + \epsilon}$$
This guarantees exact $73.44\%$ memory reduction without CPU serialization.
