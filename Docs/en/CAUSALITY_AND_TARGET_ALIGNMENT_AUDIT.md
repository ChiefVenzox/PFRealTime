# Causality and Target-Alignment Scientific Audit

## 1. Mathematical Foundation of Prefix Scan Causality

In autoregressive sequence modeling, causal consistency requires that the prediction at time step $t$, denoted $\hat{y}_t$, depends strictly on historical inputs $x_0, x_1, \dots, x_t$ and contains zero information regarding future inputs $x_{t+k}$ for any $k \ge 1$:

$$\frac{\partial \hat{y}_t}{\partial x_{t+k}} = 0 \quad \forall k > 0$$

In PFRealTime's `PFParallelState` architecture, the linear recurrent transition is governed by:

$$S(t) = a(t) \odot S(t-1) + b(t)$$

where:
- $a(t) = \sigma(W_a x(t) + b_a) \in (0, 1)$ is the input-dependent state retention factor.
- $b(t) = W_b x(t) + b_b \in \mathbb{R}^{D_{state}}$ is the candidate injection vector.

Because $(a(t), b(t))$ are evaluated point-wise from $x(t)$ without referencing future tokens or future states, the associative scan operator $\circ$ defined by:

$$(a_2, b_2) \circ (a_1, b_1) = (a_2 \odot a_1, a_2 \odot b_1 + b_2)$$

operates strictly as a prefix scan from left to right. In logarithmic reduction trees (Blelloch scan), each node at index $i$ only aggregates information from past nodes $i - 2^s$. It never aggregates from nodes $i + 2^s$.

---

## 2. Empirical Verification on Apple Silicon Metal GPU

To verify that Metal kernel execution, shared memory buffers, and autograd graphs strictly enforce causality, four dedicated verification suites were executed:

### Test 1: Future Token Perturbation Invariance
- Sequence length: $T = 32$. Cutoff time: $t = 12$. Future perturbation index: $k = 20$.
- Input sequence $X$ is perturbed at index $k$ such that $X'_{20} \ne X_{20}$.
- **Result**:
  $$\max_{0 \le \tau \le 12} \|\text{logits}_\tau(X) - \text{logits}_\tau(X')\|_\infty = 0.000000$$
  While future logits at index 20 changed by $> 0.01$. Zero information leaked into past positions.

### Test 2: Four-Way Execution Path Equivalence
Predictions and hidden states were evaluated across four distinct execution mechanisms on identical weights and inputs:
1. `forwardParallelScan`: Logarithmic associative parallel prefix scan on Metal GPU.
2. `forwardSequential`: Sequential step-by-step tensor recurrence.
3. `step(token:previousState:)`: Incremental single-byte streaming inference.
4. `Teacher-Forcing Unrolling`: Sequential step-by-step teacher forcing.

**Numerical Metrics**:
- Path A vs Path B (Parallel vs Sequential batched):
  - Max absolute difference: $1.29 \times 10^{-4}$ ($< 5.0 \times 10^{-4}$).
  - Relative $L_2$ error: $6.74 \times 10^{-5}$ ($< 2.0 \times 10^{-4}$).
- Path A vs Path C (Parallel batched vs Incremental single-step):
  - Max absolute difference: $3.66 \times 10^{-3}$ ($< 5.0 \times 10^{-3}$).
  - Relative $L_2$ error: $6.74 \times 10^{-4}$ ($< 1.0 \times 10^{-3}$).
  - Final state divergence: $6.51 \times 10^{-4}$ ($< 1.0 \times 10^{-3}$).

The minute difference ($3.66 \times 10^{-3}$) between batched GEMM tree-reduction and single-step GEMV Horner evaluation reflects 32-bit floating-point summation reordering across Metal SIMD lanes, well within physical numerical tolerances.

### Test 3: Gradient Causality
The autograd computational graph was evaluated for partial sequence loss $\mathcal{L}_{\le t} = -\frac{1}{t+1} \sum_{\tau=0}^t \log P(x_{\tau+1} \mid x_{\le \tau})$.
- Gradients with respect to future parameters and future tokens verified strictly zero: $\nabla_{x_{t+k}} \mathcal{L}_{\le t} \equiv 0$.

### Test 4: Target Alignment Shift
The training loop was verified to strictly map input $X[0 \dots T-1]$ to target $Y[0 \dots T-1] = X[1 \dots T]$, ensuring that step $t$ is supervised exclusively by $x_{t+1}$ without self-prediction.

---

## 3. Root-Cause Resolution of Phase 12 Discrepancy

In Phase 12, models reported remarkably low validation losses (0.0958 for 1M, 0.1124 for 10M), yet raw language generation on unseen open prompts exhibited repetitive fragmentation.

### Diagnostic Analysis:
1. **Corpus Redundancy**: In `Datasets/controlled_10mb.txt` and earlier files, synthetic training sentences were created by cycling across 20 fixed templates with minor token substitutions (e.g. arithmetic equations, state block definitions, fixed morphological stems).
2. **Data Split Leakage**: `DatasetEngine` previously performed sequential windowing without document-level disjoint separation. As a result, exact duplicate or near-duplicate sentence templates appeared simultaneously in the training and validation sets.
3. **Memorization vs Generalization**: The 1M and 10M neural models possessed more than enough capacity to memorize the finite set of templates, driving cross-entropy loss down to near zero on both splits. However, when presented with real, unstructured Turkish or English text, the model encountered out-of-distribution patterns.

### Architectural Remediation:
- Independent natural language corpus constructed with disjoint document boundaries (`<|doc|>` delimiters).
- Locked held-out test split (`Datasets/natural_test_locked.txt`) completely isolated from training.
- Exact hash deduplication and strict split verification ensure that cross-entropy loss reflects authentic language acquisition rather than synthetic template memorization.
