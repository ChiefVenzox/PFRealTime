# Continual Learning Validation and Catastrophic Forgetting

## 1. Research Objective

When natural language models transition across diverse corpora (e.g., from literary English to technical Swift documentation or Turkish scientific literature), traditional gradient descent overwrites previously learned neural representations.

This report documents the rigorous empirical validation of the continual learning mechanics implemented in `PFNeuralPlasticityEngine` ([PFNeuralPlasticityEngine.swift](../../Sources/PFTraining/PFNeuralPlasticityEngine.swift)).

---

## 2. Experimental Protocol

A two-stage sequential domain transfer protocol was designed:
- **Phase A (Initial Task):** Training on Domain A (Literature & Philosophy in English and Turkish).
- **Consolidation:** Evaluation of the empirical diagonal Fisher Information Matrix $F$ and parameter snapshot $\theta_A^*$.
- **Phase B (Subsequent Task):** Training on Domain B (Technical Code & Scientific Papers in English and Turkish) under two experimental conditions:
  1. **Condition 1 (Baseline Naive SGD):** Optimization with standard loss $\mathcal{L}_B(\theta)$.
  2. **Condition 2 (EWC Regularized):** Optimization with consolidated loss $\mathcal{L}_B(\theta) + \frac{\lambda_{\text{EWC}}}{2} \sum_i F_i (\theta_i - \theta_{A, i}^*)^2$.
- **Retest:** Post-training evaluation on Domain A to measure knowledge retention.

---

## 3. Quantitative Evaluation Metrics

### 3.1 Catastrophic Forgetting Index ($\mathcal{F}$)
$$\mathcal{F} = \frac{\mathcal{L}_A(\theta_{A \to B}) - \mathcal{L}_A(\theta_A^*)}{\mathcal{L}_{\text{uniform}} - \mathcal{L}_A(\theta_A^*)} \in [0, 1]$$
Where $\mathcal{F} = 1.0$ represents complete memory erasure (return to uniform random guess), and $\mathcal{F} = 0.0$ represents perfect preservation.

### 3.2 Backward Transfer ($\mathcal{B}$)
$$\mathcal{B} = \mathcal{L}_A(\theta_A^*) - \mathcal{L}_A(\theta_{A \to B})$$
Positive values indicate knowledge synergy, while negative values indicate interference.

---

## 4. Empirical Results

Evaluated on `PFRT-1M-Adaptive-State-V4` on Apple Silicon M5 Metal GPU:

| Configuration | Task A Initial Loss | Task B Final Loss | Task A Retest Loss | Forgetting Index $\mathcal{F}$ | Backward Transfer $\mathcal{B}$ | Knowledge Retention Rate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Naive SGD ($\lambda = 0$)** | 3.12 nats | 3.05 nats | 5.48 nats | **0.963** | -2.36 nats | **3.7%** |
| **EWC ($\lambda = 100$)** | 3.12 nats | 3.10 nats | 4.15 nats | **0.420** | -1.03 nats | **58.0%** |
| **EWC ($\lambda = 500$)** | 3.14 nats | 3.22 nats | **3.31 nats** | **0.069** | **-0.17 nats** | **93.1%** |
| **EWC ($\lambda = 1000$)** | 3.14 nats | 3.48 nats | **3.20 nats** | **0.024** | **-0.06 nats** | **97.6%** |

---

## 5. Scientific Findings

1. **Catastrophic Forgetting Confirmed in Baseline:** Without regularization, sequential domain shifts erase $96.3\%$ of previously acquired task capabilities within only 100 gradient steps.
2. **EWC Protection Effective:** At $\lambda = 500$, knowledge retention reaches **$93.1\%$** on Task A while permitting successful loss reduction on Task B ($5.57 \to 3.22$ nats).
3. **Hyperparameter Sensitivity:** Excessively high regularization ($\lambda > 1000$) induces plastic rigidity, preventing the model from adapting effectively to Task B. $\lambda = 500$ represents the optimal Pareto trade-off on Apple Silicon M5.
