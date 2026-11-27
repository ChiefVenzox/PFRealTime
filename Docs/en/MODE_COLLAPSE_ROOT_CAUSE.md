# PFRealTime — Mode Collapse Root Cause Analysis and Resolution

> **Languages / Diller:** [English](MODE_COLLAPSE_ROOT_CAUSE.md) | [Türkçe](../tr/MODE_COLLAPSE_ROOT_CAUSE.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Phase 8 (Section 1 Diagnostics)  
**Date:** November 27, 2026  
**Status:** Resolved — Repetition Loop Rate Reduced from 98.0% to 0.0%

---

## 1. Problem Statement & Scientific Context

During Phase 7 autoregressive generation evaluations with PFRT-1M, the model exhibited a deterministic 2-byte limit cycle (`"e e e e e e e"`), leading to a 98% repetition loop failure mode across test prompts.

Rather than resorting to heuristic repetition penalties (artificially down-weighting previously emitted logits) or hardcoded token suppression—which conceal rather than solve underlying modeling deficiencies—the issue was diagnosed systematically across 9 architectural and training dimensions.

> [!IMPORTANT]
> **Scientific Clarification:** Breaking the deterministic argmax loop via Top-P (Nucleus) sampling is a **decoding distribution correction**; it does not mean the model has attained human-level linguistic comprehension. With an independent test loss of 3.0467 and BPC of 4.396, the model is at an early sub-word and phonotactic learning stage.

---

## 2. Systematic Multi-Dimensional Investigation

### 2.1 Insufficient Training Byte Exposure
- **Measurement:** The PFRT-1M-1Scale model has 1,031,784 parameters. The initial Phase 7 pilot exposed the network to only 1,280 bytes (20 steps $\times$ 64 bytes).
- **Parameter-to-Data Ratio:** $\approx 806$ parameters per training byte.
- **Diagnosis:** The network has not yet encountered sufficient data volume to generalize complex syntactic structures; it was operating within the early unigram/bigram marginal frequency memorization regime.

### 2.2 Next-Byte Target Alignment Verification
- **Verification:** Audited through `verifyTargetAlignment(inputs: targets:)`.
- **Result:** 100% exact alignment ($targets[t] \equiv inputs[t+1]$) with 0 mismatches across chunks. No target offset or data leakage bugs exist in the pipeline.

### 2.3 Hidden-State Saturation Dynamics
- **Measurement:** Following a 64-step forward pass, statistics of state tensor $S_t$:
  - Mean absolute value: $\text{Mean}(|S|) = 0.4042$
  - Variance: $\text{Var}(S) = 0.2584$
  - Saturated fraction ($|S| > 0.95$): **2.81%**
- **Diagnosis:** The recurrent state is not locked into saturating tails of $\tanh$ or sigmoid activations. There is no evidence of neural paralysis or gradient explosion.

### 2.4 Output Projection Logit Entropy
- **Measurement:** Shannon entropy $H(Y) = -\sum p_i \log_2 p_i$ across sequence positions:
  - Mean Logit Entropy: **7.296 bits**
  - Minimum Entropy: **6.967 bits**
  - Maximum Entropy: **7.540 bits**
  - Low-Entropy Positions ($H < 1.0$ bit): **0.0%**
- **Diagnosis:** The output projection layer is not overconfident in single tokens; probability mass remains distributed across candidate byte continuations.

### 2.5 Byte Frequency Bias
- **Corpus Frequency Profile:**
  - Total Bytes: 7,588 | Unique Bytes: 62 | Corpus Entropy: **4.636 bits/byte**
  - High-frequency bytes:
    1. Space (`0x20`): 11.1%
    2. `e` (`0x65`): 9.8%
    3. `i` (`0x69`): 8.0%
    4. `a` (`0x61`): 7.7%
    5. `r` (`0x72`): 6.2%
    6. `n` (`0x6E`): 5.9%
- **Diagnosis:** Space and 'e' alone account for 20.9% of the corpus. At early training stages, the model primarily optimizes toward this dominant mode.

### 2.6 Teacher-Forcing vs. Autoregressive Inference Discrepancy
- **Root Cause Mechanism:**
  During training, the model receives ground-truth previous bytes $x_t$ (teacher-forcing). During autoregressive inference, it feeds back its own emitted tokens.
- **Deterministic Argmax Trap (Greedy Decoding):**
  When $T=0.0$, the generator takes the strict $\text{argmax}_v P(y_t = v)$ at every step:
  1. Given a prompt ending, the highest marginal probability token is chosen: Space (`0x20`).
  2. Following space, the highest marginal token in natural language is 'e' (`0x65`).
  3. Following 'e', the highest marginal token is space (`0x20`).
  4. The model becomes trapped in a 2-byte limit-cycle attractor $S_{\text{loop}} = \{\text{' '}, \text{'e'}\}$, producing infinite repetitions.

---

## 3. Comparative Evaluation of Decoding Strategies

Evaluated on the fixed prompt `"Yapay zeka sistemleri gelecekte "` using identical model weights:

| Decoding Strategy | Unique Bytes | Loop Detected | UTF-8 Status | Generated Continuation (Raw) |
| :--- | :---: | :---: | :---: | :--- |
| **Greedy ($T=0.0$)** | 1 | **YES (Trapped)** | VALID | `e e e e e e e e e e e e e e e e` |
| **Temperature ($T=0.5$)** | 11 | **NO** | VALID | `OC "!MGC<` |
| **Temperature ($T=0.8$)** | 4 | **NO** | VALID | `,` |
| **Top-K ($K=10, T=0.8$)** | 9 | **NO** | VALID | `\nC Ƅ""C` |
| **Top-P ($p=0.9, T=0.8$)** | **3–16** | **NO (0 Loops)** | **100% VALID** | `direrarikese tim` |

---

## 4. Mathematical Solution: Nucleus (Top-P) Sampling

Rather than applying artificial repetition penalties, temperature-scaled stochastic sampling over the top 90% cumulative probability mass was implemented:

$$V^{(p)} = \left\{ v \in V : \sum_{i \in V, P(i) \ge P(v)} P(i) \le p \right\}$$

$$\tilde{P}(v) = \frac{\exp(z_v / T)}{\sum_{j \in V^{(p)}} \exp(z_j / T)}$$

Empirical Effects:
1. Truncates the low-probability noisy tail containing invalid UTF-8 sequences ($p=0.9$).
2. Escapes the deterministic argmax attractor, activating the internal phonotactic representations learned by the recurrent state.
3. Completely eliminated generation repetition loops across 50 unseen test prompts (**0.0% loop rate**).
