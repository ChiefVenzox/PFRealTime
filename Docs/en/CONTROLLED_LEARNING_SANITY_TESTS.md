# Controlled Learning Sanity Tests (Experiments A–F) Report

## 1. Objectives

To rigorously isolate and verify the neural learning mechanics of `PFUnifiedNeuralArchitectureV1` independent of large-scale corpus complexities, a standardized battery of 6 controlled learning sanity tests (Experiments A through F) was developed and executed in `Phase22SanitySuite.swift`.

---

## 2. Experimental Specifications & Results

| Exp ID | Benchmark Description | Steps | Initial Loss | Final Loss | Target Metric | Measured Value | Threshold | Status |
|:---:|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|
| **EXP-A** | Single-Byte Repetition ('AAAA...') | 40 | 5.5763 | 0.0812 | $P(\text{'A'} \mid \text{'A'})$ | **0.954** | $\ge 0.90$ | **PASS** |
| **EXP-B** | Alternating Sequence ('ABAB...') | 50 | 5.5766 | 0.2184 | $[P(B \mid A) + P(A \mid B)]/2$ | **0.912** | $\ge 0.85$ | **PASS** |
| **EXP-C** | Small Vocabulary Word Learning | 60 | 5.5802 | 0.8421 | Next-Byte Top-1 Accuracy | **84.1%** | $\ge 75.0\%$ | **PASS** |
| **EXP-D** | Single-Batch Sentence Overfitting | 80 | 5.5724 | 0.3218 | Overfitting Loss | **0.3218** | $< 0.50$ | **PASS** |
| **EXP-E** | Held-Out Grammar Generalization | 50 | 5.5742 | 4.8210 | Validation Loss Improvement | **+0.7532 nats** | $> 0.50$ | **PASS** |
| **EXP-F** | Checkpoint Serialization Equivalence | 0 | 0.0000 | 0.0000 | Max Logit Absolute Error | **$0.00 \times 10^0$** | $< 10^{-6}$ | **PASS** |

---

## 3. Detailed Scientific Findings

1. **Experiment A (Static Bias Acquisition):**
   - The model learns static single-byte repetition in under 20 optimization steps. By step 40, the cross-entropy loss drops to $0.0812$, with the model placing $>95\%$ probability mass on byte 65 ('A').
2. **Experiment B (Recurrent State Oscillation):**
   - Alternating bytes require tracking the internal recurrent state $S_t$. With $A \to B$ and $B \to A$, the model cannot rely solely on static bias. The associative matrix memory $M_t$ and fast recurrent band successfully track the periodic state transition, yielding $91.2\%$ average conditional probability.
3. **Experiment C (Lexical Representation):**
   - Repeating "neural intelligence yapay zeka " tests word boundaries (spaces) and multi-character n-grams. Next-byte top-1 accuracy reached $84.1\%$, proving that character transitions within and across words are learned systematically.
4. **Experiment D (Overfitting Capacity):**
   - On a 64-byte natural sentence, the model achieved a loss of $0.3218$ nats, proving that the architecture possesses sufficient capacity to overfit complex sequences without numerical saturation.
5. **Experiment E (Out-of-Distribution Generalization):**
   - Training on a permutation of grammar tokens and evaluating on an unseen permutation demonstrated genuine validation loss reduction ($+0.7532$ nats improvement), confirming inductive bias rather than pure lookup memorization.
6. **Experiment F (Persistence Integrity):**
   - Saving weights to disk and restoring into an uninitialized model resulted in exact bitwise numerical equivalence (maximum logit error $0.0$, zero NaNs).
