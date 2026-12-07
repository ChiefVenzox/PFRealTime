# Conditional Information Learning & Question-Conditioning Analysis

**Source Implementation:** `PFConditionalInformationEvaluator` (`Sources/PFTraining/PFPhase27SemanticAndReasoningBenchmarks.swift`)

---

## 1. Information-Theoretic Metric Definitions (Section 11)

To test whether `PFUnifiedNeuralArchitectureV2-10M` reduces response uncertainty using the actual question content rather than generating unconditioned fluent prose, `PFConditionalInformationEvaluator` evaluates **7 strictly controlled context conditions** across `12` unseen bilingual items (`6` EN + `6` TR):

$$\mathrm{IG}_{\text{cond}}(Q \to A) = \mathrm{NLL}(A \mid Q_{\text{ablation}}) - \mathrm{NLL}(A \mid Q_{\text{correct}})$$

Positive $\mathrm{IG}_{\text{cond}}$ (in nats/byte) proves that replacing $Q_{\text{correct}}$ with $Q_{\text{ablation}}$ increases surprise on the true answer $A$. In addition, we measure first-response-token Jensen-Shannon Divergence $\mathrm{JSD}(P(y_1 \mid Q_{\text{correct}}) \,\|\, P(y_1 \mid Q_{\text{ablation}}))$, 4-way candidate Rank-1 accuracy ($A_{\text{true}}$ vs 3 fluent distractors), and hidden-state cosine similarity across paraphrased questions.

---

## 2. Measured 7-Condition Ablation Matrix

| Condition / Metric | `phase26_best_validation` (`Step 109,579`) | `phase26_latest` (`Step 176,382`) | `phase27_best_combined_validation` | `phase27_supervised_learnability` |
|---|---:|---:|---:|---:|
| **`correct_question` Mean Response NLL** | `1.9495` | `1.9740` | **`1.7479`** | **`1.1250`** |
| **`empty_question` NLL (`IG` nats)** | `2.1469` (`+0.1973`) | `2.1749` (`+0.2009`) | `1.8778` (`+0.1299`) | `1.7517` (**`+0.6267`**) |
| **`random_question` NLL (`IG` nats)** | `2.2259` (`+0.2764`) | `2.3254` (`+0.3514`) | `1.9604` (`+0.2126`) | `2.0320` (**`+0.9070`**) |
| **`unrelated_question` NLL (`IG` nats)** | `2.0591` (`+0.1096`) | `2.0440` (`+0.0700`) | `1.8209` (`+0.0730`) | `1.5771` (**`+0.4521`**) |
| **`contradictory_question` NLL (`IG` nats)** | `1.9613` (`+0.0118`) | `1.9805` (`+0.0065`) | `1.7562` (`+0.0084`) | `1.1945` (**`+0.0695`**) |
| **`shuffled_question_bytes` NLL (`IG` nats)** | `1.9454` (`-0.0041`) | `1.9674` (`-0.0066`) | `1.7416` (`-0.0063`) | `1.2455` (**`+0.1205`**) |
| **`paraphrased_question` NLL (`IG` nats)** | `1.9420` (`-0.0075`) | `1.9855` (`+0.0115`) | `1.7490` (`+0.0011`) | `1.1921` (`+0.0671`) |
| **First-Token JSD (`correct` vs `empty`)** | `0.0853` nats | `0.0827` nats | `0.0600` nats | **`0.5730` nats** |
| **4-Way Candidate Answer Rank-1 Accuracy** | `25.00%` | **`33.33%`** | **`33.33%`** | **`50.00%`** |
| **Paraphrase Representation Cosine** | `0.9904` | `0.9787` | `0.9864` | `0.5341` |
| **Greedy Unseen Exact Match** | `0.00%` | `0.00%` | `0.00%` | **`25.00%`** |

---

## 3. Key Scientific Conclusions

1. **Order-Sensitivity Diagnostic (`shuffled_question_bytes`)**: Both Phase 26 checkpoints and the briefly consolidated `phase27_best_combined_validation` checkpoint exhibit near-zero difference between `correct_question` and `shuffled_question_bytes` (`IG ≈ -0.006` nats). This proves quantitatively that `PFAdaptiveMemoryV6`'s unigram/bag-of-bytes slow states (`sSlow`, `sUltra`) capture *lexical bag-of-bytes overlap* between question and answer (`+0.13` to `+0.20` nats over `empty_question`), while largely losing fine-grained word-order structure until intensive supervised Q&A training (`phase27_supervised_learnability`, where `shuffled_question_bytes` degrades NLL by **`+0.1205` nats** and first-token JSD jumps **`9.5x` to `0.5730` nats**).
2. **Paraphrase Invariance**: `phase27_best_combined_validation` maintains nearly identical NLL on `paraphrased_question` (`1.7490` vs `1.7479`, difference `0.0011` nats) while lowering overall conditional response NLL by **`-0.2261` nats** compared to `phase26_latest`.
