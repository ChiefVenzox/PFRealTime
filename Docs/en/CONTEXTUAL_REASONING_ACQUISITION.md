# Contextual Reasoning Acquisition: Selective-Erasure vs Delta-Rule Memory

**Source Implementation:** `PFPhase27ReasoningAcquisitionEngine` (`Sources/PFTraining/PFPhase27SemanticAndReasoningBenchmarks.swift`)  
**Experimental Delta Checkpoint:** `Checkpoints/phase27_delta_memory_experimental/latest`

---

## 1. Experimental Protocol & Strict Train/Test Disjointness (Section 15)

Phase 26 evaluated zero-shot contextual reasoning on `PFUnifiedNeuralArchitectureV2-10M` and measured `0/40` (`0.0%`) exact match because the pretraining corpus contained prose and open-ended conversations rather than structured relational episodes.

In Phase 27, we constructed procedural training episodes (`56` per task) and **48 strictly unseen held-out test trials (`6` per task across all `8` tasks, `0%` prompt overlap verified by `testEmptyQuestionAblationAndReasoningDisjoint48Trials`)**, initialized two matched-parameter `10.13M` models from `Checkpoints/phase26_production_10m/latest`, and trained both under identical optimization settings (`440` steps, `batchSize = 8`, `baseLR = 2.2e-4`, `39.78s` combined wall time):

1. **Standard Production Architecture (`PFUnifiedNeuralArchitectureV2-10M`)**: `10,130,329` parameters (`PFAdaptiveMemoryV6` single-byte `k,v,q` + row-broadcast selective erasure).
2. **Isolated Delta-Rule Experimental Architecture (`PFUnifiedNeuralArchitectureV2_DeltaExperimental`)**: `10,130,201` parameters (`PFDeltaRuleRelationalMemory` multi-byte context-conditioned L2-normalized `k,q` + error-correcting $I - \beta_t k_t k_t^\top$ update).

---

## 2. Per-Task Unseen Held-Out Results (`48` Trials)

| Task (`6` Unseen Trials Each) | Phase 26 Pretrained (`Acc` / `NLL`) | Phase 27 Selective-Erasure `V6` (`Acc` / `NLL` / `MeanProb`) | **Phase 27 Delta-Rule Memory (`Acc` / `NLL` / `MeanProb`)** | Operator Winner |
|---|---:|---:|---:|---|
| `1_associative_recall` | `0.0%` (`7.731`) | **`100.0%`** (`0.0235` / `0.977`) | **`100.0%`** (`0.0305` / `0.970`) | Tie (`6/6` each) |
| **`2_multiple_kv` (`3` pairs)** | `0.0%` (`6.529`) | `16.7%` (`0.5038` / `0.604`) | **`33.3%`** (`0.5463` / `0.579`) | **Delta-Rule (`+16.6%`)** |
| **`3_delayed_retrieval`** | `0.0%` (`6.024`) | `16.7%` (`0.4412` / `0.643`) | **`66.7%`** (`0.1446` / `0.865`) | **Delta-Rule (`+50.0%`, `3.05x` lower NLL)** |
| `4_symbolic_substitution` | `0.0%` (`6.270`) | **`100.0%`** (`0.0699` / `0.933`) | **`100.0%`** (`0.0514` / `0.950`) | **Delta-Rule (`26%` lower NLL)** |
| `5_simple_arithmetic` (disjoint pairs) | `0.0%` (`9.141`) | `16.7%` (`1.0329` / `0.356`) | `16.7%` (`1.1548` / `0.315`) | Tie (`1/6` each; limited generalization) |
| **`6_logical_implication`** | `0.0%` (`8.279`) | `50.0%` (`0.3709` / `0.690`) | **`83.3%`** (`0.1217` / `0.885`) | **Delta-Rule (`+33.3%`, `3.05x` lower NLL)** |
| **`7_compositional_rules` (`SWAP`)** | `0.0%` (`5.270`) | `0.0%` (`0.4537` / `0.635`) | **`16.7%`** (`0.5101` / `0.600`) | **Delta-Rule (`+16.7%`)** |
| `8_distractor_resistance` | `0.0%` (`6.676`) | `33.3%` (`0.3856` / `0.680`) | `33.3%` (`0.3760` / `0.687`) | Tie (`2/6` each, lower NLL on Delta) |
| **OVERALL (`48` Unseen Trials)** | **`0 / 48` (`0.00%`)** | **`20 / 48` (`41.67%`)** `[28.8%, 55.7%]` | **`27 / 48` (`56.25%`)** `[42.3%, 69.3%]` | **Delta-Rule (`+14.58%` absolute)** |

---

## 3. Context-Length Sensitivity Across Intervening Filler

| Intervening Filler Distance | Selective-Erasure `V6` Exact Match | **Delta-Rule Memory Exact Match** |
|---|---:|---:|
| **`16` Bytes Filler** | `25.0%` (`2/8`) | **`75.0%` (`6/8`)** |
| **`64` Bytes Filler** | `37.5%` (`3/8`) | **`50.0%` (`4/8`)** |
| **`192` Bytes Filler** *(out-of-distribution beyond training length)* | `25.0%` (`2/8`) | `12.5%` (`1/8`) |

### Scientific Takeaways
1. **Breaking the `0.0%` Barrier**: Supervised episode training lifts unseen exact match from `0.0%` to **`56.25%`** (`27/48`) in under `20` seconds of GPU training on `PFUnifiedNeuralArchitectureV2_DeltaExperimental`.
2. **Where Delta-Rule Excels**: Multi-byte context-conditioned L2-normalized keys/queries and orthogonal Householder erasure yield dramatic gains on **delayed retrieval (`16.7% → 66.7%`)**, **logical implication (`50.0% → 83.3%`)**, and **multi-pair key-value lookup (`16.7% → 33.3%`)**.
3. **Remaining Reasoning Limitations**: Unseen 2-digit arithmetic sums (`16.7%`), multi-token compositional `SWAP` (`16.7%`), and out-of-distribution `192`-byte filler horizons (`12.5%–25.0%`) remain unsolved at `440` steps, requiring curriculum-horizon training up to `256–512` bytes.
