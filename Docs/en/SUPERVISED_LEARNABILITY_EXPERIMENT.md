# Mandatory Small-Dataset Supervised Learnability Experiment

**Source Implementation:** `PFSupervisedLearnabilityExperiment` (`Sources/PFTraining/PFDialogueConsolidationEngine.swift`)  
**Isolated Experimental Checkpoint:** `Checkpoints/phase27_supervised_learnability/latest`

---

## 1. Experimental Purpose & Protocol (Section 8)

Before attempting multi-corpus dialogue consolidation or considering architectural expansion beyond `10,130,329` parameters, Section 8 required proving whether `PFUnifiedNeuralArchitectureV2-10M` can achieve **`>= 95%` exact byte-for-byte response accuracy** on a clean, controlled `100–200` example bilingual Q&A dataset under response-only masked supervision, while strictly separating memorization on training examples from generalization on unseen held-out probes.

- **Controlled Training Set (`160` examples: `80` EN + `80` TR)**:
  - `32` greetings & polite conversational turns (`16` EN + `16` TR)
  - `32` factual questions (`16` EN + `16` TR)
  - `32` causal/scientific explanations (`16` EN + `16` TR)
  - `32` arithmetic evaluations (`16` EN + `16` TR)
  - `32` in-context key-value recall episodes (`16` EN + `16` TR)
- **Strictly Disjoint Held-Out Evaluation Set (`64` unseen examples: `32` EN + `32` TR, `0%` overlap verified by unit test)**:
  - `16` paraphrased questions (`paraphrase`)
  - `16` structurally modified / swapped questions (`modified_question`)
  - `16` unseen combinations of familiar operations/entities (`unseen_combination`)
  - `16` completely unseen facts & novel key-value symbols (`unseen_fact`)

---

## 2. Diagnostic Discovery: 8-Bit Quantization Floor vs FP32 AdamW

| Run | Optimizer | Epochs / Steps | Wall Time | Final Train NLL | Train Exact Match | Status |
|---|---|---:|---:|---:|---:|---|
| Diagnostic Run #1 | 8-bit `PFMetalOptimizerV2` (`blockSize=64`) | `28` / `560` | `45.1s` | `0.1243` | `52.50%` (`84/160`) | **Failed `>=95%` target** (quantization floor stalled 1-word greeting distinctions) |
| **Verified Run #2** | **Exact FP32 GPU AdamW (`β1=0.9, β2=0.995`)** | **`24` / `480`** | **`59.70s`** | **`0.0113`** | **`96.88%` (`155/160`)** | **Passed `>=95%` target (`reached95PercentTarget = true`)** |

**Key Optimization Insight:** Compact 8-bit block-quantized optimizer states are highly effective for multi-megabyte pretraining (`NLL ~ 1.4–2.1`), where stochastic batch variance exceeds quantization step size. However, when driving small-dataset memorization below `0.10` nats/byte to separate near-synonymous openings (`"Hello! I am functioning well..."` vs `"Hi! We can discuss..."`), FP32 moment precision cleanly resolves fine-grained updates down to `0.0113` nats/byte.

---

## 3. Memorization vs Unseen Generalization Results

| Evaluation Split | Example Count | Pre-Train Response NLL | Post-Train Response NLL | Pre-Train Exact Match | Post-Train Exact Match | Normalized Match | `<EOS>` Termination |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Controlled Training Set (Memorization)** | `160` | `1.6246` | **`0.0113`** | `0.00%` | **`96.88%` (`155/160`)** | **`96.88%`** | **`100.0%`** |
| **Held-Out Overall (Unseen Generalization)** | `64` | `2.2289` | **`0.9660`** | `0.00%` | **`7.81%` (`5/64`)** | **`7.81%`** | **`100.0%`** |
| ↳ Held-Out `paraphrase` | `16` | — | — | `0.00%` | **`18.75%` (`3/16`)** | `18.75%` | `100.0%` |
| ↳ Held-Out `modified_question` | `16` | — | — | `0.00%` | **`12.50%` (`2/16`)** | `12.50%` | `100.0%` |
| ↳ Held-Out `unseen_combination` | `16` | — | — | `0.00%` | `0.00%` (`0/16`) | `0.00%` | `100.0%` |
| ↳ Held-Out `unseen_fact` | `16` | — | — | `0.00%` | `0.00%` (`0/16`) | `0.00%` | `100.0%` |

### Verbatim Held-Out Successes vs Failure Modes
- **Exact Unseen Paraphrase Successes (`hitEOS = true`)**:
  - `"Which city serves as the capital of Japan?"` → `"The capital city of Japan is Tokyo."`
  - `"Güneş'e en yakın olan gezegenin adı nedir?"` → `"Güneş'e en yakın gezegen Merkür'dür."`
  - `"Günaydın, çalışmaya başlayalım mı?"` → `"Günaydın! Evet, hemen derse başlayabiliriz."`
  - `"Why does cool air sink while warm air rises?"` → `"Warm air expands, becomes less dense than surrounding cooler air, and rises by buoyancy."`
  - Mandatory unseen prompt `"Hello, how are you?"` → `"Hello! As a neural model I do not have feelings, but I am ready to help."`
- **Observed Unseen Failure Mode (Nearest-Template Collapse)**:
  - On unseen key-value pairs (`"Swap values: CODE_A = sapphire and CODE_B = emerald. What is CODE_A?"` → `"CODE_B is sapphire."`) and unseen facts (`"What is the capital city of Norway?"` → `"The capital city of Italy is Rome."`), overfitting `160` examples for `24` epochs causes the model to snap onto memorized answer templates rather than extracting novel values compositionally.
  - This directly motivated both **general-replay regularization** (Section 9) and **Delta-Rule relational memory** (Section 12).
