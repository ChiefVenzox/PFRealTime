# Supervised Dialogue Consolidation Engine & Optimization Study

**Source Implementation:** `PFDialogueConsolidationEngine` (`Sources/PFTraining/PFDialogueConsolidationEngine.swift`)  
**Saved Checkpoint Family:** `Checkpoints/phase27_dialogue_consolidation/{latest,best_general_validation,best_dialogue_validation,best_combined_validation,historical,graceful_shutdown}`

---

## 1. Engine Architecture & Turn-Boundary Integrity (Sections 9, 16, 19, 20)

`PFDialogueConsolidationEngine` implements supervised response-only conversational learning interleaved with general-language replay from `Datasets/corpus_phase26`:

1. **Complete-Turn `<EOS=257>` Packing**: Unlike Diagnostic Run #1 (where raw prefix slicing cut trailing `<EOS=257>` off multi-hundred-byte turns, holding `<EOS>` termination at `3.8%`), `nextMixedBatch` packs **only complete conversation turns** ending in `<EOS=257>` and right-pads remaining positions with `<PAD=256>` (`lossMask = 0.0`).
2. **50% EN / 50% TR Balanced Dialogue Lanes**: Dialogue lanes alternate deterministically/stochastically between verified concise English (`1,410` trees) and Turkish (`189` trees) conversations, preventing English dominance.
3. **Validation-Only Model Selection (`evaluateValidationMetrics`)**: Never touches `test` splits; combines bilingual general validation NLL (`8,192 B`), response-only dialogue validation NLL, true empty-vs-correct conditional information gain, swapped-question Rank-1 validation accuracy, `<EOS>` rate, and a forgetting penalty `5.0 * max(0, genVal - (baseGen + 0.020))`.

---

## 2. Controlled Learning-Rate, Freezing & Differential Plasticity Study (`80` Steps @ `[4 × 256]`, `50%` Dialogue)

| Configuration | LR | Freeze / Anchor | General Val NLL | Dialogue Resp Val NLL | Val CondIG (nats) | Combined Val Score | Throughput (`pos/s`) |
|---|---:|---|---:|---:|---:|---:|---:|
| `lr_1e-5_full` | `1e-5` | Full update | `1.4566` | `1.5801` | `+0.0545` | `1.2843` | `14,095` |
| `lr_3e-5_full` | `3e-5` | Full update | `1.4320` | `1.5444` | `+0.0516` | `1.2465` | `13,660` |
| `lr_5e-5_full` | `5e-5` | Full update | `1.4296` | `1.5269` | `+0.0513` | `1.2329` | `13,729` |
| **`lr_1e-4_full` (Selected)** | **`1e-4`** | **Full update** | **`1.4064`** | **`1.5053`** | **`+0.0466`** | **`1.2075`** | **`14,942`** |
| `lr_2e-4_full` | `2e-4` | Full update | `1.4079` | `1.4985` | `+0.0472` | `1.2120` | `14,346` |
| `lr_5e-5_selective_freeze` | `5e-5` | Freeze `emb` + `fast/mid` | `1.4360` | `1.5136` | `+0.0490` | `1.2511` | `15,216` |
| `lr_5e-5_anchor_plasticity` | `5e-5` | `λ_anchor = 0.05` | `1.4302` | `1.5208` | `+0.0474` | `1.2445` | `14,386` |

---

## 3. Supervised Dialogue-vs-General Replay Mixture Study (`100` Steps @ `[4 × 256]`)

| Mixture Ratio | Supervised Resp Bytes | Replay Bytes | General Val NLL | Dialogue Resp Val NLL | Val `<EOS>` Rate | Combined Val Score |
|---|---:|---:|---:|---:|---:|---:|
| `0%` Dialogue / `100%` General | `0` | `99,402` | `1.4048` | `1.6056` | `0.0%` | `1.2542` |
| **`30%` Dialogue / `70%` General (Selected)** | **`11,047`** | **`71,877`** | **`1.4003`** | **`1.5288`** | **`62.5%`** | **`1.1879`** |
| `60%` Dialogue / `40%` General | `26,201` | `38,142` | `1.4081` | `1.4915` | `0.0%` | `1.2163` |
| `90%` Dialogue / `10%` General | `41,241` | `8,239` | `1.4427` *(drift)* | `1.4706` | `12.5%` | `1.2213` |

**Finding:** `90%` dialogue / `10%` general replay already degrades General Val NLL by `+0.0424` nats within `100` steps (and in Diagnostic Run #1 caused catastrophic persona overwriting at `650` steps), whereas **`30%` dialogue / `70%` general replay simultaneously improves both General Val NLL (`1.4003`) and Dialogue Val NLL (`1.5288`) while achieving `62.5%` validation `<EOS>` termination**.

---

## 4. Production Consolidation Run & Cold Checkpoint Resumption

- **Selected Run**: `sustained_p27_lr_1e-4_full_mix_30pct_dialogue_70pct_general` (`anchorLambda = 0.03`, `520` steps at `[4 × 384]`, `95.52s`, `798,720` total positions, `113,269` supervised response bytes + `546,160` general replay bytes).
- **Pre → Post Validation Metrics**:
  - General Validation NLL: **`1.4664 → 1.3832`** (`-0.0832` nats)
  - Dialogue Response Validation NLL: **`1.5997 → 1.4756`** (`-0.1241` nats)
- **Saved Checkpoint Bundles (`Checkpoints/phase27_dialogue_consolidation/`)**: `latest`, `best_general_validation`, `best_dialogue_validation`, `best_combined_validation`, `historical/step_110099`, and `graceful_shutdown`.
- **Cold Reload Equivalence**: `coldResumptionMaxWeightDiff = 0.00e+00`, `gracefulShutdownVerified = true`.
