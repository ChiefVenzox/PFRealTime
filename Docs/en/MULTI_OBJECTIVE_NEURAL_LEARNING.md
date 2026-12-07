# Multi-Objective Neural Learning & Four-Stage Curriculum Study (`Sections 13, 20, 21`)

**Implementation:** `PFPhase28TrainingAndCurriculumEngine` (`Sources/PFTraining/PFPhase28MigrationMultiObjectiveAndCurriculum.swift`)

---

## 1. Multi-Objective Gradient Interference Audit (`Section 13`)

For the unified objective $L_{\text{total}} = \lambda_{\text{LM}} L_{\text{LM}} + \lambda_{\text{QA}} L_{\text{QA}} + \lambda_{\text{context}} L_{\text{context}} + \lambda_{\text{retention}} L_{\text{retention}}$, exact flattened gradient norms and pairwise cosines on matched `[2 x 256]` batches were measured on `PFUnifiedNeuralArchitectureV3-10M-Delta`:
- **Gradient Norms**: $\|g_{\text{LM}}\|_2 = \mathbf{12.8344}$, $\|g_{\text{QA}}\|_2 = \mathbf{9.2778}$, $\|g_{\text{context}}\|_2 = \mathbf{17.9826}$
- **Pairwise Gradient Cosines**:
  - $\cos(g_{\text{LM}}, g_{\text{QA}}) = \mathbf{+0.1217}$ (positively aligned: factual Q&A shares natural syntactic/lexical gradients with general prose)
  - $\cos(g_{\text{LM}}, g_{\text{context}}) = \mathbf{+0.0289}$ (nearly orthogonal)
  - $\cos(g_{\text{QA}}, g_{\text{context}}) = \mathbf{-0.1040}$ (mild competition between memorized world-fact answers and arbitrary dynamic KV bindings)

### Controlled 4-Way Objective Ablation (`55` Steps Each at `[4 x 256]`)
| Ablation Arm | $(\lambda_{\text{LM}}, \lambda_{\text{QA}}, \lambda_{\text{ctx}}, \lambda_{\text{ret}})$ | General Val NLL | Factual QA Val NLL | Contextual Val NLL | Combined Validation Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_lm_only` | `(1.00, 0.00, 0.00, 0.00)` | `1.9227` | `2.0076` | `3.8729` | `2.3425` |
| `2_lm_plus_qa` | `(0.45, 0.55, 0.00, 0.00)` | **`1.8902`** | `1.8218` | `3.5647` | `2.2011` |
| **`3_lm_qa_context` (Selected)** | **`(0.35, 0.40, 0.25, 0.00)`** | `1.8922` | `1.8035` | **`2.5933`** | **`2.0014`** |
| `4_lm_qa_context_retention` | `(0.35, 0.40, 0.25, 0.04)` | `1.9098` | **`1.7780`** | `2.7323` | `2.0281` |

---

## 2. Four-Stage Curriculum vs Simultaneous Mixed Objective (`Section 20`)

| Stage / Baseline | Steps | Supervised Bytes | Throughput (`B/s`) | General Val NLL | EN / TR Val BPB | Factual Val NLL | Dialogue Val NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stage A — Delta Memory Adaptation` | `120` | `96,000` | **`13,693.6`** | `2.1824` | `2.651 / 3.272` | `2.1318` | `1.5407` |
| `Stage B — Factual Relationship Learning` | `120` | `107,686` | `12,385.2` | `1.8546` | `2.517 / 2.705` | `1.7890` | `1.4818` |
| `Stage C — Contextual Reasoning Acquisition` | `120` | `88,581` | `9,503.9` | `1.8040` | `2.501 / 2.601` | `1.7462` | `1.4718` |
| **`Stage D — Conversational Consolidation`** | `140` | `123,293` | `11,515.5` | **`1.7712`** | **`2.468 / 2.521`** | `1.7244` | **`1.4605`** |
| `Simultaneous Mixed Baseline (Equal Rate)` | `200` | `142,018` | `9,236.3` | `1.7922` | `2.513 / 2.553` | **`1.6969`** | `1.4640` |

Stage-based curriculum (`Stage A -> D`) outperformed the simultaneous mixed baseline on general-language validation (`1.7712` vs `1.7922`), English BPB (`2.468` vs `2.513`), Turkish BPB (`2.521` vs `2.553`), and dialogue validation (`1.4605` vs `1.4640`, `curriculumBeatsOrMatchesSimultaneous = true`).

---

## 3. Historical General-Language Retention Across Phases 25, 26, and 27 (`Section 21`)

| Held-Out Suite / Domain | `V2-10M` (`Step 176,382`, `264 MB`) | `V3-10M-Delta` (`500` Curriculum Steps) | Retention Delta (`V3 - V2`) |
| :--- | :---: | :---: | :---: |
| Phase 26 Overall Test NLL / BPB | **`1.5103` (`2.179` BPB, Top-1 `57.77%`)** | `1.6364` (`2.361` BPB, Top-1 `53.22%`) | `+0.1261` nats (`+0.182` BPB) |
| Phase 26 English / Turkish Test BPB | `2.328` / `2.068` BPB | `2.456` / `2.282` BPB | `+0.128` / `+0.214` BPB |
| Phase 26 Dialogue Response-Only Test NLL | `1.3334` | `1.4446` | `+0.1113` nats |
| Phase 25 Historical Test NLL / BPB | `1.0702` (`1.544` BPB) | `1.2681` (`1.829` BPB) | `+0.1979` nats |
| Domain NLL (`gen / sci / lit / math / tech / hist`) | `1.17 / 1.14 / 0.98 / 1.49 / 1.15 / 1.25` | `1.37 / 1.34 / 1.21 / 1.60 / 1.34 / 1.41` | `+0.11..+0.22` nats |

Because `Gate 5` strictly requires general-language NLL degradation `<= +0.05` nats prior to promoting a new production model, `V2-10M` remains the active production recommendation until `V3-10M-Delta` completes its full `6h–8h` multi-megabyte sustained consolidation run.
