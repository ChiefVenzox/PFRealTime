# End-to-End Dialogue Pipeline & Corpus Forensic Audit

**Source Implementation:** `Sources/PFTraining/PFDialogueForensicAndQualityAudit.swift`  
**Verified Tests:** `Tests/PFTrainingTests/Phase27ComprehensiveTests.swift`

---

## 1. Control Symbol & Shifted Target-Mask Verification

`PFPhase27DialogueFormatter` enforces identical byte-and-control formatting across supervised training and interactive inference:

- `<PAD> = 256`
- `<EOS> = 257`
- `<DOC_RESET> = 258`
- `<REVISION> = 259`
- `<GENERATE> = 260`
- `<USER_TURN> = 261`
- `<ASSISTANT_TURN> = 262`
- `<SYSTEM_CONTEXT> = 263`

Canonical English turn encoding (`"Hi?"` → `"Hello!"`):
- `tokens`: `[258, 263, 76, 65, 78, 71, 61, 69, 78, 10, 261, 72, 105, 63, 10, 262, 72, 101, 108, 108, 111, 33, 257]`
- `lossMask`: `[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]`

### Verified Invariants
- `controlTokensVerified`: **`true`**
- `trainInferenceRolePrefixIdentical`: **`true`** (`Array(enc.tokens.prefix(inf.count)) == inf`)
- `noDocResetBetweenQuestionAndAnswerVerified`: **`true`**
- `userBytesEnterStateVerified`: **`true`**
- `userTargetsMaskedVerified`: **`true`**
- `firstAssistantByteReceivesLossVerified`: **`true`** (`inputs[k] = 262` predicts `targets[k] = 72 ('H')` with `targetMask[k] = 1.0`)
- `eosReceivesSupervisionVerified`: **`true`** (`targets[last] = 257` has `targetMask[last] = 1.0`)
- **Question Gradient Flow**: Even though user question tokens carry `lossMask = 0.0`, backpropagating response-only loss through recurrent memory yields **`||∇_embedding('?')||_2 = 0.777721`** within the same chunk (`> 0`), whereas splitting question and answer across a TBPTT `stopGradient` chunk boundary collapses `||∇_embedding('?')||_2` to **`0.000000`**.

---

## 2. Quantitative Audit of `Datasets/corpus_phase26` Dialogue Subset

| Audit Metric | Measured Value | Impact on Phase 26 Model |
|---|---:|---|
| Total Dialogue Documents | `5,367` (`9,509,712 B`) | `15.9%` of unique corpus, `14.88%` of training stream |
| **English Dialogues** | **`5,287` (`9,422,679 B`, `99.08%`)** | Dominated dialogue representations |
| **Turkish Dialogues** | **`80` (`87,033 B`, `0.92%`)** | **108x smaller than English dialogue; oversampled `46` epochs vs `116.45 MB` TR Wikipedia (`97.57%`)** |
| Complete Multi-Turn Trees | `3,250` (`8,747` Q&A pairs) | Multi-turn structure present mostly in English |
| **Average Assistant Response Length** | **`908.49 bytes`** | **`79.75%` exceed `256` bytes → suppressed `<EOS=257>` inside `256`-byte generation windows** |
| Duplicate Question / Response Rate | `57.21%` / `20.19%` | Branching OpenAssistant sibling trees repeated identical prompts |
| MediaWiki / Markdown Header Artifacts | `214` documents | Asymmetric `=== Eser ==` headers survived symmetric cleaner regex |
| Language-Mixed / Truncated Replies | `99` / `426` | Degraded end-of-turn boundary sharpness |
| PII Matches Redacted in Phase 27 | `20` | Replaced with `[REDACTED]` in `PFPhase27DialogueFormatter.sanitizeDialogueTurnText` |

---

## 3. Classification of All 13 Forensic Hypotheses (Section 6)

| # | Hypothesis | Classification | Quantitative Evidence |
|---:|---|---|---|
| 1 | Insufficient response-conditioned learning | **Primary Verified Root Cause** | `85.12%` unconditioned prose + `908.5 B` essays diluted question-onset loss share below `3%` |
| 2 | Imbalanced objectives & TR encyclopedic dominance | **Primary Verified Root Cause** | `116.45 MB` TR Wikipedia vs `2.91 MB` (`87 KB` unique) TR dialogue at Step `176,382` |
| 3 | Dialogue role-token inconsistencies | **Contributing Verified Cause** | Phase 25 used `<ASSISTANT_TURN><GENERATE>"Assistant: "` vs Phase 26 `<ASSISTANT_TURN>` with `50%` restored `LANG=` prefix |
| 4 | Response-loss masking bug | **Refuted / Verified Correct** | Mask alignment verified; same-chunk question embedding grad norm `0.7777` |
| 5 | Off-by-one target alignment | **Refuted / Verified Correct** | `inputs[k]=262` aligns exactly with first assistant byte (`mask=1.0`) |
| 6 | Missing `<EOS>` termination transitions | **Primary Verified Root Cause** | `79.75%` of `oasst1` replies `> 256 B` + chunk boundary slicing suppressed `<EOS>` |
| 7 | Recurrent-state interference across turns/chunks | **Contributing Verified Cause** | Legacy CLI L2 drift `118.98`; TBPTT `stopGradient` zeroes cross-chunk question gradients |
| 8 | Excessive context decay in fast/mid bands | **Contributing Verified Cause** | `sFast` (`0.41 B`) and `sMid` (`1.46 B`) decay `>99.9%` across `35`-byte prompts |
| 9 | Single-byte matrix memory keys/queries & broadcast erasure | **Primary Verified Root Cause** | `PFAdaptiveMemoryV6` query diff at token `262` = `0.00e+00` (vs `0.8523` in multi-byte Delta); overwrite MSE `0.01221` vs `0.000012` |
| 10 | Insufficient exposure to concise direct answers | **Primary Verified Root Cause** | No dedicated short-answer bilingual consolidation stage in Phase 26 |
| 11 | Dialogue dataset quality & EN/TR asymmetry | **Primary Verified Root Cause** | `oasst1` had `39,603` EN vs `239` TR messages (`99.08%` vs `0.92%` bytes) |
| 12 | Training-vs-inference inconsistencies | **Contributing Verified Cause** | Legacy CLI did not advance state on `<EOS=257>` or re-inject `<SYSTEM_CONTEXT>`; fixed in Phase 27 |
| 13 | Insufficient capacity at `10.13M` parameters | **Refuted for Controlled Q&A / Partially Limiting for Open World Knowledge** | `10,130,329` params achieved `96.88%` exact memorization on `160` controlled Q&A pairs |

---

## 4. Curated `Datasets/dialogue_phase27` Summary

Harvesting human-authored (`synthetic == false`, `deleted == false`) concise trees from Apache-2.0 `OpenAssistant/oasst1` and `OpenAssistant/oasst2`, stripping MediaWiki/HTML/PII/third-party assistant personas, and adding `30` explicitly labeled `manual_experimental_seed` conversations (`4,236 B`, `0.90%` of dataset) with strict zero evaluation overlap:

- **Total Verified Trees**: `1,599` (`1,268` train / `155` validation / `176` test; `zeroTreeOverlapVerified = true`)
- **Total Unique Bytes**: `468,174 B` (`315,874` supervised response bytes)
- **Language Breakdown**: `1,410` concise English trees (`410,593 B`) + **`189` Turkish trees (`57,581 B` — `2.36x` more Turkish dialogue trees than Phase 26, all `<= 420 B` per response)**
- **Provenance**: `463,938 B` (`99.10%`) human-authored Apache-2.0 (`oasst1` + `oasst2`) + `4,236 B` (`0.90%`) `manual_experimental_seed` (`zeroHeldOutPromptLeakageVerified = true`, SHA-256 `f9f66657676065e2e5c96ff75721e5892cbc31760285ffac3383866a8993a2a3`).
