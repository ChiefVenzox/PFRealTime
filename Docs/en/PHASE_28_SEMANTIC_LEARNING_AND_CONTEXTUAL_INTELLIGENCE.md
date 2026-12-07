# PFRealTime — Phase 28 Semantic Learning, Contextual Intelligence, and Mathematical Correctness

**Date:** 7 December 2026 · **Final verdict:** **PARTIAL** · **Scope:** Phase 28A numerical equivalence and boundary corrections. The frozen mathematical gate failed, so Phase 28B–E semantic training was not performed.

## Executive summary

The immutable Phase 26 reference is the step-294,860 **PFUnifiedNeuralArchitectureV2-10M** checkpoint with **10,130,329 parameters** and FP32 AdamW. Phase 27 measured a **2.244339** maximum full-sequence versus single-step logit discrepancy; the predeclared Phase 28 acceptance limit was **0.02**. The first mismatch was traced to the 128×256 associative memory write. At the first token, the single-step route computed a rank-one outer product with MLX `matmul`, yielding a matrix state **0.00089383** away from the Metal route's elementwise outer product. I replaced that rank-one `matmul` with algebraically equivalent broadcast multiplication in the single-step and sequential-reference paths. The first-token matrix-state difference became **zero**. The streaming UTF-8 decoder now flushes unfinished bytes at `<DOC_RESET>` and `<EOS>`, preventing `C3, DOC_RESET, A9` from incorrectly becoming `é`.

The trained model's remaining full-Metal versus step maximum is **2.186218 logits** on the frozen plain probe and **3.162994 logits** on a separate 24,576-byte independent sample. Both fail **0.02**. The plain probe's maximum Jensen–Shannon divergence is only **0.00006516 nats**, which does not excuse the absolute-logit failure. The frozen protocol therefore prohibited semantic curriculum training, four-objective comparisons, ablations, and a Phase 28 research checkpoint. No semantic success is claimed.

## Inputs and protected integrity

The Phase 26 weight SHA-256 is `2b952911f9f0f11890875f4bebc89452ef66d7b4737596b265cd3f863af26ade`; FP32 optimizer SHA-256 is `3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518`. The four source-checkpoint files named in the run manifest and all **2,018** rollback backup files passed SHA-256 and size checks both before and after this work: **zero failures** in the [before](../../Experiments/Phase28/integrity_before.json) and [after](../../Experiments/Phase28/integrity_after.json) manifests. Original weights, optimizer state, and backups were not changed. The [Phase 28 protocol](../../Experiments/Phase28/experiment028_protocol.md), including seed **280028**, was frozen before numerical experiments.

The unchanged historical Phase 27 semantic baseline remains **0/30** acceptable held-out free generations, **23/30** two-candidate ranking, and **0.0000133 nats per answer byte** of advantage over reordered context. It was not used for Phase 28 model selection.

## Mathematical trace and first divergence

The recurrent bands use `un_t = a_t s_(t−1) + u_t` and `s_t = un_t / sqrt(mean(un_t²)+1e−5)`. Matrix memory uses `M_t = (1−e_t w_t)M_(t−1) + w_t k_t v_tᵀ`. A native Swift `Double` reference differed from the 256-dimensional, four-step Metal RMS kernel by at most **4.61e−7**. A 128×256, three-step matrix reference with a middle reset differed from Metal by **2.92e−10** in final memory and **2.77e−9** in retrieval. These results validate the tested kernel equations; they do not establish trained-model path equivalence.

The [raw per-position trace](../../Experiments/Phase28/inference_trace_after_outer_fix.json) records embedding projections, five band states, associative matrix state/output, memory output, full Metal/sequential/step logits, JSD, argmax, and top-two gaps for every token. After the outer-product correction, first-token Metal-versus-step matrix difference is **zero** and logit difference **3.05e−5**. At position **1**, the sequence path's fused input projection differs from the single-step path's separate projections by up to **0.006397**; the Metal versus sequential phrase-band state differs by **0.002859**. These observations support shape- and accumulation-order-dependent numerical error amplified by trained weights. The precise contribution of every later stage to the final maximum remains unresolved. No different symbolic recurrence equations were identified.

| Frozen probe | Phase 27 / before | After rank-one correction | Gate |
| --- | ---: | ---: | --- |
| Plain full/step maximum absolute logit | 2.244339 | 2.186218 | **FAIL**, limit 0.02 |
| Leading reset | 0.598389 | 0.603516 | **FAIL** |
| Middle reset | 0.272461 | 0.279877 | **FAIL** |
| Dialogue | 0.598389 | 0.603516 | **FAIL** |
| Plain maximum JSD | 0.00006909 nats | 0.00006516 nats | reported separately |
| Plain argmax mismatch | one position | one position, index 25 | both top-two gaps below 0.02: numerical near tie |
| First-token Metal/step matrix state | 0.00089383 | 0 | narrow correction verified |

The near-tie allowance for argmax does not change the failed absolute-logit rule. No logits were clipped or artificially aligned, and no threshold was relaxed.

## Decoder, objective, and gradient controls

`StreamingByteDecoder.feed(token:)` now closes incomplete UTF-8 state as U+FFFD at reset/EOS. Normal valid Turkish and English byte round trips remain intact. **9/9 PFByteEngine tests** passed, including two new boundary tests. **2/2 new neural mathematical tests** passed for Metal rank-one memory/reset and the RMS band against a Double reference. Raw logs are [decoder](../../Experiments/Phase28/decoder_regression_tests.log) and [mathematics](../../Experiments/Phase28/math_regression_tests.log).

The accelerated training sequence, loss, and target code did not change. Phase 27's checks on that same path found manual shifted-target NLL error **2.09e−7**, masked-NLL error **4.11e−8**, future-token effect on preceding logits **zero**, and finite-difference gradient relative error **2.24e−5**. The Phase 28 changes affect only the single-step/sequential rank-one write and streaming text decoder. These historical measurements are not mislabeled as an independent new training audit.

## BPB and checkpoint compatibility

The same **23,934 targets** from the 24,576-byte independent test stream were scored under both paths separately. Full Metal sequence yielded **2.06108665 BPB / 4.173005 perplexity**; corrected single-step yielded **2.06127261 BPB / 4.173543 perplexity**. The difference is **+0.00018596 BPB**. Full Metal matches the Phase 26 historical **2.06108663** up to calculation rounding. The complete-test historical BPB **1.828310** remains separate. Complete-document corrected-step BPB was not measured after the short and sample logit gates failed; it is not inferred from the historical full-Metal value. A small mean BPB difference does not remove the sample's **3.162994** maximum logit mismatch.

The parameter layout remains **10,130,329**. The accelerated training function's symbolic equations and checkpoint loading format are unchanged; float32 rounding changed on the single-step path. The original FP32 optimizer state was neither migrated nor used to resume training. The [compatibility report](../../Experiments/Phase28/checkpoint_compatibility.md) details the limit. The [Phase 28 checkpoint directory](../../Checkpoints/phase28_semantic_learning/README.md) contains only a status file, with no model weights.

## Gates and Phase 28B–E execution decision

| Gate | Outcome | Evidence or blocker |
| --- | --- | --- |
| 28A / A mathematical correctness | **FAIL** | 2.186218 > 0.02; decoder and first memory-write error corrected, full equivalence unresolved. |
| B data integrity | **NOT EVALUATED** | Semantic dataset work was gated. |
| C basic semantic acquisition | **NOT EVALUATED** | No adaptation training. |
| D unseen-combination generalization | **NOT EVALUATED** | No locked Phase 28 test set was built or used. |
| E post-adaptation language modeling | **NOT EVALUATED** | No adapted model; only pre-adaptation BPB measured on both paths. |
| F parameter and compute efficiency | **NOT EVALUATED** | No adaptation; parameter count unchanged. |
| G protected integrity | **PASS** | Before/after SHA-256, zero failures among 2,018 backups. |

The protocol's 100/400-step training bounds applied only after Gate A; **zero semantic training steps** were performed. Consequently there is no evidence for the relative effectiveness of the four objectives, semantic ablations, improved short-answer generation, or Phase 28 context use. The Phase 27 0/30 finding was not recast as a new Phase 28 result.

## Direct answers to the ten requested questions

| Question | Evidence-based answer |
| --- | --- |
| 1. Was the inference discrepancy resolved? | **No.** The first rank-one mismatch was fixed; overall 2.186218 still exceeds 0.02. |
| 2. Can it retrieve context information? | Not established in Phase 28. Phase 27 counterbalanced probes were at chance. |
| 3. Does it answer correctly when facts change? | Not evaluated in Phase 28; Phase 27 contradiction ranking flipped in 7/28 cases. |
| 4. Can it answer unseen entity combinations? | Not evaluated in Phase 28. |
| 5. Can it generate coherent short answers? | Not demonstrated in Phase 28; Phase 27 held-out free generation was 0/30. |
| 6. Has it shown compositional generalization? | Not demonstrated in Phase 28. |
| 7. Which objective works best? | Undetermined; no objective arm was trained. |
| 8. Which architecture mechanism helps? | Rank-one memory-write numerical agreement improved; semantic contribution not measured. |
| 9. Was original language modeling preserved? | Full-Metal baseline sample BPB was 2.06108665; no adaptation occurred. |
| 10. How much computation was needed? | **Zero semantic training steps.** Two-path sample BPB audit took **22.51 seconds**; that is not standalone inference throughput. |

**Final verdict: PARTIAL.** Verified narrow corrections were made, but foundational equivalence remains unresolved. Next work should prototype a common precision-stable projection/coupling route and retest the same frozen threshold and throughput. Any change to the accelerated training function would require a new checkpoint-compatibility proof before optimizer migration. Phase 29 was not started. The [failure register](../../Experiments/Phase28/failure_register.md), [reproduction guide](../../Experiments/Phase28/reproducibility.md), and [before/after matrix](../../Experiments/Phase28/before_after_comparison.csv) complete the evidence.
