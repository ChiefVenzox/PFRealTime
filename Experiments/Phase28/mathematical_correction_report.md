# Phase 28A mathematical correction and inference-equivalence report

## Frozen rules and protected inputs

The [protocol](experiment028_protocol.md) fixed the maximum absolute full-Metal versus incremental-step logit difference at **0.02** before Phase 28 measurements. The Phase 26 V2-10M checkpoint at step 294,860 is immutable. The [pre-audit integrity result](integrity_before.json) matched its weight SHA-256, FP32 optimizer SHA-256, four source-checkpoint files, and all 2,018 backup files. No checkpoint was saved or resumed.

## First divergent operation

The Phase 27 historical probe had a **2.2443389893** maximum full-versus-step logit difference. [Phase 28's per-position trace](inference_trace_after_outer_fix.json) examined the five recurrent bands, associative matrix state/retrieval, memory output, fused input projections, and logits. Before the code correction, a single-token rank-one write produced **0.00090253** difference between `matmul(key[:, :, None], value[:, None, :])` and direct elementwise outer product. The Metal path agreed exactly with the elementwise result; the sequential/single-step path differed from Metal by **0.00089383** in its matrix state at position 0. There is no reduction in a rank-one outer product, so the `matmul` route introduced avoidable numerical error.

The smallest justified change replaced that rank-one `matmul` with broadcast elementwise multiplication in the single-step and sequential-reference V6 paths. It does **not** change the recurrence equation or the parameter count. After correction, position-0 Metal/step matrix-state difference is **0**, and position-0 Metal/step maximum logit difference is **0.00003052**. The accelerated Metal training path was left unchanged.

The remaining discrepancy first exceeds the frozen internal **1e-4** threshold at position **1**. The fused sequence input projections differ from separate single-step projections by up to **0.006397** at that position (ultra-band gate), despite identical weights and embeddings. After the rank-one fix, Metal versus sequential memory first differs substantially in the phrase band (**0.002859** at position 1), where the accelerated path uses a concatenated coupling GEMM and the sequential path uses separate GEMMs. These differences reflect operation ordering/precision in distinct MLX/Metal matrix paths. They are amplified by the trained checkpoint; the Phase 27 random-model control had only approximately **7.7e-5** maximum final-logit discrepancy. The exact contribution of each downstream stage to the final maximum remains unresolved. No evidence here establishes different symbolic recurrence equations.

## Independent mathematical references

The native Swift `Double` reference in `Sources/main.swift` checks the per-step RMS recurrence over 256 dimensions and four steps. Maximum Float32 Metal difference is **4.61e-7**. A second reference checks the associative matrix recurrence over a 128×256 matrix and three steps with a middle reset. Metal final-matrix maximum error is **2.92e-10**, and retrieved-value maximum error is **2.77e-9**. These controlled references support the kernel equations on the tested inputs; they do not establish trained-checkpoint path equivalence.

The historical Phase 27 objective checks remain applicable to the unchanged accelerated training path: manual shifted NLL error **2.09e-7**, masked loss error **4.11e-8**, future-prefix logit difference **0**, finite-difference output-bias gradient relative error **2.24e-5**, and no nonfinite checkpoint tensors. The current change touches only `memoryV6.step` and the sequential fallback rank-one write. Target alignment and training loss code were not changed.

## Before and after

| Probe | Before correction | After rank-one fix | Gate |
| --- | ---: | ---: | --- |
| Plain full Metal vs step maximum absolute logit | 2.244339 | 2.186218 | <=0.02 **FAIL** |
| Leading reset maximum | 0.598389 | 0.603516 | <=0.02 **FAIL** |
| Middle reset maximum | 0.272461 | 0.279877 | <=0.02 **FAIL** |
| Dialogue maximum | 0.598389 | 0.603516 | <=0.02 **FAIL** |
| Plain maximum JSD | 0.00006909 nat | 0.00006516 nat | reported separately |
| Plain argmax mismatch | one position | one position, position 25 | top-two gaps 0.000990/0.007940, both <=0.02 |
| First-token Metal vs step matrix state | 0.00089383 | 0 | correction verified |
| 24,576-byte sample full-Metal BPB | 2.061087 | 2.061087 | training path unchanged |
| 24,576-byte sample step BPB | not measured in Phase 27 | 2.061273 | +0.000186 vs full |

The corrected-path sample evaluation scored **23,934 targets**. The full-Metal and step paths were evaluated separately on the identical byte stream. The sample's maximum absolute logit difference was **3.16299**, so a small aggregate BPB delta does not satisfy the logit gate. The complete-document BPB baseline remains the Phase 27 value **1.828310**; no complete-document step evaluation was attempted after Gate 28A failed.

## Decoder correction and regression tests

`StreamingByteDecoder.feed(token:)` now flushes incomplete UTF-8 state at `<DOC_RESET>` and `<EOS>`. The original `C3, DOC_RESET, A9` can no longer merge into `é`; it yields two replacement characters at the two invalid fragments. Complete scalars remain intact across boundaries. Nine `PFByteEngineTests` passed, including the two new boundary tests. Two new Metal mathematical regression tests passed for rank-one memory/reset behavior and the RMS band against a Double reference. Build and test evidence is in `decoder_regression_tests.log` and `math_regression_tests.log`.

## Gate 28A and continuation

**Gate 28A FAILS:** maximum absolute logit **2.186218 > 0.02** on the frozen short suite; **3.16299** on the separate held-out byte sample. The one short-suite argmax mismatch is a predefined near tie, but the mandatory absolute-logit criterion still fails. Probability differences are small on the short suite, which limits any claim that this numerical defect is the principal cause of poor semantic generation. No threshold was relaxed and no logit clipping or alignment was applied. The protocol therefore forbids Phase 28B–E semantic training and model selection in this run.
