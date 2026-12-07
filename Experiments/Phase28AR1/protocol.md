# Phase 28A-R1 frozen execution and semantic-recovery protocol

Frozen on 2026-12-07 (Europe/Istanbul) before R1 numerical candidate measurements. `integrity_before.json` passed for the 294,860-step Phase 26 checkpoint, original FP32 optimizer, source checkpoint, and all 2,018 backups. Historical Phase 27/28 data and the Phase 27 benchmark remain read only. No Git operations.

## Fixed inputs, seeds, and controls

- Trained checkpoint: `Checkpoints/phase26_fp32_completion_20261207/latest`, V2-10M, 10,130,329 parameters.
- Frozen suites: Phase 27 plain, leading-reset, middle-reset, and dialogue token streams; independent 24,576-byte test sample and its 23,934 scored targets. Random parameter-matched model from seed **280128** is the control. Any new perturbation probe is diagnostic and cannot replace a frozen gate probe.
- Numerical traces record tensor dtype, shape/layout/stride when exposed, max/mean/p95 absolute error, max relative error with 1e-6 denominator floor, RMS error, magnitudes, JSD, argmax/top-two gaps, wall time, and process peak memory. Native Swift Double references use the same stored input and weight values, never external model outputs.
- Candidates are tested one mechanism at a time. Baseline is the corrected Phase 28A code. No output clipping, rounding, or threshold modification. Corrections affecting the accelerated training graph require a compatibility report and new optimizer-state comparison before training.

## Gate A1 — optimized execution (unchanged historical standard)

Every frozen trained suite, including the independent sample, must have **maximum raw absolute logit difference <=0.02** between optimized full Metal sequence and optimized incremental execution. Any argmax disagreement requires both top-two logit gaps <=0.02. Reset/EOS, target alignment, future-prefix causality <=1e-4, finite-difference gradient relative error <=0.05 for a nontrivial parameter, and finite values must pass. Full and incremental BPB are reported separately. Gate A1 is FAIL if any condition fails; centered-logit/JSD diagnostics cannot substitute.

## Gate A2 — canonical correctness research route

If A1 fails, a separate route may unlock *bounded research* without converting A1 to PASS. A2 must use the immutable checkpoint weights and intended recurrence equations. Independently executed causal prefixes must agree with whole-sequence outputs at **every position** within the same **0.02 maximum raw absolute logit** limit on all four frozen streams and reset/segmentation controls. Comparing the same function twice on the same input is invalid. Native Double small-problem RMS and matrix references must agree within **1e-5** and **1e-6**, respectively. Verify no future leakage (<=1e-4), correct next-byte target shift, masked-answer loss, and finite-difference gradient relative error <=0.05. Decoder reset/EOS tests must pass. A 64-byte greedy continuation, including prompt processing, must finish within **30 seconds** and peak memory below **22 GB** on the Apple M5; report measured throughput and RAM even if it fails. Pre-adaptation sample BPB must be separately measured and <=2.10. Original checkpoint parameter layout must load with no migration. The original optimizer state is never resumed merely because A2 passes.

## Conditional semantic research only if A1 or A2 passes

Use the prior Phase 28 protocol's **100-step initial / 400-step conditional ceiling per arm**, FP32 AdamW LR<=1e-4, gradient clip 1, isolated checkpoint copies, and development-only selection. Construct deterministic balanced TR/EN partitions by semantic group/template/entity combination, seed **280141**; fixed training seed **280151**. Main metric is one greedy free response of at most 64 UTF-8 bytes. Locked test has at least 40 basic cases and 20 counterfactual pairs per language. All generated responses are retained. Compare four arms: standard next-byte, masked answer NLL, paired contextual margin, and hybrid with equal supervised target budget where feasible. Budget expansion requires >=10 percentage point development both-correct gain over the immutable baseline and finite gradients. Retain Phase 28 semantic thresholds: each language >=75% acceptable basic generation and rank, >=70% both-correct pairs, >=60% unseen-combination generation, >0.02 nats/answer byte correct-context gain over context-free and reordered controls, and independent BPB<=2.10. Report Wilson 95% intervals, cost, parameter count, and all failures. No production promotion, no Phase 29.

If both A1 and A2 fail, stop before semantic training, mark the exact blocker, and produce bilingual reports and raw diagnostic artifacts. `PARTIAL` is appropriate for verified narrow improvements with unresolved gates; no semantic claim follows from low BPB.
