# Integration regression audit — frozen before diagnostic execution

Official Phase 29 remains **BLOCKED**. R5 is not started. No Git commands, checkout, reset, production code edits, model expansion, threshold changes, or writes to any pre-existing checkpoint or R1–R4 artifact. The only package edits add isolated research executable targets.

## Source and checkpoint references

Use read-only GitHub source archives for commits `9e117a1585db75fbccbd21d775e6c8d4addcc1ec` (pre), `5b08e8ad559b0a8667739d0699a309f641366972` (repository QA), `7b00078ce0247ef9c364a4961d37518fc977ec24` (integration), and `e7ea2769bc723fffb0905fda3026a1aac3c51ba8` (Phase 29A). Historical binary checkpoints are compared only where their lineage and architecture match. The primary V3 source checkpoint is `Checkpoints/phase28_production_delta_10m/latest` (step 176882). Before any disabled-verifier arm, copy it into this audit directory, independently verify bytes and SHA-256, then make the copy read-only. All arms load that same copy. Any mutation/corruption test uses a second disposable copy.

## Controlled runtime arms

The neural worker executable `pfregressionaudit` has no SwiftState or SwiftCryptEngine dependency. A: direct worker. W: neutral Foundation process wrapper. B: wrapper activates live SwiftState lifecycle, no cryptographic verification. C: wrapper activates SwiftCryptEngine verification, no SwiftState lifecycle. D: both active. Wrapper conditions must not change worker arguments, tape bytes, model, optimizer or Metal mode. Because one research wrapper binary links both libraries, conclusions distinguish *activated code-path isolation* from binary-link isolation. D also tests the existing PFControlPlane verifier and RunCoordinator. All arms are separate processes and use `MLX_ENABLE_TF32=0`.

Predetermined seeds: **290501, 290502, 290503**. Each seed has a recorded 100-example byte tape; identical tape and masks are used in all runtime arms. Batch 1, 64 tokens, FP32 V3 checkpoint and its optimizer state, fixed LR 1e-4, AdamW beta 0.9/0.995, epsilon 1e-8, weight decay 1e-5, gradient clip 1. Record steps 0, 1, 10, 50, 100. No wall-time scheduling is allowed in the comparison worker. A separate 50+50 resume experiment uses the same tape and state files. This isolates runtime integration from the production CLI's time-dependent schedule. A run exceeding 22 GiB RSS, nonfinite gradients, or 20 minutes stops and is recorded, not silently replaced.

Raw logit equality and parameter/gradient/optimizer digest equality are sought for identical paths. Measure same-arm variation before attributing any nonzero difference to integration. Preserve independent limits: full/step raw logits 0.02, future-prefix 0.0001, strict reset 0.0001. A failed strict reset is not waived by 0.02.

## Repository data and historical limits

Repository QA is a separate data intervention, never a runtime flag. Data arms use one compatible V3 source, matched exposure, fixed tape length/steps/optimizer and a non-repository QA control. Only development partitions can affect selection. If the historical source snapshot cannot run against the same checkpoint without changing its code or metadata, mark historical execution inconclusive. Do not fabricate a pre-integration model checkpoint. Retain historical measurements as lineage-specific evidence, not as paired software-regression tests.

The audit includes full and targeted test repetitions. The R4 first full pass, second full failure and targeted pass are prior evidence, not counted as new runs. Record every new command and exit status. A partial or failed measurement remains visible in the required JSON artifacts. Causal verdicts use `INCONCLUSIVE` when an arm or paired historical checkpoint is unavailable.

## Implementation correction recorded before analysis

The planned single linked wrapper was replaced by three separately compiled executables: `pfregressionneutral` links neither dependency, `pfregressionstate` links only SwiftState, and `pfregressioncrypto` links only the vendored SwiftCryptEngine source. The frozen arm conditions and thresholds above are unchanged. Arm D uses the existing combined PFControlPlane executable. This correction strengthens binary-link isolation; the earlier sentence describing a single linked wrapper is superseded.
