# Phase 29A-R4 reproducibility

Use the repository root on the Apple M5/24 GiB host. All neural execution is native Swift/MLX/Metal and forces `MLX_ENABLE_TF32=0`. R4 does not run Git or modify production V2/V3 weights, historical partitions or previous research artifacts. The original V2 source is `Checkpoints/phase26_fp32_completion_20261207/latest`. New research weights are isolated under `Checkpoints/phase29ar4_research/` and verified with PFControlPlane/SwiftCryptEngine streaming SHA-256.

## Frozen order and commands

```sh
swiftc -O -framework CryptoKit Experiments/Phase29AR4/Integrity.swift -o /tmp/pfphase29ar4_integrity
/tmp/pfphase29ar4_integrity
python3 Experiments/Phase29AR4/artifact_integrity.py
swift build -c release --product pfphase29ar4
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 operator
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 dataset
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 controls
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 numerical
for mode in memory recurrent; do
  for steps in 100 400 1000 2000; do
    MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 train "$mode" 291401 "$steps"
  done
  MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 evaluate "$mode" 291401 2000
  MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 addresses "$mode" 291401 2000
done
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 ablate memory 291401 2000
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 integration-structure
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 resources
# Supplemental probe, added after training; never used for checkpoint selection:
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 natural
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 evaluate-natural memory 291401 2000
MLX_ENABLE_TF32=0 .build/release/pfphase29ar4 evaluate-natural recurrent 291401 2000
swift build -c release
swift test
swift build --package-path Integrations/PFControlPlane -c release
swift test --package-path Integrations/PFControlPlane
/tmp/pfphase29ar4_integrity --after
python3 Experiments/Phase29AR4/artifact_integrity.py --after
python3 Experiments/Phase29AR4/summarize.py
swift Experiments/Phase29AR4/ReportPDF.swift Docs/en/PHASE_29A_R4_ISOLATED_RELATIONAL_BINDING.md Docs/en/PHASE_29A_R4_ISOLATED_RELATIONAL_BINDING.pdf
swift Experiments/Phase29AR4/ReportPDF.swift Docs/tr/PHASE_29A_R4_ISOLATED_RELATIONAL_BINDING.md Docs/tr/PHASE_29A_R4_ISOLATED_RELATIONAL_BINDING.pdf
```

The exact completed order ran memory 100/400/1000/2000, then matched recurrent 100/400/1000/2000. The 1000 extension was triggered by the 400-step IID improvement; the 2000 extension was triggered by another >=10-point IID gain. No three-seed replication was triggered because the 400-step composition score was 0/32. Training at each budget restarts from the same seed initialization and repeats the first scheduled steps; it does not resume an altered checkpoint. All arms receive identical paired examples, targets and optimizer settings. The 16-bit task tag changes by index and is identical within a counterfactual pair; it provides distinct exact strings but no variant label. Semantic exposure at 2000 steps is only 16 tasks. Raw per-pair generations and English/Turkish metrics are in the evaluation files.

The first memory 100-step checkpoint experienced a post-save manifest failure. Its original weight digest was preserved. After adding the required dataset manifest and verifying the PFControlPlane manifest, `pfphase29ar4 recover memory 291401 100` loaded it for evaluation and reconstructed exposure from the frozen generator and progress log. The original training peak RSS is explicitly unavailable; later run measurements and a separate system-memory-pressure snapshot are recorded. A repeated 100-step run produced a different digest and was refused rather than overwriting the original. `recoveredAfterManifestFailure` is true only for that run.

Training used direct `pfphase29ar4` launches with its own signal and progress handling. PFControlPlane/SwiftCryptEngine verified each saved checkpoint, but PFControlPlane's SwiftState `RunCoordinator` did not orchestrate these live runs. This process requirement remains unverified and is recorded in the failure register. It was not retroactively simulated after the standalone transfer gate failed.

The natural-template probe uses separate seed 291508 and does not alter the frozen training/development manifest, budget, checkpoint choice or locked test. Its own audit is `natural_template_audit.json` and raw free generations are in `natural_transfer_*.json`. The first-level training syntax remains compact; the natural probe is a held-out diagnostic, not evidence of trained natural-language competence.

The before-scan contains 324 pre-R4 verified checkpoint bundles, including all 306 pre-R3 entries and 294 pre-R2 entries. The after-scan compares every prior digest and five historical references, then verifies the eight isolated R4 bundles. A separate audit compares 323 immutable R1/R2/R3 report/experiment files. The frozen protocol, numerical thresholds and historical gate statuses are in `protocol.md`, `reset_numerical_audit.json` and `acceptance_matrix.json`. The locked test generator is used for consistency/overlap audit only, never model selection.

The first full root `swift test` passed (`root_test.log`). A second full run (`root_test_final.log`) failed only the existing `LanguageLearningTests.testFunctionPreservingDepthExpansionEquivalence`: max logit difference 0.00020861626 against the unchanged 0.0001 limit. `swift test --filter LanguageLearningTests.testFunctionPreservingDepthExpansionEquivalence` then passed (`depth_equivalence_retest_1.log`). The test constructs unseeded random model initializations. Variability is observed; its precise cause is not established. `test_variability.json` and the acceptance matrix conservatively mark the root test gate failed/unstable. No historical test or threshold was edited.
