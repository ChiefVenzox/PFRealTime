# Phase 29A-R1 reproducibility

## Immutable inputs

- Reference source commit: `e7ea2769bc723fffb0905fda3026a1aac3c51ba8`.
- V2 checkpoint: `Checkpoints/phase26_fp32_completion_20261207/latest`, step 294860, 10,130,329 parameters.
- V3 checkpoint: `Checkpoints/repository_qa_experiment/best_combined_validation`, step 179082, 10,130,713 parameters.
- Semantic dataset SHA-256: `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21`.
- Full per-checkpoint hash inventory: `baseline_integrity.json`; after-run comparison: `integrity_after.json`. The latter also checks all five historical reference bundles and discovers research metadata bundles.
- Root/SwiftPM dependencies remain those pinned in the repository. A read-only `git status` was used at intake before the brief was read; no Git changes, commit, fetch or push were made during R1.

## Execution order

Run from the repository root on a macOS host with Metal and MLX-Swift. Set `MLX_ENABLE_TF32=0` on each model command.

```sh
swiftc -O -framework CryptoKit Experiments/Phase29AR1/BaselineIntegrity.swift -o /tmp/pfphase29ar1_integrity
/tmp/pfphase29ar1_integrity
swift build -c release --product pfphase29ar1
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 state-audit
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 readout-sweep
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 baseline-discrimination
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 gradient-audit
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 capacity
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 baseline-retention
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 repository-audit
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 repository-evaluate
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 train A
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 train B
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 train C
MLX_ENABLE_TF32=0 .build/release/pfphase29ar1 train D
/tmp/pfphase29ar1_integrity --after
swift build -c release
swift test -c release
swift build --package-path Integrations/PFControlPlane -c release
swift test --package-path Integrations/PFControlPlane -c release
python3 Experiments/Phase29AR1/summarize.py
```

The four training commands refuse to overwrite existing R1 arm checkpoints. To reproduce them, use an isolated checkout or move only the R1 research output directories out of the way. Historical checkpoints must never be moved or modified. The Phase29AR1 executable writes progress JSON every ten steps, stops at a signal boundary, and records the actual completed step count; it does not resume a partially completed arm.

The frozen protocol defines seeds, split boundaries, budgets, loss formulas, acceptable answers, numerical tolerances and the 2/20 expansion rule. All raw predictions and per-pair measurements are retained alongside aggregate reports. `summarize.py` only assembles JSON and performs no model execution or training. The historical locked eight repository records were never scored or used for model selection.
