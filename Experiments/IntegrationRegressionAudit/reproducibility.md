# Integration regression audit — reproducibility

## Environment and preservation

- Working directory: PFRealTime repository root. Apple Swift 6.4.3, arm64 macOS 26.0, MLX-Swift 0.31.6, native Metal, `MLX_ENABLE_TF32=0` for neural research runs.
- Experimental V3 source: `Checkpoints/phase28_production_delta_10m/latest`, global step 176882, copied byte-for-byte to `Experiments/IntegrationRegressionAudit/checkpoint_copies/source_v3`. `checkpoint_copy_proof.json` records every file digest, separate inode, and read-only copy mode. Source weights SHA-256: `dac3d207259b74609fc5fe4e626aea4d3336791cfa17459334dd5618ce5d295d`.
- All experimental checkpoints were written only beneath `Experiments/IntegrationRegressionAudit/checkpoint_copies/runs`. No pre-existing checkpoint or R1–R4 evidence was modified. `integrity_before.json` and `integrity_after.json` enumerate all 332 historical checkpoint digest checks and evidence hashes.
- Predetermined seeds: 290501, 290502, 290503. Tape SHA-256, 100 ordered example IDs, masks and input corpus hashes are in `tape_manifest.json`. Position 0 is masked `padTokenId=256`; `isDocumentStart=true` resets the state. It is not `resetTokenId=258`.
- FP32 V3 AdamW restored from source optimizer; fixed LR 1e-4, beta1 0.9, beta2 0.995, epsilon 1e-8, weight decay 1e-5, clip 1, batch 1, sequence length 64, 100 steps maximum, no wall-time learning-rate schedule. Training snapshots at 0, 1, 10, 50, 100.

## Read-only historical sources

The following tar archives were downloaded from the four specified GitHub commit archive URLs with `curl`, extracted into `/tmp/pfr_integration_snapshots`, and compared as source files with `static_audit.py`. No repository checkout, reset, branch operation, commit, pull or push was performed.

| Label | Commit | Archive SHA-256 |
|---|---|---|
| pre | `9e117a1585db75fbccbd21d775e6c8d4addcc1ec` | `a7e07371c03ec4853066542362a12aec049a3ae268380fb047c61a0aefd13f2b` |
| qa | `5b08e8ad559b0a8667739d0699a309f641366972` | `1bef692b9d09e6170f767fe07e155d4839f5fbcbd7a17b3b3c87cadcd279089f` |
| integration | `7b00078ce0247ef9c364a4961d37518fc977ec24` | `6cfa38afc88edcb226e86f655f5de0133b4c4abdfafa81f5e4dea5d3256e5cec` |
| p29a | `e7ea2769bc723fffb0905fda3026a1aac3c51ba8` | `984259ad873d3f62b98676b469cf05f425f1ee7f0007cac3b3b56b415a1e2f1d` |

A disposable `/tmp/pfr_audit_exec_pre` copy was prepared to compile a historical inference harness. `swift build --package-path /tmp/pfr_audit_exec_pre -c release --product pfhistoricalinfer` initiated an implicit SwiftPM dependency Git clone for MLX. The command and orphaned clone child were terminated (build exit 143) to honor the no-Git restriction. The original source archives and repository branches were not modified. A paired historical executable comparison was not completed; `historical_comparison.json` marks this explicitly.

## Exact repeat commands

Run from the root. Research scripts refuse to overwrite existing experimental checkpoint directories; use a fresh isolated copy for a new repetition. They do not write production checkpoints.

```sh
python3 Experiments/IntegrationRegressionAudit/integrity.py before
python3 Experiments/IntegrationRegressionAudit/static_audit.py
python3 Experiments/IntegrationRegressionAudit/tape.py
swift build -c release --product pfregressionaudit
swift build --package-path Experiments/IntegrationRegressionAudit/Wrappers -c release
python3 Experiments/IntegrationRegressionAudit/run_matrix.py runtime 290501 290502 290503
python3 Experiments/IntegrationRegressionAudit/run_matrix.py resume 290501 290502 290503
python3 Experiments/IntegrationRegressionAudit/run_matrix.py data 290501 290502 290503
python3 Experiments/IntegrationRegressionAudit/run_evaluations.py
python3 Experiments/IntegrationRegressionAudit/run_signal.py
python3 Experiments/IntegrationRegressionAudit/analyze_inference.py
python3 Experiments/IntegrationRegressionAudit/analyze_runtime.py
python3 Experiments/IntegrationRegressionAudit/analyze_resume.py
python3 Experiments/IntegrationRegressionAudit/analyze_data.py
python3 Experiments/IntegrationRegressionAudit/run_final_tests.py
python3 Experiments/IntegrationRegressionAudit/integrity.py after
python3 Experiments/IntegrationRegressionAudit/summarize.py
python3 Experiments/IntegrationRegressionAudit/make_reports.py
swift Experiments/IntegrationRegressionAudit/ReportPDF.swift Docs/en/INTEGRATION_REGRESSION_AUDIT.md Docs/en/INTEGRATION_REGRESSION_AUDIT.pdf
swift Experiments/IntegrationRegressionAudit/ReportPDF.swift Docs/tr/INTEGRATION_REGRESSION_AUDIT.md Docs/tr/INTEGRATION_REGRESSION_AUDIT.pdf
```

`command_log.jsonl` contains exact program arguments and exit codes for the scripted training, resumption, data and evaluation matrix, numerical checkpoint comparisons, interruption/recovery, and final build/test commands. The first seed-290501 runtime/inference smoke runs were executed manually before the matrix script and have result JSON/log files with successful completion. `final_command_results.json` and the matching `*.log` files give exact final command exits. The stopped historical build is recorded as exit 143, not a passed comparison.

## Interpretation boundaries

- General-language comparison uses fixed Phase26 validation/test byte caps and one-time test evaluation after tapes were frozen. V2 BPB 2.0613 is a separate lineage and is never used as a paired V3 baseline.
- The repository-QA diagnostic tape is 50% QA with 29-byte question and answer fields. It is an intervention, not a replay of the historical training curriculum.
- Output `weights.bin` is a binary property list whose dictionary serialization order can differ while all canonical per-tensor Float32 digests match. Compare tensors, not only whole-file blob hashes.
- The saved `recurrent_state.bin` is not returned by the V3 loader. The research training worker sets `isDocumentStart=true` on every tape item; it therefore cannot prove full recurrent-state resume. Its scheduler restoration is explicit research validation and does not imply production restoration.
- The strict 0.0001 reset comparison is distinct from the raw full/step 0.02 tolerance. Neither threshold was changed.
