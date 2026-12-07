# Phase 26 — Production Dataset Migration & Checkpoint Continuity

## 1. Explicit Four-Mode Checkpoint Continuity Taxonomy
`PFSustainedLearningEngineV4` (`Sources/PFTraining/PFLanguageConditionedLearning.swift`) explicitly distinguishes four checkpoint transitions in `Phase26MigrationMode` and records them in `metadata.json` (`schemaVersion = 26`):
1. **`1_exact_same_dataset_continuation`**: Matching `activeDatasetVersion == scheduler.datasetVersion` (`corpus_phase26_v2`); restores trained weights, 8-bit `PFMetalOptimizerV2` moment states + step counter, `Phase26SchedulerSnapshot` (including shuffled `trainBuckets` permutations and per-lane byte offsets), and `recurrent_state.bin` (`[B, ...]` when batch size matches).
2. **`2_dataset_adaptation_weights_only`**: Loads verified weights across dataset versions while resetting optimizer moments, recurrent state, and initializing a fresh `PFPhase26CorpusScheduler`.
3. **`3_full_state_compatible_optimizer_migration`**: Used when migrating `Checkpoints/phase25_unified_10m/best_validation` (`corpus_phase25`) -> `Checkpoints/phase26_production_10m/` (`corpus_phase26_v2`). Preserves all `10,130,329` trained weights, step `46,800`, cumulative exposure `5,464,000 B`, and compatible 8-bit quantized optimizer moments (`optimizer_8bit.bin`), **rejects** incompatible Phase 25 document cursors, and resets `recurrentState = nil` cleanly (`recurrentStateResetOnMigration = true`).
4. **`4_fresh_random_initialization`**: Explicit new model creation (never triggered silently when `--resume` is passed).

## 2. Measured Continuity, Migration & Live OS `SIGINT` Verification

| Verification Experiment | Measured Result | Status |
|---|---|---|
| Source Checkpoints Preserved Untouched (`phase24`, `phase25_874k`, `phase25_10m`) | Exact SHA-256 match on all `4` checkpoints (`nonFinite = 0`) | Validated |
| Phase 25 -> Phase 26 Migration (`step 46,800`, `5,464,000 B`) | Mode `3_full_state_compatible_optimizer_migration`; cursor rejected; recurrent state reset | Validated |
| Same-Dataset Interrupted (`4 + 4` steps) vs. Uninterrupted (`8` steps) Cold Resume | **`MaxWeightDiff = 2.98e-8`** (`0.00000003` float32 precision!) | Validated |
| Weights-Only Adaptation Restart (`4 + 4` steps without optimizer state) | `MaxWeightDiff = 0.016500` (quantifies optimizer-reset trajectory drift) | Validated |
| Live POSIX `SIGINT` (`kill -INT`) on `pfcli train-sustained` (`Checkpoints/phase26_sigint_verify`) | Finished active step (`49,579 -> 49,589`), wrote `graceful_shutdown/` & `production_telemetry.jsonl`, exited with **code `0`**, and resumed cleanly (`49,589 -> 49,627`) | Validated |

New production checkpoint SHA-256 (`Checkpoints/phase26_production_10m/best_validation/weights.bin`, Step `49,579`):
`be1adc79f30e4e297cb92e9a8c4595a1569b21364a2d4cfddf87d7faf003a544`.
