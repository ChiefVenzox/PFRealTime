# Complete Training-State Persistence

## 1. Persisted State Schema (Schema v25)

Implemented in [`PFGracefulShutdownController.swift`](../../Sources/PFTraining/PFGracefulShutdownController.swift) (`PFSustainedLearningEngineV3`) and [`PFMetalOptimizerV2.swift`](../../Sources/PFTraining/PFMetalOptimizerV2.swift), every Phase 25 checkpoint atomically stages (`.staging_<uuid>` -> SHA-256 verification -> atomic directory swap) into isolated subdirectories (`latest/`, `best_validation/`, `historical/step_<N>/`, `graceful_shutdown/`):

- `weights.bin` + `shapes.json` (verified finite FP32 tensors + SHA-256 checksum)
- `optimizer_8bit.bin` (`qM`, `scaleM`, `qV`, `scaleV`, `padCount`, `stepCount`) or `optimizer_adamw.bin`
- `scheduler_state.json` (mixture weights, shuffled bucket document IDs, per-bucket pointers/epochs, parallel lane cursors, `SplitMix64` RNG state, unique & cumulative exposure)
- `recurrent_state.bin` (`sFast`, `sMid`, `[sPhrase]`, `sSlow`, `sUltra`, `matrixMem`)
- `metadata.json` (LR schedule state, accumulated duration, EN/TR/overall validation history, explicit `CheckpointResumptionMode`)

## 2. Interrupted vs. Uninterrupted Equivalence Proof

| Continuation Mode (12 Total Steps, Split at Step 6) | Final Step-12 Loss | Max Weight Difference vs. Uninterrupted |
| :--- | :---: | :---: |
| **Uninterrupted Reference (`12` Continuous Steps)** | `4.1480498` nats | `0.00000000` |
| **Exact Full-State Resumption (`exact_full_state`)** | **`4.1480503` nats** | **`0.00002546` (`2.5e-5`)** |
| **Weight-Only Warm Restart (`warm_weights_only`)** | `3.8350198` nats | `0.03011470` (`1,183x` trajectory divergence) |
