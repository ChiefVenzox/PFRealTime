# PFRealTime — Sanitized Public Research Evidence

This directory contains structured JSON experimental records produced by `pfcli` on physical Apple Silicon M5 hardware (`24 GiB` Unified Memory, macOS, Swift 6, MLX-Swift `0.31.6` Metal GPU).

## Sanitization & Scientific Integrity Policy

1. **Zero Numerical Modification**: Every loss value, accuracy measurement, timing figure, random seed, parameter count, SHA-256 checkpoint digest, negative experimental outcome, and raw model generation is preserved verbatim from the original local evidence files.
2. **Path Sanitization Only**: Machine-specific local filesystem prefixes (`/Users/<username>/Desktop/PFRealTime/`) were normalized to repository-relative paths (`./`). Original unsanitized logs remain archived locally in `Evidence/phase25/` and `Evidence/post_training/`.
3. **Included Artifacts**:
   - [`PHASE_25_PUBLIC_EVIDENCE.json`](PHASE_25_PUBLIC_EVIDENCE.json): Complete Phase 25 experimental record — Phase 24 checkpoint audit (`step 44,100`), prompt-conditioning and state-interference diagnostics, cleaned bilingual corpus manifest (`3,114,547` unique bytes), continual-learning domain-retention comparisons, `PFUnifiedNeuralArchitectureV1` (`874,425` params) and `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` params) training telemetry, $t=0$ knowledge-preserving expansion equivalence (`JSD = 3.12e-7` nats), 12-step cold-restart checkpoint equivalence, linear representation probes, 5-task contextual reasoning results (`0/32` exact match), and 20 unedited English and Turkish prompt generations.
   - [`GRACEFUL_SHUTDOWN_PUBLIC_EVIDENCE.json`](GRACEFUL_SHUTDOWN_PUBLIC_EVIDENCE.json): Live OS `SIGINT` (`Signal 2`) and `SIGTERM` (`Signal 15`) process-termination and atomic state-preservation verification (`exit code 0`).
   - [`POST_TRAINING_PUBLIC_EVALUATION.json`](POST_TRAINING_PUBLIC_EVALUATION.json): Post-training evaluation of the Phase 24 step-`44,100` checkpoint (`2,822,400` supervised bytes) documenting the pre-Phase-25 `roff` domain-specialization baseline.
   - [`REPOSITORY_QA_LEARNING_PILOT.json`](REPOSITORY_QA_LEARNING_PILOT.json): Source-linked SwiftCryptEngine and SwiftState QA training results, including improved held-out likelihood, `0/64` train and `0/25` validation greedy exact answers, and the general-validation regression from an overly focused data mixture.
