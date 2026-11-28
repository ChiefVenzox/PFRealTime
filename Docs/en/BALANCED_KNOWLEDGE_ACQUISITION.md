# Balanced Knowledge Acquisition (`PFAdaptiveCorpusScheduler`)

## 1. Architecture & Mixture Design

Implemented in [`PFAdaptiveCorpusScheduler.swift`](../../Sources/PFTraining/PFAdaptiveCorpusScheduler.swift), `PFAdaptiveCorpusScheduler` prevents narrow-domain specialization through **deterministic deficit-weighted `(language, domain)` bucket scheduling**:

$$\text{deficit}(b) = w_{\text{target}}(b) - \frac{\text{bytesStreamed}(b)}{\max(1, \text{totalBytesStreamed})}$$

- **Experimental Target Mixture**: `50%` English / `50%` Turkish language balance combined with `25%` General, `20%` Dialogue, `15%` Literature, `15%` Scientific, `15%` Technical, and `10%` Mathematics.
- **Document Integrity**: Preserves internal sequential byte order within every document (never shuffling individual bytes) and injects `<DOC_RESET>` (`258`) at every document boundary.
- **Multi-Stream GPU Occupancy**: Streams `B` independent document lanes (`[B, T]`) simultaneously with full `SplitMix64` RNG, per-bucket epoch, unique exposure, and byte-offset persistence (`scheduler_state.json`).

## 2. Empirical Validation vs. Unbalanced Streaming

Across the 8 fixed evaluation partitions (`60` controlled multi-stream steps from identical Phase 24 weights):
- **Phase 24 Baseline Mean 8-Domain NLL**: `5.5978` nats
- **Unbalanced Technical Stream Mean NLL**: `3.7189` nats
- **Balanced `PFAdaptiveCorpusScheduler` Mean NLL**: **`3.1161` nats** (`-0.6028` nats superior across domains while simultaneously improving `en_general` by `-0.1125` nats and `tr_general` by `-6.0506` nats).
