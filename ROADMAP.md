# PFRealTime — Research Roadmap

PFRealTime follows an incremental, falsifiable research program centered on **maximizing useful learning capacity, retention, and computational efficiency per parameter** in non-Transformer stateful architectures.

Capabilities below are strictly separated into **completed & empirically verified milestones** (`<= Phase 25`) and **planned future research** (`Phase 26+`).

---

## Completed Research Milestones (Through Phase 25 — `v0.1.0-alpha`)

- **Independent Byte-Level Neural Learning**: Direct modeling over a `264`-symbol native byte vocabulary (`0..255` UTF-8 bytes + `8` control tokens) with zero external tokenizers or pretrained weights.
- **Lossless UTF-8 Streaming & Binary Event Transport**: 128-bit binary event codec, lock-free ring buffer, and incremental `StreamingByteDecoder` verified across ASCII, Turkish multi-byte UTF-8, mathematical symbols, and 4-byte Unicode codepoints.
- **Multi-Timescale Adaptive Recurrent Memory**: Continuous softplus/sigmoid retention gating across multiple exponential half-life bands (`0.41 B` to `2,980 B`) with `<DOC_RESET>` (`258`) state isolation.
- **Associative Matrix Memory**: Error-corrective outer-product matrix memory (`64 x 64` in V1; `128 x 256` in V2-10M) integrated directly with recurrent hidden states.
- **Native Metal GPU Optimization**: Fused 17-projection batched Metal GEMMs, GPU-resident global-norm gradient clipping, and 8-bit square-root-calibrated `PFMetalOptimizerV2` (`~71.88%` optimizer-state memory savings; `10,045.8 B/s` effective throughput on 874K V1).
- **Numerically Stable Sustained Pretraining**: Algebraic retention stabilization and variance-bounded output calibration ($\sigma^2 \le 0.15$), eliminating NaN/Inf divergence and `0x00` collapse across `46,900` cumulative optimization steps.
- **Corpus Cleaning & Bilingual Balancing**: Automated removal of `210,292` `roff`/`pod2man`/HTML artifacts, exact SHA-256 + 6-shingle MinHash deduplication (`3,114,547` unique bytes: `49.52%` EN / `50.48%` TR), and deficit-weighted `PFAdaptiveCorpusScheduler`.
- **Prompt Ingestion & UTF-8 CLI Corrections**: Fixed final-byte double ingestion (`generateExact`) and multi-byte Turkish UTF-8 character dropping in `pfcli chat`.
- **10.13M Unified Neural Architecture (`PFUnifiedNeuralArchitectureV2-10M`)**: Instantiated and trained `10,130,329`-parameter unified model with 5 temporal bands and context-modulated hierarchical stages (`768 -> 1152 -> 1536`).
- **Knowledge-Preserving Architectural Expansion**: Subspace-isometric $4\times$ block expansion from `874,425` to `10,130,329` parameters preserving $t=0$ predictions (`Mean JSD = 3.12e-7` nats) and reaching `2.0864` held-out bilingual Test NLL (`3.010` BPB) after `300` adaptation steps.
- **Complete Training-State Persistence & Graceful Interruption**: Atomic 4-tier checkpointing (`latest/`, `best_validation/`, `historical/`, `graceful_shutdown/`) and verified OS `SIGINT`/`SIGTERM` handling (`exit code 0`).
- **1B Parallel Architecture Runtime Registration**: Registered and memory-profiled `PFRT-1B-Parallel-Dense-27L` (`1,020,836,616` parameters) on 24 GiB Apple Silicon M5 hardware *(architecture & pilot runtime verification only; sustained pretraining not completed)*.

---

## Upcoming Research (Planned — Not Yet Implemented or Validated)

- **Phase 26 — Large-Scale Clean Bilingual Corpus Expansion** *(Planned)*: Expand clean deduplicated English and Turkish natural prose, literature, mathematics, science, and native multi-turn dialogue from `2.97 MB` toward `50 MB – 250 MB+` under strict open-license provenance.
- **Multi-Hour Sustained Pretraining on `PFUnifiedNeuralArchitectureV2-10M`** *(Planned)*: Execute multi-hour (`8h+`) pretraining from the expanded `10.13M` checkpoint (`55–95 MB+` supervised exposure) to move beyond emergent lexical generation toward coherent multi-sentence syntax and eliminate EN/TR code-switching.
- **Native Metal Parallel Recurrence Kernels** *(Planned)*: Replace sequential time-step loops inside `PFAdaptiveMemoryV6` with custom Metal associative prefix-scan shaders over diagonal multi-band gates while decoupling low-frequency associative matrix writes.
- **Dialogue Learning Consolidation** *(Planned)*: Dedicated response-masked (`responseLossMask`) conversational training stage over expanded bilingual `<USER_TURN>` / `<ASSISTANT_TURN>` datasets.
- **Semantic Representation & Contextual Reasoning** *(Planned)*: Investigate architectural and curriculum mechanisms required to overcome current `0/32` exact-match contextual reasoning and near-chance linear semantic-domain separability.
- **Continual Knowledge Retention at Scale** *(Planned)*: Long-horizon sequential domain learning benchmarks combining adaptive replay scheduling with low-overhead synaptic consolidation.
- **Progressive Unified Architecture Scaling** *(Planned Roadmap Targets)*:
  - `PFUnified-50M` (`~50,184,456` parameters; $D=768$, 5 bands, `256 x 512` matrix memory)
  - `PFUnified-124M` (`~124,862,216` parameters; $D=1024$, 6 bands, `384 x 768` matrix memory)
  - `PFUnified-250M` (`~251,412,744` parameters; $D=1280$, 6 bands, `512 x 1024` matrix memory)
  - `PFUnified-500M` (`~503,884,040` parameters; $D=1536$, 6 bands, `512 x 1536` matrix memory)
  - `PFUnified-1B` (`~1,020,836,616` parameters; $D=2048$, 6 bands, `768 x 2048` matrix memory — long-term unified convergence target)
