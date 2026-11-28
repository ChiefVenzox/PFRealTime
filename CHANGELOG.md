# Changelog

All notable research and engineering milestones of **PFRealTime** are documented in this file.

## [v0.1.0-alpha] — 2026-11-28 (Phase 25 Research Preview)

### Added
- **Unified 10M Neural Architecture (`PFUnifiedNeuralArchitectureV2-10M`)**: Implemented `10,130,329`-parameter non-Transformer unified architecture featuring 512-dim 264-symbol byte embeddings, 5-band multi-timescale `PFAdaptiveMemoryV6` (Fast `0.41 B`, Mid `1.46 B`, Syntactic Phrase `24.0 B`, Slow `8.79 B+`, Ultra-Slow `2,980 B`), `128 x 256` error-corrective associative matrix memory, and context-modulated hierarchical stages (`768 -> 1152 -> 1536`).
- **Knowledge-Preserving Architectural Expansion (`UnifiedKnowledgeExpansion`)**: Subspace-isometric $4\times$ block replication with zero-sum orthogonal symmetry breaking expanding `PFUnifiedNeuralArchitectureV1` (`874,425` params) to `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` params) with `Mean JSD = 3.12e-7` nats (`Val NLL: 2.219913 -> 2.219920`) at $t=0$.
- **Balanced Bilingual Corpus Reconstruction & Adaptive Scheduling**: Implemented `PFNativeCorpusReconstructor` (stripping `210,292` `roff`/`pod2man`/HTML formatting macros across `20.12 MB` raw input to produce `3,114,547` unique deduplicated bytes: `49.52%` English / `50.48%` Turkish across `269` documents) and deficit-weighted `PFAdaptiveCorpusScheduler`.
- **Native Dialogue Pipeline (`PFDialogueLearningPipeline`)**: Unified control tokens (`257 <EOS>`, `258 <DOC_RESET>`, `260 <GENERATE>`, `261 <USER_TURN>`, `262 <ASSISTANT_TURN>`, `263 <SYSTEM_CONTEXT>`) and response-only loss masking (`lossMask`).
- **Complete State Persistence & Graceful Shutdown (`PFSustainedLearningEngineV3`, `PFGracefulShutdownController`)**: Atomic `.staging_<uuid>` checkpoint serialization across `latest/`, `best_validation/`, `historical/`, and `graceful_shutdown/` preserving weights, 8-bit optimizer states (`MaxWeightDiff = 2.55e-5` on cold restart), recurrent/associative states, and corpus scheduler snapshots, with live `SIGINT`/`SIGTERM` handling on a dedicated serial queue.
- **Public Research Documentation & Evidence**: Added `LICENSE` (Apache-2.0), `NOTICE`, `MODEL_CARD.md`, `BENCHMARKS.md`, `ROADMAP.md`, `CITATION.cff`, 10 architecture diagrams (`Docs/diagrams/`), sanitized public evidence (`Evidence/public/`), bilingual technical reports (`Docs/research/`), and 172 automated unit tests (`0` failures).

### Fixed
- **Prompt Boundary Double-Byte Defect**: Fixed legacy inference loops that fed the final prompt byte $x_T$ twice on generation step 0 (`Mean JSD = 0.0891` nats distortion).
- **Streaming Multi-Byte UTF-8 CLI Decoding**: Replaced isolated single-byte `String(bytes:encoding:)` decoding in `pfcli chat` with `StreamingByteDecoder`, restoring lossless Turkish multi-byte character emission (`ğ, ü, ş, ı, ö, ç, İ`).
- **Native Metal Training Bottlenecks**: Fused 17 per-band/associative linear projections into a single batched Metal GEMM and moved global-norm gradient clipping entirely onto GPU (`GradientEngine.clipGradientsGPU`), accelerating 874K training `16.07x` (`625 B/s -> 10,045.8 B/s` effective wall-clock).

### Changed
- Formalized source-code licensing under **Apache License, Version 2.0** (`LICENSE` and `NOTICE`), superseding the informal summary notice in earlier commits (`<= 691b71a8`).

---

## Phases 9–24 (Local Research Progression Leading to `v0.1.0-alpha`)

- **Phases 21–24**: Introduced `PFUnifiedNeuralArchitectureV1` (`874,425` params), `PFAdaptiveMemoryV5` (`4` temporal bands + `64 x 64` associative matrix memory), algebraic sigmoid retention identity $\exp(-\text{softplus}(r)) \equiv \sigma(-r)$ eliminating `0x00` null-byte overflow, calibrated 8-bit `PFMetalOptimizerV2` (`71.88%` state memory reduction, $\cos(\Delta W) \approx 0.98$), and sustained pretraining to step `44,100` (`2.82 MB` exposure).
- **Phases 9–20**: Explored causal byte grouping, sparse Top-1 routing, multi-timescale recurrent states (`V1–V4`), diagonal EWC synaptic consolidation, and certified instantiation/pilot execution of the 27-layer parallel architecture `PFRT-1B-Parallel-Dense-27L` (`1,020,836,616` parameters) within `24 GiB` unified memory on Apple Silicon M5.

## Phases 1–8 (Initial Repository History up to `691b71a8`)

- **Phases 1–8**: Implemented the 128-bit binary event protocol (`PFCore`), 264-symbol lossless byte encoder and streaming UTF-8 FSM (`PFByteEngine`), gated stateful recurrence and associative parallel prefix scan (`PFNeural`), TBPTT training loop (`PFTraining`), persistent state manager with rollback (`PFRuntime`), depth-expansion utilities (`PFGrowth`), and initial bilingual documentation.
