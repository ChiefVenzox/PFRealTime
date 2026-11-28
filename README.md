# PFRealTime

### Independent Neural Intelligence Architecture Built from Scratch in Swift

**Languages**: English | [Türkçe](README.tr.md)

![Swift 6.0](https://img.shields.io/badge/Swift-6.0-F05138?logo=swift&logoColor=white)
![MLX-Swift 0.31.6](https://img.shields.io/badge/MLX--Swift-0.31.6-000000?logo=apple&logoColor=white)
![Platform Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20macOS%2014%2B-334155)
![Compute Metal GPU](https://img.shields.io/badge/Compute-Apple%20Metal%20GPU-0284C7)
![Status Experimental Research](https://img.shields.io/badge/Status-Experimental%20Research-D97706)
![Release v0.1.0-alpha](https://img.shields.io/badge/Release-v0.1.0--alpha-7C3AED)
![Local Tests 172/172](https://img.shields.io/badge/Local%20Tests-172%2F172%20Reproduced-16A34A)
![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-2563EB)

PFRealTime is an experimental, non-Transformer neural intelligence research framework built from scratch using Swift and native Apple Metal acceleration. It explores adaptive neural memory, hierarchical computation, byte-level learning, continual knowledge acquisition, and knowledge-preserving architectural scaling.

> **Scientific Positioning**: PFRealTime is an independent, early-stage neural architecture research project (`v0.1.0-alpha`). It is **not** AGI, a ChatGPT replacement, or a reliable conversational assistant. While it achieves measurable byte-level statistical compression (`3.010` bits per byte) and morphological pattern discovery from raw UTF-8 streams, it cannot currently generate coherent factual answers, follow complex instructions, or solve symbolic reasoning tasks (`0/32` exact match).

---

## 1. Research Philosophy

Modern language models rely predominantly on static subword vocabularies and quadratic self-attention ($O(N^2)$ compute, $O(N)$ Key-Value cache growth). PFRealTime investigates a different foundational hypothesis:

**Maximizing useful intelligence, learning capacity, knowledge retention, and computational efficiency per parameter.**

Specifically, PFRealTime investigates:

- **Implemented & Verified Through Phase 25**:
  - Independent non-Transformer stateful architectures in pure Swift 6 (`Sources/PFNeural/`).
  - Native `264`-symbol UTF-8 byte-level learning (`0..255` bytes + `8` control tokens; zero subword tokenizers).
  - Multi-timescale sigmoid-gated recurrent neural states (`0.41 B` to `2,980 B` half-lives).
  - Bounded 2D error-corrective associative matrix memory (`64 x 64` in `V1`, `128 x 256` in `V2-10M`).
  - Context-modulated hierarchical computation (`768 -> 1152 -> 1536`) with entropy-guided early exit.
  - Subspace-isometric knowledge-preserving architectural expansion (`874,425 -> 10,130,329` parameters).
  - Native Metal GPU fused input GEMMs, GPU-resident gradient clipping, and 8-bit block-quantized optimization (`PFMetalOptimizerV2`).
  - Deficit-weighted balanced English/Turkish corpus scheduling and `<DOC_RESET>` (`258`) state isolation.
  - Atomic 4-tier training-state persistence and non-deadlocking `SIGINT`/`SIGTERM` graceful shutdown.
- **Long-Term Research Objectives (Planned, Not Yet Achieved)**:
  - Coherent multi-sentence bilingual generation and sustained conversational alignment.
  - Compositional and symbolic contextual reasoning (`currently 0/32 exact match`).
  - Custom Metal associative parallel prefix-scan kernels for `PFAdaptiveMemoryV6`.
  - Unified-family pretraining at `50M`, `124M`, `250M`, `500M`, and `1.02B` parameter scales.

---

## 2. Architecture Overview & Mathematical Foundations

![Complete PFRealTime Architecture](Docs/diagrams/01_complete_architecture.svg)

Complete derivations from the Swift source code are documented in [`ARCHITECTURE.md`](ARCHITECTURE.md), with 10 vector diagrams in [`Docs/diagrams/`](Docs/diagrams/README.md):

1. **Tokenizer-Free 264-Symbol Byte Engine** (`PFByteEngine`): Maps arbitrary Unicode text losslessly to raw UTF-8 bytes (`0..255`) plus control tokens (`256 <PAD>`, `257 <EOS>`, `258 <DOC_RESET>`, `259 <REVISION>`, `260 <GENERATE>`, `261 <USER_TURN>`, `262 <ASSISTANT_TURN>`, `263 <SYSTEM_CONTEXT>`), decoding streamed outputs via a 4-state UTF-8 finite-state machine (`StreamingByteDecoder`).
2. **Multi-Timescale Sigmoid Retention (`PFAdaptiveMemoryV5` / `V6`)**: Uses the overflow-free algebraic identity $\alpha(z) = \exp(-\text{softplus}(z)) \equiv \sigma(-z)$ with exact half-life $t_{1/2}(b_R) = \ln(2)/\ln(1 + e^{b_R})$ across 5 bands in `V2-10M`: Fast (`0.41 B`), Mid (`1.46 B`), Syntactic Phrase (`24.0 B`), Slow (`8.79 B+`), and Ultra-Slow (`2,980 B`), normalized per band via `RMSNorm`.
3. **Associative Matrix Memory**: Maintains $M_t \in \mathbb{R}^{d_k \times d_v}$ with selective erasure $M_t = M_{t-1} \odot (1 - w_t e_t \mathbf{1}^\top) + w_t (k_t v_t^\top)$ and scaled content readout $r_t = q_t^\top M_t$.
4. **Context-Modulated Hierarchy**: Conditions Stages 1–3 on recurrent readout $h_{\text{mem},t}$ before `LayerNorm([h_3 || h_mem])` projects to variance-bounded logits ($\sigma^2 \le 0.15$, untrained $\text{NLL} \approx \ln 264 \approx 5.576$ nats).
5. **Subspace-Isometric Expansion** (`PFGrowth`): Expands `V1` (`874,425` params) to `V2-10M` (`10,130,329` params) via $4\times$ block replication with zero-sum $\pm\Delta$ symmetry breaking ($\epsilon = 5\times 10^{-4}$), preserving `RMSNorm`/`LayerNorm` moments identically at $t=0$.

![Knowledge-Preserving Expansion](Docs/diagrams/07_knowledge_preserving_expansion.svg)

---

## 3. Native Swift Module Layout

```text
PFRealTime/
├── Sources/
│   ├── PFCore/         # 128-bit binary event codec, lock-free ring buffer, memory tracker
│   ├── PFByteEngine/   # 264-symbol lossless byte encoder, embeddings, UTF-8 streaming FSM
│   ├── PFNeural/       # PFAdaptiveMemoryV5/V6, PFUnifiedNeuralArchitectureV1 & V2-10M, 1B Parallel
│   ├── PFTraining/     # Fused TBPTT trainer, PFMetalOptimizerV2, corpus reconstructor & scheduler
│   ├── PFRuntime/      # Stateful inference engine, top-k/top-p sampler, state rollback
│   ├── PFGrowth/       # Subspace-isometric knowledge-preserving expansion (874K -> 10.13M)
│   ├── PFBenchmark/    # Latency, memory, and statistical baseline harnesses
│   └── PFCLI/          # pfcli executable: train-sustained, chat, phase25, eval-post-training
├── Tests/              # 172 unit & integration tests across 5 XCTest suites
├── Docs/               # Bilingual phase reports (en/, tr/), vector diagrams/, research/ PDFs
├── Evidence/public/    # Sanitized structured JSON benchmark & shutdown evidence
├── Datasets/           # Provenance docs, LICENSES.md, manifests, builders, redistributable sample/
├── Examples/           # Reproducible CLI & Swift package usage examples
└── Scripts/            # Self-contained offline verification script
```

---

## 4. Phase 25 Technical Milestones & Verified Results

Full experimental methodology, baselines, and negative results are documented in [`BENCHMARKS.md`](BENCHMARKS.md) and [`Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json`](Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json).

### 4.1 Verified Model Configurations

| Model | Trainable Parameters | Status |
|---|---:|---|
| `PFUnifiedNeuralArchitectureV1` | `874,425` | Trained research model (`Step 46,600`, `5.36 MB` cumulative exposure) |
| `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | Trained research model (`Step 46,900`, expanded from V1 + `300` steps) |
| `PFRT-1B-Parallel-Dense-27L` | `1,020,836,616` | Registered parallel-scan architecture & runtime memory verification *(sustained pretraining not completed; distinct from planned `PFUnified-1B`)* |

### 4.2 Held-Out Bilingual Language Modeling

Evaluated on the disjoint held-out test partition (`70,124` bytes; validation `287,498` bytes; train `2,756,925` bytes) of the cleaned Phase 25 corpus (`3,114,547` unique bytes: `49.52%` English / `50.48%` Turkish across `269` documents).

| Metric | Improved 874K (`V1`) | Expanded 10M (`V2-10M`) |
|---|---:|---:|
| Held-out test NLL (nats) | `2.1363` | `2.0864` |
| Bits per byte (BPB) | `3.082` | `3.010` |
| Byte-level perplexity | `8.47` | `8.06` |
| Top-1 next-byte accuracy | `28.91%` | `31.64%` |
| Top-5 next-byte accuracy | `76.17%` | `77.34%` |
| Effective wall-clock throughput | `10,045.8 B/s` | `1,934.6 B/s` |

*Dataset Shift Note*: Phase 24's earlier `2.3370` Test NLL was measured on a `99.89%` English `roff`-dominated split; on the balanced 50/50 English-Turkish Phase 25 test split, that unmodified Phase 24 checkpoint scores `10.2582` Test NLL due to absent prior Turkish exposure. The `10.13M` expanded model completed `300` post-expansion steps (`152,400` bytes) within the automated experiment budget.

### 4.3 Native Metal Computational Optimization

![Native Metal Training Pipeline](Docs/diagrams/06_metal_training_pipeline.svg)

- **`16.07x` Training Acceleration (`874K`)**: Effective wall-clock throughput increased from `~625 B/s` to **`10,045.8 B/s`** (`11,193.6 B/s` active Metal GPU; `84.74 ms` Fwd+Bwd, `6.03 ms` optimizer).
- **8-Bit Optimizer Memory Savings**: `PFMetalOptimizerV2` reduces persistent optimizer state memory by **`71.88%`** (`2.25` vs. `8.0` bytes/parameter) while maintaining $\cos(\Delta W) \approx 0.98$ with FP32 AdamW.
- **Process RSS Profile**: `425.78 MB` peak process RSS for `874K` (`[8 x 128]`) and `1.72–1.85 GB` peak process RSS for `10.13M` (`[4 x 128]`) on a `24 GiB` Apple Silicon M5 MacBook Pro *(process RSS reflects resident host pages and is distinct from driver-managed unified/Metal buffer allocations)*.

### 4.4 Knowledge-Preserving Expansion (`874K -> 10.13M`)

- **Zero-Shot ($t=0$) Equivalence**: Expanding `874,425` to `10,130,329` parameters (`11.59x`) yielded **`Mean JSD = 3.12e-7` nats** and **`0.0119%` relative logit error** (`Source Val NLL = 2.219913` vs. `Expanded Val NLL = 2.219920`), compared to `27.8798` for naive zero-padding and `5.5722` for fresh random initialization. Equivalence applies to next-byte probability distributions on tested evaluation sequences rather than arbitrary unseen state trajectories.

### 4.5 Training Continuity & Graceful Shutdown

- **4-Category Atomic Persistence**: Atomically serializes `weights.bin`, `optimizer_8bit.bin`, `recurrent_state.bin`, and `scheduler_state.json` across `latest/`, `best_validation/`, `historical/`, and `graceful_shutdown/`.
- **Cold-Restart Equivalence**: Interrupted `6 + 6`-step full-state resumption matched uninterrupted `12`-step training to `4.1480503` vs. `4.1480498` loss (`MaxWeightDiff = 2.55e-5`), compared to `3.8350198` (`MaxWeightDiff = 0.030115`) for weights-only warm restart.
- **Signal Reliability**: Live OS `SIGINT` and `SIGTERM` injections completed the active GPU step, wrote `graceful_shutdown/`, and exited with code `0`.

---

## 5. System Requirements & Installation

### Validated Environment
- **Hardware**: Apple Silicon Mac (`M1`–`M5`, `arm64`; benchmarked on `24 GiB` MacBook Pro M5).
- **OS & Toolchain**: macOS 14.0+, Swift 6.0+, Xcode / Metal command-line tools (`mlx-swift` `0.31.6`).
- *Unsupported / Unvalidated*: Linux, Windows, Intel (`x86_64`) Macs, and NVIDIA/CUDA GPUs are **not** validated.

### Build & Run Complete Test Suite
```bash
git clone https://github.com/ChiefVenzox/PFRealTime.git
cd PFRealTime
swift build -c release
swift test
```
*Locally reproduced test count on Apple Silicon M5*: **`172 / 172` passing tests** (`PFTrainingTests: 81`, `PFNeuralTests: 74`, `PFCoreTests: 7`, `PFByteEngineTests: 7`, `PFRuntimeTests: 3`).

---

## 6. Reproducible Usage (Zero Private Dependencies vs. Local Checkpoints)

### 6.1 Standalone Offline Training & Chat Quickstart (Runs Out-of-the-Box After Clone)
No pre-existing checkpoints, network downloads, or private datasets are required:

```bash
# 1. Train a fresh 874K unified model offline for 30 steps (~5 seconds on Metal GPU)
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --max-steps 30 \
  --duration-seconds 30 \
  --corpus-dir Datasets/local_quickstart_corpus \
  --checkpoint-dir Checkpoints/local_quickstart \
  --offline

# 2. Launch interactive byte-level streaming inference on the newly created checkpoint
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/local_quickstart/latest \
  --mode user_input_only \
  --temperature 0.75 \
  --max-bytes 128
```

### 6.2 Commands Requiring Locally Preserved Phase 25 Checkpoints
Trained research checkpoints (`Checkpoints/phase25_unified_10m`, `Checkpoints/phase25_improved_874k`) are **excluded from Git** in `v0.1.0-alpha` (see [`MODEL_CARD.md`](MODEL_CARD.md#8-checkpoint-families--publication-policy)). On a workstation containing local Phase 25 checkpoints:

```bash
# Interactive inference with the expanded 10.13M model (local checkpoint required)
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase25_unified_10m/best_validation \
  --mode user_input_only \
  --temperature 0.75 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 256

# Sustained 8-hour pretraining on 10.13M (local checkpoint required for --initial-checkpoint)
caffeinate -dimsu .build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --duration-hours 8.0 \
  --optimizer metal-8bit \
  --learning-rate 3e-4 \
  --batch-size 4 \
  --chunk-size 128 \
  --checkpoint-interval-mins 15 \
  --corpus-dir Datasets/corpus_phase25 \
  --checkpoint-dir Checkpoints/phase25_production_10m \
  --initial-checkpoint Checkpoints/phase25_unified_10m/best_validation \
  --resume
```

---

## 7. Known Scientific Limitations

1. **No Coherent Conversation or Factual Reliability**: Generated English and Turkish text exhibits valid UTF-8 subwords, words, and vowel-harmonized suffixes with `0` `roff` macro artifacts, but does not form reliable grammatical answers or factual statements.
2. **Zero Contextual Reasoning Exact Match (`0 / 32`)**: Fails greedy exact-match associative recall, multi-KV binding, delayed retrieval across distractors, compositional rules, and single-digit arithmetic.
3. **Limited Unique Corpus Volume (`2.97 MB`)**: Physical conversational dialogue in Phase 25 totals only `8,177` unique bytes (`0.26%` of storage) despite `20%` scheduler weighting; `50 MB–250 MB+` of clean unique text is needed for `10.13M` sustained training.
4. **Bilingual Code-Switching**: After only `300` post-expansion steps on `V2-10M`, Turkish prompts still exhibit mid-sequence English/Turkish transitions on `5/10` benchmark prompts.

---

## 8. Documentation Index

- **Core Specifications**: [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`BENCHMARKS.md`](BENCHMARKS.md) | [`MODEL_CARD.md`](MODEL_CARD.md) | [`RESEARCH.md`](RESEARCH.md) | [`ROADMAP.md`](ROADMAP.md)
- **Technical Research Reports**: [English Markdown](Docs/research/PFRealTime_Technical_Research_Report_EN.md) ([PDF](Docs/research/PFRealTime_Technical_Research_Report_EN.pdf)) | [Turkish Markdown](Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.md) ([PDF](Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.pdf))
- **Architecture Diagrams**: [`Docs/diagrams/README.md`](Docs/diagrams/README.md) (10 vector SVGs)
- **Phase Reports**: [`Docs/en/`](Docs/en/) (English) | [`Docs/tr/`](Docs/tr/) (Turkish)
- **Datasets & Licensing**: [`Datasets/README.md`](Datasets/README.md) | [`Datasets/LICENSES.md`](Datasets/LICENSES.md)
- **Sanitized Public Evidence**: [`Evidence/public/README.md`](Evidence/public/README.md)
- **Project Governance**: [`CONTRIBUTING.md`](CONTRIBUTING.md) | [`SECURITY.md`](SECURITY.md) | [`CHANGELOG.md`](CHANGELOG.md)

---

## 9. Citation & License

If you reference PFRealTime in research or engineering work, see [`CITATION.cff`](CITATION.cff):

```bibtex
@software{kaba2026pfrealtime,
  author       = {Kaba, Hakan Batuhan},
  title        = {{PFRealTime: An Experimental Stateful Neural Intelligence Architecture with Adaptive Memory and Knowledge-Preserving Expansion}},
  version      = {0.1.0-alpha},
  year         = {2026},
  url          = {https://github.com/ChiefVenzox/PFRealTime},
  license      = {Apache-2.0}
}
```

PFRealTime source code and original documentation are licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Third-party dependencies (`mlx-swift` under MIT; `swift-argument-parser` and `swift-numerics` under Apache-2.0) and external training corpora ([`Datasets/LICENSES.md`](Datasets/LICENSES.md)) retain their respective licenses.
