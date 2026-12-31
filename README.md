# PFRealTime

### Independent Neural Intelligence Architecture Built from Scratch in Swift

**Languages**: English | [Türkçe](README.tr.md)

![Swift 6.0](https://img.shields.io/badge/Swift-6.0-F05138?logo=swift&logoColor=white)
![MLX-Swift 0.31.6](https://img.shields.io/badge/MLX--Swift-0.31.6-000000?logo=apple&logoColor=white)
![Platform Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20macOS%2014%2B-334155)
![Compute Metal GPU](https://img.shields.io/badge/Compute-Apple%20Metal%20GPU-0284C7)
![Status Experimental Research](https://img.shields.io/badge/Status-Experimental%20Research-D97706)
![Release v0.1.0-alpha + Phase 28 Local](https://img.shields.io/badge/Release-v0.1.0--alpha%20%2B%20Phase%2028-7C3AED)
![Local Tests 192/192](https://img.shields.io/badge/Local%20Tests-192%2F192%20Reproduced-16A34A)
![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-2563EB)

PFRealTime is an experimental, non-Transformer neural intelligence research framework built from scratch using Swift and native Apple Metal acceleration. It explores adaptive neural memory, error-correcting Delta-Rule relational memory, hierarchical computation, byte-level learning, continual knowledge acquisition, and knowledge-preserving architectural scaling.

> **Scientific Positioning**: PFRealTime is an independent, early-stage neural architecture research project (`v0.1.0-alpha` + local Phase 28 research milestone). It is **not** AGI, a ChatGPT replacement, or a reliable open-domain conversational assistant. Following sustained 10.13M pretraining (`Step 176,382`, `2.115` bits per byte overall and `2.090` BPB on held-out Turkish), Phase 27 semantic conditioning (`96.88%` exact memorization on `160` controlled Q&A pairs), and Phase 28 Delta-Rule consolidation (`PFUnifiedNeuralArchitectureV3-10M-Delta`, `10,130,713` parameters, `11.13 MiB` licensed bilingual factual Q&A corpus, `100%` 32-pair operator recall vs `0%` selective erasure, and `+1.57%` paired gain across `3,000` contextual reasoning evaluations), open-domain factual question answering remains an active research limitation requiring sustained multi-hour training.

---

## 1. Research Philosophy

Modern language models rely predominantly on static subword vocabularies and quadratic self-attention ($O(N^2)$ compute, $O(N)$ Key-Value cache growth). PFRealTime investigates a different foundational hypothesis:

**Maximizing useful intelligence, learning capacity, knowledge retention, and computational efficiency per parameter.**

Specifically, PFRealTime investigates:

- **Implemented & Verified Through Phase 26**:
  - Independent non-Transformer stateful architectures in pure Swift 6 (`Sources/PFNeural/`).
  - Native `264`-symbol UTF-8 byte-level learning (`0..255` bytes + `8` control tokens including `<DOC_RESET> = 258`, `<USER_TURN> = 261`, `<ASSISTANT_TURN> = 262`, `<SYSTEM_CONTEXT> = 263`; zero subword tokenizers).
  - Multi-timescale sigmoid-gated recurrent neural states (`0.41 B` to `2,980 B` half-lives) and `[128 x 256]` selective-erasure associative matrix memory.
  - Custom Metal associative parallel prefix-scan kernels (`pf_affine_single_block_scan_fwd`/`bwd`, `pf_matrix_memory_v6_fwd`/`bwd_bk`/`bwd_bv`) and threadgroup-resident `simd_sum` `RMSNorm` band kernels (`PFMetalAssociativeScan.metal`) with verified analytical backward VJPs ($\cos = 0.99999976$, `5.52x` step speedup).
  - Native resumable large-scale bilingual corpus engine (`56,479,594` unique cleaned bytes = `53.86 MB` across `10,280` documents: `53.17%` EN / `46.83%` TR, including `9.07 MB` of genuine multi-turn dialogue) stored in `4 MB` $O(1)$-RAM indexed binary shards.
  - Context-modulated hierarchical computation (`768 -> 1152 -> 1536`) with entropy-guided early exit and subspace-isometric knowledge-preserving expansion (`874,425 -> 10,130,329` parameters).
  - Anti-oversampling capped (`<= 6.0x`) bilingual/domain scheduler (`BWT = -0.0316` positive transfer across continual shifts), dataset-version checkpoint migration, and non-deadlocking `SIGINT`/`SIGTERM` graceful shutdown.
- **Long-Term Research Objectives (Planned, Not Yet Achieved)**:
  - Coherent multi-sentence bilingual generation and sustained conversational Q&A alignment.
  - Compositional and symbolic contextual reasoning (`currently 0/40 exact match`).
  - Reaching the `<= 2.10` bits-per-byte compression milestone via multi-hour (`8h+`) pretraining on `50 MB–250 MB+` corpora.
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
│   └── PFCLI/          # pfcli executable: train-sustained, chat, overfit, benchmark, compare-baseline, scaling-report
├── Experiments/        # Standalone Swift package (pfresearch & phase experiment binaries)
├── Tests/              # 192 unit & integration tests across 5 XCTest suites
├── Docs/               # Bilingual phase reports (en/, tr/), vector diagrams/, research/ PDFs
├── Evidence/public/    # Sanitized structured JSON benchmark & shutdown evidence
├── Datasets/           # Provenance docs, LICENSES.md, manifests, builders, redistributable sample/
├── Examples/           # Reproducible CLI & Swift package usage examples
└── Scripts/            # Self-contained offline verification script
```

---

## 4. Phase 25 & Phase 26 Technical Milestones & Verified Results

Full experimental methodology, baselines, and negative results are documented in [`BENCHMARKS.md`](BENCHMARKS.md), [`Docs/en/PHASE_26_LARGE_SCALE_KNOWLEDGE_ACQUISITION_REPORT.md`](Docs/en/PHASE_26_LARGE_SCALE_KNOWLEDGE_ACQUISITION_REPORT.md), [`Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json`](Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json), and [`Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json`](Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json).

### 4.1 Verified Model Configurations

| Model | Trainable Parameters | Status |
|---|---:|---|
| `PFUnifiedNeuralArchitectureV1` | `874,425` | Trained research model (`Step 46,600`, `5.36 MB` cumulative exposure) |
| `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | Active production research model (`Step 176,382`, `264.05 MB` cumulative supervised exposure, `2.115` held-out BPB; preserved fallback & baseline) |
| `PFUnifiedNeuralArchitectureV3-10M-Delta` | `10,130,713` | Phase 28 Delta-Rule production candidate (`[256x128]` directional contraction memory, `13.67x–31.28x` Metal V3 kernel speedup, `8/9` readiness gates passed; see [`Docs/en/PHASE_28_DELTA_UNIFIED_INTELLIGENCE_REPORT.md`](Docs/en/PHASE_28_DELTA_UNIFIED_INTELLIGENCE_REPORT.md)) |
| `PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental` | `10,130,201` | Isolated Phase 27 Delta-Rule relational memory architecture (`7.26x` custom Metal kernel speedup, `56.25%` unseen 8-task reasoning exact match) |
| `PFRT-1B-Parallel-Dense-27L` | `1,020,836,616` | Registered parallel-scan architecture & runtime memory verification *(sustained pretraining not completed; distinct from planned `PFUnified-1B`)* |

### 4.2 Held-Out Bilingual Language Modeling & Phase 27 Semantic Conditioning

Phase 26 expanded the cleaned corpus to **`56,479,594` unique bytes (`53.86 MB`)** across **`10,280` documents**, and sustained pretraining to `Step 176,382` (`264.05 MB` exposure) reduced held-out test compression to **`2.115` BPB** (`2.090` BPB on Turkish). Phase 27 (`Docs/en/PHASE_27_SEMANTIC_CONDITIONING_REPORT.md`) added `Datasets/dialogue_phase27` (`1,599` verified concise bilingual trees), response-only complete-turn consolidation (`30%` dialogue / `70%` general replay), and register-resident Metal Delta-Rule relational memory (`M_t = M_{t-1}(I - β_t k_t k_t^T) + β_t v_t k_t^T`):

| Metric (`corpus_phase26/test`, Disjoint) | Phase 25 `874K` (`V1`) | Phase 26 `10M` (`Step 49,579`) | **Sustained `10M` (`Step 176,382`)** | **Phase 27 Consolidated `10M`** |
|---|---:|---:|---:|---:|
| Held-out test NLL (nats) | `2.4021` | `2.0792` | **`1.4662`** | **`1.4733`** |
| Bits per byte (BPB) | `3.465` | `3.000` | **`2.115`** *(TR `2.090`)* | **`2.126`** *(EN `2.071`, TR `2.117`)* |
| Byte-level perplexity | `11.05` | `8.00` | **`4.33`** | **`4.36`** |
| Top-1 / Top-5 next-byte accuracy | `35.55%` / `75.78%` | `40.23%` / `77.34%` | **`57.60%` / `85.19%`** | **`57.09%` / `84.77%`** |
| 104-Question Response NLL / `<EOS>` Rate | — | — | `1.8118` / `0.0%` | **`1.6065` / `24.0%`** |
| 160-Pair Controlled Q&A Memorization | — | — | `0.0%` | **`96.88%` (`155/160`, Learnability)** |
| 8-Task Unseen Reasoning (`48` trials) | — | `0.0%` (`0/40`) | `0.0%` (`0/48`) | **`41.67%` (Sel-V6) / `56.25%` (Delta)** |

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
*Locally reproduced test count on Apple Silicon M5*: **`192 / 192` passing tests** (`PFTrainingTests: 97`, `PFNeuralTests: 76`, `PFCoreTests: 7`, `PFByteEngineTests: 9`, `PFRuntimeTests: 3`).

---

## 6. Reproducible Usage (Zero Private Dependencies vs. Local Checkpoints)

### 6.1 Standalone Offline Training & Chat Quickstart (Runs Out-of-the-Box After Clone)
The root package builds only the core libraries and `pfcli`, whose focused command surface covers:
- **Core Workflows**: `train-sustained`, `chat`
- **Verification Utilities**: `overfit`, `benchmark`, `compare-baseline`, `scaling-report`, `help`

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

### 6.2 Repository-Grounded Learning Experiment

[`Datasets/repository_qa/`](Datasets/repository_qa/) contains 97 short programming Q&A records derived from documented public Swift types and methods in [SwiftCryptEngine](https://github.com/ChiefVenzox/SwiftCryptEngine) and [SwiftState](https://github.com/ChiefVenzox/SwiftState). Each record links to an exact source commit and file, carries MIT attribution, and belongs to a symbol-level train, validation, or test split (64/25/8). The [builder](Scripts/build_repository_qa.py) can regenerate the index from clean local checkouts. This is a small controlled learning experiment, not evidence of general Swift programming ability.

With the local Phase 26 corpus, Phase 28 QA corpus, and a compatible V3 checkpoint already present, continue training in a separate local checkpoint directory while retaining general-language replay:

```bash
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV3-10M-Delta \
  --offline \
  --repo-qa-index Datasets/repository_qa/qa_records_phase28.json \
  --repo-qa-share 0.75 \
  --replay-ratio 0.50 \
  --factual-qa-ratio 0.40 \
  --dialogue-ratio 0.05 \
  --context-task-ratio 0.05 \
  --learning-rate 0.00002 \
  --min-lr 0.000004 \
  --warmup-steps 10 \
  --initial-checkpoint Checkpoints/phase28_production_delta_10m/best_combined_validation \
  --checkpoint-dir Checkpoints/repository_qa_experiment \
  --max-steps 200 \
  --duration-seconds 600
```

The CLI reports repository-QA train and held-out validation NLL before and after training. Repository QA consumes the specified share of the factual-QA rows, balanced across the two source repositories; the general replay, dialogue, and contextual rows remain in the Phase 28 mixture. Research checkpoints and full corpora are local and are not part of the Git download.

In the [local pilot](Evidence/public/REPOSITORY_QA_LEARNING_PILOT.json), the balanced run reduced repository validation NLL from `1.8980` to `1.5205` after `2,200` steps, but greedy exact answers remained `0/64` on training and `0/25` on validation. A more concentrated run reduced repository NLL further but worsened general validation NLL. The model does not yet answer repository questions reliably.

### 6.3 Runtime Integration: SwiftState + SwiftCryptEngine

The separate [PFControlPlane](Integrations/PFControlPlane/README.md) package ([Türkçe](Integrations/PFControlPlane/README.tr.md)) uses
SwiftState to track the training process lifecycle and SwiftCryptEngine to verify
saved checkpoint SHA-256 hashes. Its `pfcontrol` executable starts `pfcli`, relays
stop signals, checks `<checkpoint-dir>/latest` after a run, and provides
`pfcontrol --help`, `pfcontrol status <checkpoint-dir>`, and
`pfcontrol resume <checkpoint-dir>` for inspecting and resuming interrupted runs. The V3
loader also verifies the saved hash before restoring weights. Build this optional
control layer with Swift 6.4; the core package remains Swift 6.0 / macOS 14.
The [Phase 28 post-integration report (Turkish)](Docs/tr/PHASE_28_REPOSITORY_LEARNING_AND_RUNTIME_INTEGRATION_REPORT.md)
records the measured learning result, runtime checks, and remaining acceptance limits.

### 6.4 Commands Requiring Local Phase 25 / Phase 26 Checkpoints & `53.86 MB` Corpus
Trained research checkpoints (`Checkpoints/phase26_production_10m`, `Checkpoints/phase25_unified_10m`) and the full `Datasets/corpus_phase26` shards are **excluded from Git** (see [`MODEL_CARD.md`](MODEL_CARD.md#8-checkpoint-families--publication-policy)). On a workstation containing the local Phase 26 artifacts:

```bash
# Interactive bilingual inference with <SYSTEM_CONTEXT> conditioning & dialogue turn formatting
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase26_production_10m/best_validation \
  --mode dialogue \
  --lang auto \
  --temperature 0.72 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 256

# Sustained 8-hour pretraining on 10.13M with Metal parallel scan & B=2, T=1024
caffeinate -dimsu .build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --duration-hours 8.0 \
  --optimizer metal-8bit \
  --learning-rate 2.5e-4 \
  --batch-size 2 \
  --chunk-size 1024 \
  --checkpoint-interval-mins 15 \
  --corpus-dir Datasets/corpus_phase26 \
  --checkpoint-dir Checkpoints/phase26_production_10m \
  --initial-checkpoint Checkpoints/phase26_production_10m/best_validation \
  --resume
```

### 6.5 Standalone Research & Experiment Package (`Experiments/`)
Historical phase suites (`phase5`–`phase28`), sampling batteries, post-training evaluators (`pfresearch`), and the 9 standalone phase audit/experiment binaries (`pfphase27audit`, `pfphase28math`, `pfphase28ar1`, `pfphase29`, `pfphase29ar1`–`pfphase29ar4`, `pfregressionaudit`) live in `Experiments/Package.swift` so they do not slow down default root builds. On a workstation with local research checkpoints:

```bash
# Build pfresearch and all 9 experiment executables
swift build --package-path Experiments

# Run a historical phase suite or post-training evaluator
swift run --package-path Experiments pfresearch phase26

# Run a standalone experiment binary
swift run --package-path Experiments pfphase27audit
```

---

## 7. Known Scientific Limitations

1. **No Coherent Conversation or Factual Reliability**: Generated English and Turkish text exhibits valid UTF-8 words, clauses, and vowel-harmonized suffixes with `0` `roff` artifacts (`11/12` EN and `9/12` TR language-consistent outputs), but does not yet produce reliable factual explanations or coherent multi-turn answers.
2. **Zero Contextual Reasoning Exact Match (`0 / 40`)**: Fails greedy exact-match associative recall, multi-KV binding, delayed retrieval across `64–256 B` distractors, entity tracking, and single-digit arithmetic, even though teacher-forced target NLL improved over Phase 25 on `9 / 10` tasks.
3. **Partial Single-Epoch Corpus Exposure (`10.1%`)**: Within the `12.65`-minute automated Phase 26 pretraining budget, the `10.13M` model observed `5.72 MB` of unique Phase 26 text out of `53.86 MB`; sustained multi-hour (`8h+`) pretraining is required to approach the `<= 2.10` BPB research milestone.
4. **Residual Bilingual Drift on Short Ambiguous Prompts**: Short single-word Turkish prompts (e.g., `"Osmanlı İmparatorluğu nedir?"`) can still drift into English Wikipedia-style continuations despite `<SYSTEM_CONTEXT>LANG=TR\n` conditioning.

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
