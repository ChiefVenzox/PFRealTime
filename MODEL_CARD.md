# Model Card — PFRealTime (`v0.1.0-alpha`)

## 1. Overview & Scientific Positioning

**PFRealTime** is an independent, experimental, non-Transformer neural language modeling architecture developed from scratch in Swift 6 with native Apple Metal GPU acceleration (`MLX-Swift`).

> **Explicit Capability Disclosure**:
> PFRealTime is currently an experimental byte-level neural language modeling system. It cannot reliably generate coherent factual responses, follow instructions, perform symbolic reasoning, or sustain meaningful conversation.

Improved byte-level negative log-likelihood (`2.0864` nats / `3.010` bits per byte) and morphological pattern acquisition demonstrate statistical sequence compression, **not** semantic comprehension or general intelligence.

---

## 2. Model Variants & Exact Parameter Counts

| Model Identifier | Family | Trainable Parameters | Embedding ($D$) | Recurrent Bands | Associative Matrix | Hierarchical Stages | Status |
|---|---|---:|---:|---|---|---:|---|
| `PFUnifiedNeuralArchitectureV1` | Unified | `874,425` | `256` | `4` (`4 x 64`) | `64 x 64` | `192 -> 288 -> 384` | Trained research model (`Step 46,600`) |
| `PFUnifiedNeuralArchitectureV2-10M` | Unified | `10,130,329` | `512` | `5` (`5 x 256`) | `128 x 256` | `768 -> 1152 -> 1536` | Trained research model (`Step 46,900`, expanded from V1) |
| `PFRT-1B-Parallel-Dense-27L` | Parallel Dense | `1,020,836,616` | `2048` | `27` stacked layers | — (`4608` affine state) | `4608` | Registered architecture & runtime memory verification *(sustained pretraining not completed)* |

*Note*: The existing `PFRT-1B-Parallel-Dense-27L` (`1,020,836,616` parameters) is a 27-layer affine parallel-scan architecture verified for memory/runtime instantiation (`~11.09 GB` peak RSS on 24 GiB M5). The planned `PFUnified-1B` (`1,020,836,616` parameters) is a future unified architecture roadmap target (`ROADMAP.md`) and has **not** yet been implemented or pretrained.

---

## 3. Training Objectives

- **Primary Objective**: Autoregressive next-byte cross-entropy over the `264`-symbol native byte vocabulary (`0..255` UTF-8 bytes + `8` explicit control symbols: `<PAD>=256`, `<EOS>=257`, `<DOC_RESET>=258`, `<REVISION>=259`, `<GENERATE>=260`, `<USER_TURN>=261`, `<ASSISTANT_TURN>=262`, `<SYSTEM_CONTEXT>=263`).
- **Document Boundary Isolation**: `<DOC_RESET>` (`258`) zeroes multi-band recurrent vectors and associative matrix memory at document boundaries via GPU-side masking.
- **Dialogue Response Masking**: Optional `lossMask` (`PFDialogueLearningPipeline`) conditions recurrent state on `<USER_TURN>` inputs (`mask = 0`) while applying gradient supervision strictly to `<ASSISTANT_TURN>` responses and `<EOS>` (`mask = 1`).
- **Ablated Auxiliary Objective**: Multi-horizon ($t+2$) auxiliary prediction was evaluated (`3.7619` vs. `3.7653` baseline validation NLL) and disabled (`multiHorizonAuxWeight = 0.0`) after showing negligible benefit.

---

## 4. Training Datasets, Language Balance & Exposure

### Phase 25 Cleaned Bilingual Corpus (`Datasets/corpus_phase25/`)
- **Unique Deduplicated Size**: `3,114,547` bytes (`2.97 MB`) across `269` documents (`210,292` `roff`/`pod2man`/HTML macros stripped from `20.12 MB` raw candidates).
- **Language Distribution**: English `49.52%` (`1,542,235` bytes) | Turkish `50.48%` (`1,572,312` bytes).
- **Physical Domain Shares**: Technical `34.18%` (`1,064,672` B), General `25.65%` (`798,798` B), Scientific `20.72%` (`645,315` B), Literature `14.17%` (`441,428` B), Mathematics `5.01%` (`156,157` B), Conversational Dialogue `0.26%` (`8,177` B).
- **Disjoint Partitions**: Train `2,756,925` B | Validation `287,498` B | Test `70,124` B.
- **Unique vs. Cumulative Exposure**:
  - `Phase 24 Production V1`: `2,822,400` cumulative supervised bytes (`44,100` steps on legacy `99.89%` English `roff`-heavy corpus).
  - `Phase 25 Improved V1`: `+2,540,000` supervised bytes (`+2,500` `[8 x 128]` steps -> step `46,600`; `5,362,400` cumulative bytes; `1,669,215` unique bytes exposed in Phase 25).
  - `Phase 25 Expanded V2-10M`: Expanded at $t=0$ from step `46,600` + `152,400` post-expansion supervised bytes (`+300` `[4 x 128]` steps -> step `46,900`; `5,514,800` cumulative bytes).

---

## 5. Evaluation Methodology & Headline Results

Evaluated on disjoint held-out bilingual validation and test splits (`Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json`):

| Metric | Improved 874K (`V1`) | Expanded 10.13M (`V2-10M`) | Random 10.13M Smoke (`300` steps) |
|---|---:|---:|---:|
| Held-Out Validation NLL (nats) | `2.2199` | `2.2009` | `2.4760` |
| Held-Out Test NLL (nats) | `2.1363` | `2.0864` | `2.2110` |
| Held-Out Test Bits per Byte (BPB) | `3.082` | `3.010` | `3.190` |
| Byte-Level Perplexity | `8.47` | `8.06` | `9.13` |
| Top-1 Next-Byte Accuracy | `28.91%` | `31.64%` | `25.39%` |
| Top-5 Next-Byte Accuracy | `76.17%` | `77.34%` | `65.63%` |

### Representation Probing & Contextual Reasoning
- **Linear Representation Probes** (`604` train / `304` test hidden states): Structural Byte Category `100.0%` (`V1`), Turkish Vowel Harmony `100.0%` (`V1` & `V2-10M`), Sentence Boundary `98.68%`, Next-Byte Word Boundary `86.84%` (`V2-10M`), Language Identity `78.62%` (`V1`), High-Level Semantic Domain `44.08%–52.63%` *(near `50%` chance — unsuccessful)*.
- **Zero-Shot Contextual Reasoning Suite** (`5` synthetic tasks: randomized associative recall, multi-KV binding, `64B+` delayed retrieval across distractors, symbolic/morphological rules, unseen single-digit arithmetic): **`0` correct exact-match answers out of `32` trials (`0.0%`)**.

---

## 6. Intended Use & Out-of-Scope Use

### Intended Use
- Academic and independent machine-learning research on stateful non-Transformer neural architectures, multi-timescale recurrent dynamics, tokenizer-free byte-level modeling, GPU-resident quantized optimization, and function/knowledge-preserving model growth on Apple Silicon.

### Out-of-Scope Use
- Production conversational assistants, factual question answering, code generation, medical/legal/financial advice, safety-critical decision systems, or any deployment expecting reliable instruction following or truthful world knowledge.

---

## 7. Known Limitations & Potential Risks

1. **Emergent Lexical Stage Only**: Generated samples contain valid UTF-8 words and morphological suffixes with zero `roff` formatting noise (`84 -> 0` artifacts across 20 prompts), but lack coherent multi-sentence syntax and factual accuracy.
2. **Bilingual Code-Switching**: Equal 50/50 English-Turkish scheduling with only `300` post-expansion steps on `V2-10M` frequently transitions between English and Turkish mid-generation (`5/10` Turkish prompts).
3. **Small Unique Corpus (`2.97 MB`) & Dialogue Scarcity (`8,177` B)**: Insufficient unique text volume for `10.13M` parameters over multi-hour runs without corpus expansion; multi-epoch training carries verbatim memorization risk on small partitions.
4. **Apple Silicon Platform Coupling**: Validated exclusively on macOS 14+ with Apple Silicon (`arm64`) and Metal GPU via `MLX-Swift` `0.31.6`.

---

## 8. Checkpoint Families & Publication Policy

**Model weights, optimizer states, and recurrent states are preserved locally and are NOT uploaded in `v0.1.0-alpha`** pending complete review of training-corpus redistribution and memorization properties. Do not load unverified third-party binary `.bin` files.

| Checkpoint Family | Architecture | Params | Step | Cumulative Exposure | Weights File Size | Weights SHA-256 |
|---|---|---:|---:|---:|---:|---|
| **Phase 24 Production 874K** (`Checkpoints/phase24_sustained_production`) | `PFUnifiedNeuralArchitectureV1` | `874,425` | `44,100` | `2,822,400` B | `11,364,458` B | `32d432e4503b4ca3e1f118e8948e18b709cf75540e74abc0c037a23973375f39` |
| **Phase 25 Improved 874K (`best_validation`)** (`Checkpoints/phase25_improved_874k/best_validation`) | `PFUnifiedNeuralArchitectureV1` | `874,425` | `46,600` | `5,362,400` B | `11,364,458` B | `17be6a61fae5faf2d0b859e0b1ef51981f2c71abb37f9782b03945d386df6806` |
| **Phase 25 Improved 874K (`latest`)** (`Checkpoints/phase25_improved_874k/latest`) | `PFUnifiedNeuralArchitectureV1` | `874,425` | `46,600` | `5,362,400` B | `11,364,458` B | `8a2d19b1b1c2dc8d021e1fa4b8e117c136fb0f80c36c2dbdd8df739a2247e705` |
| **Phase 25 Expanded 10M (`best_validation`)** (`Checkpoints/phase25_unified_10m/best_validation`) | `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | `46,900` | `5,514,800` B | `131,688,309` B | `312006651c78beea0bfcd88f3204e0572ce9e2498caf640e197aece3c7f55b18` |
| **Phase 25 Expanded 10M (`latest`)** (`Checkpoints/phase25_unified_10m/latest`) | `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | `46,900` | `5,514,800` B | `131,688,309` B | `787a53c9c05f363c0b27685a53b8fc03ac36ba7aa351348bd492aece744bbcf5` |
| **Phase 25 Random 10M Smoke Baseline** *(ephemeral benchmark run)* | `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | `300` | `152,400` B | In-memory smoke run | Recorded in `PHASE_25_PUBLIC_EVIDENCE.json` |

### Local Checkpoint Loading Command (When Present Locally)
```bash
swift run -c release pfcli chat \
  --checkpoint-dir Checkpoints/phase25_unified_10m/best_validation \
  --mode user_input_only \
  --temperature 0.75 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 256
```
