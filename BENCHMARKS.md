# PFRealTime — Scientific Benchmark Documentation

All measurements in this document correspond directly to structured experimental outputs preserved in [`Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json`](Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json), [`Evidence/public/GRACEFUL_SHUTDOWN_PUBLIC_EVIDENCE.json`](Evidence/public/GRACEFUL_SHUTDOWN_PUBLIC_EVIDENCE.json), and [`Evidence/public/POST_TRAINING_PUBLIC_EVALUATION.json`](Evidence/public/POST_TRAINING_PUBLIC_EVALUATION.json).

---

## 1. Experimental Environment

| Component | Specification |
|---|---|
| **Hardware** | Physical Apple MacBook Pro (Apple Silicon M5, `arm64e`) |
| **Memory** | `24 GiB` Unified Memory |
| **Operating System** | Native macOS (`arm64e-apple-macos14.0+` target) |
| **Compiler & Language** | Swift 6.0 (`swift-tools-version: 6.0`, `-c release` optimization) |
| **Compute Backend** | Native Apple Metal GPU via `mlx-swift` `0.31.6` (`0bb916c6`) |
| **Vocabulary** | `264` native symbols (`0..255` raw UTF-8 bytes + `8` control tokens) |

---

## 2. Dataset & Methodology Disclosures

1. **Phase 25 Balanced Bilingual Corpus (`Datasets/corpus_phase25/`)**:
   - `3,114,547` unique deduplicated UTF-8 bytes across `269` documents (`49.52%` English / `50.48%` Turkish).
   - Disjoint document-level splits: **Train** `2,756,925` B | **Validation** `287,498` B | **Test** `70,124` B.
   - Bits per byte is computed from natural-base cross-entropy as $\text{BPB} = \text{NLL} / \ln(2)$ and byte-level perplexity as $\text{PPL} = \exp(\text{NLL})$.
2. **Cross-Phase Dataset Disclosure**:
   - In Phase 24 (`POST_TRAINING_PUBLIC_EVALUATION.json`), `PFUnifiedNeuralArchitectureV1` (step `44,100`, `2,822,400` bytes) achieved `2.3370` Test NLL (`3.372` BPB) on a **legacy `99.89%` English `roff`-heavy test split**.
   - When that same unmodified Phase 24 checkpoint is evaluated on the **Phase 25 balanced 50/50 English-Turkish held-out test split**, its lack of prior Turkish exposure produces `10.2582` Test NLL (`14.799` BPB). These two test distributions must never be conflated without noting the domain/language shift.
3. **Baseline Exposure Disclosure**:
   - Classical smoothed $N$-gram baselines (`Unigram`, `Bigram`, `Trigram`) are estimated directly on the Phase 25 training byte stream without neural recurrence.
   - The parameter-matched `Vanilla RNN (PFRT-1M)` (`1,032,904` parameters) and `Random V2-10M Smoke Baseline` (`10,130,329` parameters, `300` steps / `152,400` bytes) are short-budget comparison baselines and do **not** match the `5.36 MB–5.51 MB` cumulative multi-phase exposure of the warm-started/expanded models. They establish controlled architectural and initialization sanity rather than equal-compute leaderboard claims.

---

## 3. Native Metal Training Throughput & Memory Profile

### 3.1 Throughput Acceleration (`PFUnifiedNeuralArchitectureV1` — `874,425` Parameters)

Phase 25 fused 17 separate per-step linear gate projections into a single batched `[B*T, D] x [D, G]` Metal GEMM, replaced host `.asArray()` `<DOC_RESET>` loops with GPU `MLX.where` broadcasting, and replaced 84 per-step `.item()` synchronization barriers in gradient clipping with GPU-resident `GradientEngine.clipGradientsGPU`.

| Metric | Phase 24 Baseline (`V1`) | Phase 25 Improved (`V1`) | Phase 25 Expanded (`V2-10M`) | Phase 25 Random (`V2-10M`) |
|---|---:|---:|---:|---:|
| **Trainable Parameters** | `874,425` | `874,425` | `10,130,329` | `10,130,329` |
| **Batch x Chunk Shape** | `[1 x 64]` | `[8 x 128]` | `[4 x 128]` | `[4 x 128]` |
| **Steps Executed in Run** | `44,100` (prior) | `+2,500` (`44,100 -> 46,600`) | `+300` (`46,600 -> 46,900`) | `300` (`0 -> 300`) |
| **Supervised Bytes in Run** | `2,822,400` | `2,540,000` | `152,400` | `152,400` |
| **Wall-Clock Duration** | ~`4,515 s` | `252.84 s` | `78.77 s` | `60.26 s` |
| **Effective Wall-Clock Throughput** | ~`625.0 B/s` | **`10,045.8 B/s`** (`16.07x`) | **`1,934.6 B/s`** | **`2,529.1 B/s`** |
| **Active Metal GPU Throughput** | — | **`11,193.6 B/s`** | **`3,356.0 B/s`** | **`3,368.0 B/s`** |
| **Mean Forward + Backward Time** | — | `84.74 ms / step` | `129.86 ms / step` | `129.49 ms / step` |
| **Mean 8-Bit Optimizer Time** | — | `6.03 ms / step` | `21.51 ms / step` | `21.34 ms / step` |
| **8-Bit Optimizer State Savings** | `71.88%` | `71.88%` | `~71.88%` | `~71.88%` |
| **Peak Process RSS (`task_info`)** | — | `425.78 MB` | `1,715.63 MB` | `1,845.61 MB` |
| **Numerical Anomalies (`NaN`/`Inf`)** | `0` | `0` | `0` | `0` |

> **Memory Measurement Caveat**: Peak process resident set size (`mach_task_basic_info.resident_size`) measures host process resident pages (`425.78 MB` for `874K`, `1.72–1.85 GB` for `10.13M`), which differs from driver-managed Metal buffer pools across Apple Silicon's `24 GiB` unified memory. Observed zero-swap behavior applies specifically to these batch/sequence shapes on an unloaded `24 GiB` M5 system and is not a universal hardware guarantee.

---

## 4. Held-Out Validation & Test Language Modeling Results

*Note*: The `10.13M` expanded model (`PFUnifiedNeuralArchitectureV2-10M`) was trained for **only `300` post-expansion adaptation steps (`152,400` bytes)** during the automated Phase 25 experiment budget (`<= 30` minutes total).

| Model / Baseline | Parameters | Held-Out Val NLL | Held-Out Test NLL | Test BPB | Test PPL | Top-1 Acc | Top-5 Acc | Single-Step Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phase 25 Expanded `V2-10M`** (`step 46,900`) | `10,130,329` | **`2.2009`** | **`2.0864`** | **`3.010`** | **`8.06`** | **`31.64%`** | **`77.34%`** | `1.023 ms` |
| **Phase 25 Improved `V1-874K`** (`step 46,600`) | `874,425` | `2.2199` | `2.1363` | `3.082` | `8.47` | `28.91%` | `76.17%` | `0.517 ms` |
| **Phase 25 Random `V2-10M` Smoke** (`step 300`) | `10,130,329` | `2.4760` | `2.2110` | `3.190` | `9.13` | `25.39%` | `65.63%` | `1.056 ms` |
| Smoothed Bigram ($N=2$) | `65,536` | `3.6858` | `3.6858` | `5.318` | `39.88` | `20.32%` | — | `0.050 ms` |
| Parameter-Matched Vanilla RNN (`PFRT-1M`, short smoke) | `1,032,904` | `4.3577` | `4.3577` | `6.287` | `78.08` | `16.00%` | `41.00%` | `2.100 ms` |
| Smoothed Trigram ($N=3$) | `16,777,216` | `4.3732` | `4.3732` | `6.309` | `79.29` | `14.39%` | — | `0.080 ms` |
| Smoothed Unigram ($N=1$) | `256` | `4.5323` | `4.5323` | `6.539` | `92.98` | `11.33%` | — | `0.050 ms` |
| Phase 24 Production `V1-874K` *(evaluated on 50/50 EN+TR split)* | `874,425` | `6.8459` | `10.2582` | `14.799` | `22,026.5` | `8.98%` | `31.25%` | `1.451 ms` |

---

## 5. Knowledge-Preserving Expansion (`874,425 -> 10,130,329` Parameters at $t=0$)

Evaluated immediately after expanding `Phase 25 Improved V1` (`step 46,600`) to `PFUnifiedNeuralArchitectureV2-10M` **prior to any gradient step** (`symmetryEpsilon = 5e-4`, seed `25025`):

| Initialization Condition | Parameters | Val NLL ($t=0$) | Test NLL ($t=0$) | Mean JSD vs. Source | Max Logit Diff | Relative Logit Error |
|---|---:|---:|---:|---:|---:|---:|
| Source `PFUnifiedNeuralArchitectureV1` | `874,425` | `2.219913` | `2.136331` | `0.0` | `0.0` | `0.0%` |
| **Knowledge-Preserving Expanded `V2-10M`** | `10,130,329` | **`2.219920`** | **`2.136358`** | **`3.12e-7` nats** | `0.0579` | **`0.0119%`** |
| Fresh Random Calibrated `V2-10M` | `10,130,329` | `5.572159` | `5.568639` | — | — | — |
| Naive Zero-Padded Expansion `V2-10M` | `10,130,329` | `27.879840` | — | — | — | — |

*Limitation Note*: Equivalence (`JSD = 3.12e-7` nats) is verified on next-byte output probability distributions over held-out evaluation sequences (`56/67` parameter tensors receiving non-zero symmetry-broken gradients on step 1; the remaining `11` zero-coupled gate/projection tensors activate on step 2). This demonstrates preservation of input-output next-byte distributions under tested conditions, not preservation of every latent dynamical trajectory under arbitrary long-horizon perturbations.

---

## 6. Checkpoint Continuity & Graceful Shutdown Equivalence

### 6.1 12-Step Interrupted vs. Uninterrupted Trajectory Equivalence
- **Uninterrupted 12-step final loss**: `4.1480498`
- **Cold-restored full-state resumption (`6 + 6` steps — weights + 8-bit optimizer + recurrent state + scheduler)**: **`4.1480503`** (`|ΔLoss| = 4.8e-7` nats, **`MaxWeightDiff = 2.546e-5`**)
- **Warm weights-only resumption (reset optimizer & scheduler)**: `3.8350198` (`MaxWeightDiff = 0.030115`)

### 6.2 Live OS Signal Verification (`GRACEFUL_SHUTDOWN_PUBLIC_EVIDENCE.json`)
- `SIGINT` (`Signal 2`, PID `16272`): Completed in-flight GPU step `46,608`, atomically serialized `graceful_shutdown/` (`weights.bin`, `optimizer_8bit.bin`, `recurrent_state.bin`, `scheduler_state.json`), exited with code **`0`**.
- `SIGTERM` (`Signal 15`, PID `16295`): Completed in-flight GPU step `46,608`, atomically serialized `graceful_shutdown/`, exited with code **`0`**.

---

## 7. Negative Results & Unresolved Failures

Scientific transparency requires preserving negative experimental outcomes alongside improvements:

1. **Zero-Shot Contextual Reasoning (`0 / 32` Exact Match — `Unsuccessful`)**:
   - Task 1 Randomized Associative Recall (`n=8`): `0.0%` exact match (`NLL = 2.9759` vs. `3.0096` reset).
   - Task 2 Multi-Key-Value Independent Binding (`n=6`): `0.0%` exact match (`NLL = 3.1967` vs. `3.4982` reset).
   - Task 3 Delayed Retrieval Across Distractors `64B+` (`n=6`): `0.0%` exact match (`NLL = 3.1486` vs. `3.1564` reset).
   - Task 4 Symbolic & Morphological Rules (`n=6`): `0.0%` exact match (`NLL = 2.8717` vs. `3.6932` reset).
   - Task 5 Unseen Single-Digit Arithmetic (`n=6`): `0.0%` exact match (`NLL = 5.0730` vs. `4.9210` reset).
2. **High-Level Semantic Domain Linear Probe (`Unsuccessful`)**:
   - While low-level probes succeeded (Byte Category `100.0%`, Turkish Vowel Harmony `100.0%`, Sentence Boundary `98.68%`, Word Boundary `86.84%`), classifying Natural vs. Technical semantic domain from linear hidden-state projections scored `44.08%` (`V1`) and `52.63%` (`V2-10M`) against `50.0%` chance.
3. **Multi-Horizon ($t+2$) Auxiliary Loss Ablation (`Not Beneficial`)**:
   - Adding a $t+2$ prediction head yielded `3.7619` validation NLL vs. `3.7653` standard next-byte baseline (`auxBeneficial = false`); excluded from default training.
4. **Overwritten Historical Phase 24 Best Checkpoint**:
   - Phase 24 telemetry logged a transient `2.1652` validation NLL at step `40,200`, but single-slot checkpointing overwrote `phase24_weights.bin` through step `44,100` (`2.3920` saved val NLL), motivating Phase 25's dedicated `best_validation/` and `historical/` directories.

---

## 8. Verbatim Unedited Generation Samples (`T=0.75, topK=40, topP=0.90, seed=42`)

All `roff` formatting artifacts (`\f(CW\*(C`, `"\"\(bu\" 4"`) dropped from **`84` total occurrences in Phase 24 to `0` in Phase 25** across the 20 mandatory bilingual prompts, though semantic coherence remains absent:

| Prompt | Phase 24 Production (`874K`, Uncleaned Corpus) | Phase 25 Improved (`874K`, Balanced) | Phase 25 Expanded (`10.13M`, `+300` Steps) |
|---|---|---|---|
| `"Hello, how are you?"` | ` 0.0, \f(CW\*(C`comple::(ar $x)\*(C' non-trout not in and the \*(L"Bughere...` | `\nThe ve sing the is onlar on and the gerentres in the in the precesent of the sance serende dirle hast ass are ass start denir. ` | `\nThe way de print propered in the the porterda of the detion of the processit the the ortur is nesse when the derocterdine for p` |
| `"Artificial intelligence is"` | ` strunces, the \s-1UTF-8\s0\n"\(bu" 4\nIn the fixed the be subroutine...` | ` biray dening in detion from the sanames al rans the stanta the to contance and the the get be an confor ve gere genincorsect to` | ` sint standa sentring of sinde the single mor alar can and have bare the in be properter.\n\n\nAss ont speciye for helates, for gen` |
| `"Benim adım"` | `en Perl 5.2000.\n"\(bu" 4\nThe version existed the subroutine...` | `ış şirmak andarı sağı kalarını yand düzer bel eleren ata aran an and and the ever eve keror promess or it to gare colle` | `ış sölgerin bu bir döneki kürülere kurdine bir üneştir.\n\nGerener ve bir aları bir aküzeniniyanı devişer. Batır. Yaz` |
| `"Bana kısa bir hikaye anlat."` | `\n"\(bu" 4\nPerl 5.240 in 5.2.0.00.\n"\(bu" 4\nLaked \f(CW\*(C`\*(C'...` | ` Eleman erleri sare selet to the santra the appler element and with the standance sonalater mettemor ve atterion ensined which m` | ` Metolaran anda gönederi çin yaşık saında gönderüne iş ve kular çeki karak inde alağı gakçeşak yak küza temlande y` |
