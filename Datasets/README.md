# PFRealTime — Dataset Documentation & Reproducibility Policy

PFRealTime trains tokenizer-free neural architectures directly over raw UTF-8 byte streams (`264`-symbol native vocabulary: raw bytes `0..255` plus `8` explicit control symbols).

In accordance with open-source licensing and repository size discipline, **full multi-megabyte training corpora are preserved locally and excluded from Git history**. Instead, this directory publishes:

1. **Dataset Documentation & Licensing**: [`README.md`](README.md) and [`LICENSES.md`](LICENSES.md).
2. **Cryptographic Corpus Manifests**:
   - [`manifest_phase25_public.json`](manifest_phase25_public.json): Sanitized manifest of the Phase 25 balanced bilingual corpus.
   - [`manifest_phase21.json`](manifest_phase21.json), [`manifest_phase17.json`](manifest_phase17.json), [`manifest_phase16.json`](manifest_phase16.json): Historical phase manifests documenting corpus evolution.
3. **Native Swift Dataset Builders & Preprocessors**:
   - [`PFNativeCorpusReconstructor.swift`](../Sources/PFTraining/PFNativeCorpusReconstructor.swift): Format classifier, deep `roff`/`pod2man`/HTML macro stripper, language/domain classifier, exact SHA-256 + 6-shingle MinHash deduplicator, and optional polite Wikimedia `CC-BY-SA-4.0` harvester.
   - [`PFAdaptiveCorpusScheduler.swift`](../Sources/PFTraining/PFAdaptiveCorpusScheduler.swift): Deficit-weighted `(language, domain)` streaming scheduler with `<DOC_RESET>` (`258`) injection and deterministic state snapshots.
   - [`PFDialogueLearningPipeline.swift`](../Sources/PFTraining/PFDialogueLearningPipeline.swift): Native turn-boundary encoder (`<USER_TURN> = 261`, `<ASSISTANT_TURN> = 262`, `<EOS> = 257`) with response-only loss masking.
   - Standalone corpus generation utilities: [`generate_corpora.swift`](generate_corpora.swift), [`generate_natural_corpus.swift`](generate_natural_corpus.swift), [`build_genuine_natural_corpus.swift`](build_genuine_natural_corpus.swift), [`build_phase21_corpus.swift`](build_phase21_corpus.swift).
4. **Legally Redistributable Bilingual Samples**:
   - [`sample/`](sample/): Disjoint `train/`, `validation/`, and `test/` UTF-8 text partitions authored originally for PFRealTime (`Apache-2.0` / `CC0-1.0`), enabling zero-dependency unit testing and quickstart verification immediately after `git clone`.
   - [`controlled_10kb.txt`](controlled_10kb.txt) and [`natural_corpus_100kb.txt`](natural_corpus_100kb.txt): Compact procedural and bilingual natural-prose baselines for single-batch overfitting and smoke benchmarks.

---

## Phase 25 Cleaned Bilingual Corpus Summary

During Phase 25, `20,120,677` raw bytes (`20.12 MB`) of candidate material were audited, stripping **`210,292`** `roff`/`pod2man`/HTML/boilerplate formatting macros (`17,006,130` bytes of formatting bloat and redundant changelogs removed) and rejecting `32` exact SHA-256 duplicates, `253` near-duplicates (6-shingle MinHash), and `11` low-quality/corrupt documents.

| Metric | Verified Value |
|---|---:|
| **Cleaned Unique Corpus Size** | `3,114,547` bytes (`2.97 MB`) |
| **Unique Deduplicated Documents** | `269` (`156` cleaned legacy + `113` open-license expanded) |
| **English Share** | `49.52%` (`1,542,235` bytes) |
| **Turkish Share** | `50.48%` (`1,572,312` bytes) |
| **Train / Validation / Test Splits** | `2,756,925` B / `287,498` B / `70,124` B |

### Physical Domain Byte Distribution vs. Scheduler Target Mixture

| Domain | Unique Physical Bytes | Physical Share | Scheduler Target Weight |
|---|---:|---:|---:|
| Technical | `1,064,672` | `34.18%` | `15.0%` |
| General / Encyclopedic | `798,798` | `25.65%` | `25.0%` |
| Scientific | `645,315` | `20.72%` | `15.0%` |
| Literature | `441,428` | `14.17%` | `15.0%` |
| Mathematics | `156,157` | `5.01%` | `10.0%` |
| Conversational Dialogue | `8,177` | `0.26%` | `20.0%` |

> **Scientific Transparency Note**: Physical unique conversational dialogue in Phase 25 comprises **`8,177` unique bytes** (`0.26%` of unique storage) despite receiving a `20.0%` target sampling weight in `PFAdaptiveCorpusScheduler`. Repeated training passes over small partitions are tracked explicitly as *cumulative supervised exposure* (`5,514,800` bytes) and are never misrepresented as unique corpus volume.

---

## Reproducing Local Dataset Preparation

### 1. Offline Reproducible Quickstart Corpus (Zero Network Access)
```bash
swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --max-steps 25 \
  --duration-seconds 20 \
  --corpus-dir Datasets/local_quickstart_corpus \
  --checkpoint-dir Checkpoints/local_quickstart \
  --offline
```

### 2. Full Phase 25 Bilingual Corpus Reconstruction (Requires Network for Wikimedia CC-BY-SA-4.0 Extracts)
Running `pfcli train-sustained` without `--offline` invokes `PFNativeCorpusReconstructor.reconstructFullPhase25Corpus(fetchWikimediaArticles: true)`, cleaning local technical/prose sources, fetching English and Turkish Wikimedia plain-text extracts under polite rate-limiting, applying SHA-256 and 6-shingle MinHash deduplication, and writing deterministic `train` / `validation` / `test` splits plus `manifest_phase25.json` under `Datasets/corpus_phase25/`.
