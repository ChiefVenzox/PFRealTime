# Phase 26 — Native Large-Scale Corpus Acquisition Engine

## 1. Architectural Purpose
`PFLargeScaleCorpusAcquisitionEngine` (`Sources/PFTraining/PFLargeScaleCorpusAcquisitionEngine.swift`) replaces Phase 25's in-memory `3.11 MB` corpus reconstructor with a native Swift 6 disk-backed acquisition, decompression, deduplication, and $O(1)$-memory shard indexing engine targeting `Datasets/corpus_phase26/`.

## 2. Core Capabilities Implemented
- **Native Resumable HTTP Range Networking**: Uses `URLSession` with `Range: bytes=<existing>-<cap>` headers and atomic/append file persistence under `Datasets/corpus_phase26/downloads/` so interrupted multi-megabyte transfers resume without restarting from byte `0`.
- **Streaming Native `zlib` Gunzip Decompression**: `streamGzipLines(fileURL:onLine:)` uses macOS `inflateInit2_(&strm, 15 + 32, ...)` over `64 KB` input buffers and `128 KB` output buffers to parse compressed multi-turn JSONL archives (`OpenAssistant/oasst1`) line-by-line without expanding full archives in RAM.
- **4 MB Indexed Disk Shards ($O(1)$ Host RAM)**: Cleaned UTF-8 documents are written sequentially into `train/shard_XXXX.utf8`, `validation/shard_XXXX.utf8`, and `test/shard_XXXX.utf8` (`4 MB` cap per shard), while raw documents are preserved separately under `raw/raw_shard_XXXX.utf8`. `Phase26DocumentRecord` stores `(shardRelativePath, byteOffsetInShard, cleanedByteCount)` so `readDocumentBytes` seeks directly via `FileHandle.seek(toOffset:)`.
- **Persistent Manifests & Progress Checkpoints**: Automatically serializes `manifest_phase26.json`, `records_phase26.json`, `source_registry_phase26.json`, `license_registry_phase26.json`, `quality_report_phase26.json`, `deduplication_report_phase26.json`, and `acquisition_progress.json`.

## 3. Measured Phase 26 Corpus Milestone Status (`corpus_phase26_v2`)

| Metric | Phase 25 Baseline | Phase 26 Measured (`corpus_phase26_v2`) | Classification |
|---|---:|---:|---|
| Raw bytes processed | `3,190,693 B` | `56,746,223 B` (`54.12 MB`) | Validated |
| Unique cleaned bytes retained | `3,114,547 B` (`2.97 MB`) | `56,479,594 B` (`53.86 MB`) | Validated (`>= 50 MB` milestone) |
| Unique documents retained | `269` | `10,280` | Validated |
| Train partition bytes (`8,759` docs) | `2,756,925 B` | `47,768,880 B` (`45.56 MB`) | Validated |
| Validation partition bytes (`758` docs) | `287,498 B` | `4,538,750 B` (`4.33 MB`) | Validated |
| Test partition bytes (`763` docs) | `70,124 B` | `4,171,964 B` (`3.98 MB`) | Validated |
| Combined SHA-256 digest | Preserved untouched | `179be6b751ea4339b4f401447fd79a42dc3566a84bd558b5e80a3323c9f9932f` | Validated |

`Datasets/corpus_phase25/` was verified completely unmodified (`corpusPhase25PreservedUnmodified = true`). Progressive milestones of `100 MB`, `250 MB`, `500 MB`, and `1 GB+` remain future data-scaling expansions supported by the same `4 MB` shard architecture.
