# PFRealTime — Pre-Phase Storage Audit, Forensic Attribution & Safe Consolidation Plan

**Audit Mode:** Strictly Read-Only Forensic Investigation (`0` files deleted, modified, quantized, or moved)  
**Consolidation Execution Status:** `PENDING_EXPLICIT_DEVELOPER_APPROVAL`  
**Audit Timestamp:** `2026-11-29T21:43:33Z` (`2026-11-30T00:43:33+03:00`)  
**Machine-Readable Evidence Manifests:**
- `Evidence/storage_audit/STORAGE_INVENTORY.json`
- `Evidence/storage_audit/DUPLICATE_FILE_GROUPS.json`
- `Evidence/storage_audit/CHECKPOINT_INTEGRITY_MANIFEST.json`
- `Evidence/storage_audit/DATASET_REFERENCE_MANIFEST.json`
- `Evidence/storage_audit/SAFE_CLEANUP_PROPOSAL.json`
- `Evidence/storage_audit/FUTURE_STORAGE_POLICY.md`

---

## 1. Executive Summary & Exact Root Cause of the 202 GB Footprint

A read-only kernel-level filesystem, APFS extent (`F_LOG2PHYS_EXT` + `getattrlist` `ATTR_CMNEXT_PRIVATESIZE` / `EF_MAY_SHARE_BLOCKS`), and cryptographic `SHA-256` + streaming `memcmp` audit was conducted across all **`61,817` project entries** (`57,803` regular files, `3,961` subdirectories, `53` symbolic links) in `/Users/hakankaba/Desktop/PFRealTime`.

### Headline Storage Measurements
| Metric | Exact Bytes | Decimal (`GB` / `MB`) | Binary (`GiB` / `MiB`) |
| :--- | ---: | ---: | ---: |
| **APFS Volume Total Capacity (`/dev/disk3s1`)** | `994,610,155,520` | `994.61 GB` | `926.30 GiB` |
| **APFS Volume Currently Used** | `590,522,093,568` | `590.52 GB` | `549.97 GiB` |
| **APFS Volume Available Capacity** | `404,088,061,952` | `404.09 GB` | `376.34 GiB` |
| **PFRealTime Apparent / Logical Size (`sum(st_size)`)** | **`202,101,341,934`** | **`202.10 GB`** | **`188.22 GiB`** |
| **PFRealTime POSIX Block Allocation (`du` / `st_blocks*512`)** | **`202,128,900,096`** | **`202.13 GB`** | **`188.25 GiB`** |
| **PFRealTime Exact Physical NVMe Allocation (`F_LOG2PHYS_EXT` union)** | **`168,101,675,008`** | **`168.10 GB`** | **`156.56 GiB`** |
| **Intra-Project APFS Copy-on-Write Shared Clone Footprint** | **`34,027,225,088`** | **`34.03 GB`** | **`31.69 GiB`** |

### Why PFRealTime Reached `202.10 GB` Logical (`168.10 GB` Physical)
Three compounding mechanisms explain **`99.78%`** of the repository size:
1. **Repeated Full-Tree `backups/` Copies (`170,184,569,234 B` = `170.18 GB` logical / `84.21%` of total; `136.21 GB` exclusive physical NVMe blocks)**:
   - After Phase 16 created ~`15.85 GB` of large scaling checkpoints (`PFParallelState-1B` `4.08 GB x 2`, `PFParallelState-500M` `2.04 GB x 2`, `124M` `0.51 GB x 2`, `50M` `0.20 GB x 8`), **seven consecutive baselines (`phase17_baseline` through `phase23_baseline`)** copied the entire `Checkpoints/` directory using non-cloning `cp -R` (`7 x ~15.95 GB = 111.68 GB` of independent physical SSD blocks).
   - Two later baselines (`phase26_sustained_baseline` = `9.66 GB` and `phase27_baseline` = `10.98 GB`) copied `Checkpoints/phase26_production_10m` (including all `58` rolling `historical/step_*` snapshots) via non-cloning copies (`+20.64 GB` physical).
   - Two Phase 25 backups (`phase25_baseline` = `17.01 GB` and `phase25_pre_publication_backup` = `17.01 GB`) used APFS copy-on-write cloning (`cp -c`), adding **`34.02 GB` to logical/`du` size** while sharing the exact same physical NVMe blocks as `Checkpoints/` (`0.0013 GB` exclusive physical overhead).
2. **Unbounded Rolling `historical/step_*` Snapshots in Phase 26 (`8,967,892 KiB` = `9.18 GB` in `Checkpoints/` alone, x3 with `phase26/27` backups = `27.55 GB`)**:
   - `Checkpoints/phase26_production_10m/historical/` retained `58` periodic full-state bundles (`~154.7 MB` each) without a rolling retention window.
3. **`3.25x` Binary Property List (`bplist00`) Serialization Amplification in Phases 21–28 (`13.00 B/param` vs `4.00 B/param`)**:
   - Encoding `[String: [Float]]` via `PropertyListSerialization` boxed each scalar `Float` into a `5`-byte `CFNumber` object + `4`-byte array ref + `4`-byte offset-table entry = **`13 bytes/parameter`**, inflating every `10.13M` `weights.bin` from `40.52 MB` to **`131.69–131.70 MB`** (`3.2499x`).

---

## 2. Complete Filesystem Inventory (`Section 3`)

- **Regular Files**: `57,803` (`202,101,340,956 B` logical)
- **Directories**: `3,961` subdirectories (`3,962` including project root)
- **Symbolic Links**: `53` (`978 B` logical; **`0` point outside `/Users/hakankaba/Desktop/PFRealTime`**; `4` valid SPM symlinks + `49` duplicate conflict symlinks `.build/debug 2..38` and `.build/release 2..13`)
- **Hidden Directories (`10`)**: `.build`, `.git`, `.github`, plus `.git`/`.github` inside `.build/checkouts/{mlx-swift,swift-argument-parser,swift-numerics}`
- **Hard Links (`st_nlink > 1`)**: **`0`**
- **Sparse Files**: **`0`**
- **APFS Transparently Compressed Files (`UF_COMPRESSED`)**: **`272`** (all inside `.build/` SDK/toolchain caches)
- **APFS Block-Sharing Files**: `16,595` kernel `EF_MAY_SHARE_BLOCKS` files; **`13,655` intra-project APFS clone files across `4,610` shared physical extent groups** (`34,027,225,088 B` physical savings)
- **Modification Timestamp Span**: `2026-11-21T09:17:37Z` → `2026-11-29T09:49:11Z`

### Top 20 Largest Directories (of Top 50 in `STORAGE_INVENTORY.json`)
| Rank | Directory Path | Inclusive Logical Bytes | Inclusive Physical NVMe Bytes | Recursive Files |
| :---: | :--- | ---: | ---: | ---: |
| 1 | `backups` | `170,184,569,234` (`170.18 GB`) | `153,228,902,400` (`153.23 GB`) | `39,181` |
| 2 | `Checkpoints` | `28,748,924,639` (`28.75 GB`) | `28,753,444,864` (`28.75 GB`) | `3,245` |
| 3 | `backups/phase25_pre_publication_backup` *(APFS Clone)* | `17,007,435,882` (`17.01 GB`) | `17,014,431,744` *(17.01 GB shared)* | `4,582` |
| 4 | `backups/phase25_baseline` *(APFS Clone)* | `17,007,416,762` (`17.01 GB`) | `17,014,493,184` *(17.01 GB shared)* | `4,615` |
| 5 | `backups/phase25_pre_publication_backup/Checkpoints` | `16,950,055,106` (`16.95 GB`) | `16,953,286,656` *(shared)* | `2,805` |
| 6 | `backups/phase25_baseline/Checkpoints` | `16,950,055,106` (`16.95 GB`) | `16,953,286,656` *(shared)* | `2,805` |
| 7 | `backups/phase23_baseline` | `16,031,319,884` (`16.03 GB`) | `16,037,269,504` (`16.04 GB`) | `4,127` |
| 8 | `backups/phase22_baseline` | `16,008,396,772` (`16.01 GB`) | `16,014,274,560` (`16.01 GB`) | `4,089` |
| 9 | `backups/phase21_baseline` | `15,985,543,665` (`15.99 GB`) | `15,991,377,920` (`15.99 GB`) | `4,060` |
| 10 | `backups/phase23_baseline/Checkpoints` | `15,978,156,958` (`15.98 GB`) | `15,981,137,920` (`15.98 GB`) | `2,696` |
| 11 | `backups/phase22_baseline/Checkpoints` | `15,955,423,602` (`15.96 GB`) | `15,958,396,928` (`15.96 GB`) | `2,692` |
| 12 | `backups/phase21_baseline/Checkpoints` | `15,932,689,262` (`15.93 GB`) | `15,935,655,936` (`15.94 GB`) | `2,688` |
| 13 | `backups/phase20_baseline` | `15,925,314,984` (`15.93 GB`) | `15,929,094,144` (`15.93 GB`) | `3,089` |
| 14 | `backups/phase19_baseline` | `15,923,830,087` (`15.92 GB`) | `15,927,054,336` (`15.93 GB`) | `2,812` |
| 15 | `backups/phase20_baseline/Checkpoints` | `15,921,832,614` (`15.92 GB`) | `15,924,797,440` (`15.92 GB`) | `2,686` |
| 16 | `backups/phase19_baseline/Checkpoints` | `15,921,832,614` (`15.92 GB`) | `15,924,797,440` (`15.92 GB`) | `2,686` |
| 17 | `backups/phase18_baseline` | `15,921,247,122` (`15.92 GB`) | `15,924,498,432` (`15.92 GB`) | `2,810` |
| 18 | `backups/phase17_baseline` | `15,884,046,461` (`15.88 GB`) | `15,887,712,256` (`15.89 GB`) | `2,995` |
| 19 | `backups/phase18_baseline/Checkpoints` | `15,883,949,291` (`15.88 GB`) | `15,886,897,152` (`15.89 GB`) | `2,671` |
| 20 | `backups/phase17_baseline/Checkpoints` | `15,846,065,967` (`15.85 GB`) | `15,848,996,864` (`15.85 GB`) | `2,656` |

*(Full Top 50 directory list and Top 100 individual files are recorded in `Evidence/storage_audit/STORAGE_INVENTORY.json`; the single largest file is `.build/out/Products/Release/pfcli.dSYM/Contents/Resources/DWARF/pfcli` at `154,388,576 B`, followed by the `131,695,960 B` Phase 28 `V3-10M-Delta` `weights.bin` bundles and `131,690,901 B` Phase 26/27 `V2-10M` `weights.bin` bundles.)*

---

## 3. Exact 24-Category Storage Attribution (`Section 4`)

| # | Mandatory Storage Category | Files | Exact Logical Bytes | `%` of Project | Physical NVMe Bytes |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 1 | Swift source code | `143` | `3,033,056` | `0.0015%` | `3,325,952` |
| 2 | Documentation | `507` | `2,283,854` | `0.0011%` | `3,248,128` |
| 3 | Unit tests | `41` | `203,492` | `0.0001%` | `278,528` |
| 4 | Swift Package Manager build artifacts | `9,364` | `2,104,168,883` | `1.0411%` | `2,065,747,968` |
| 5 | MLX build artifacts | `1,643` | `501,332,331` | `0.2481%` | `495,095,808` |
| 6 | Metal compiled libraries | `24` | `25,074,600` | `0.0124%` | `25,116,672` |
| 7 | Downloaded dependencies | `2,322` | `128,404,684` | `0.0635%` | `134,246,400` |
| 8 | Training datasets | `22` | `99,297,483` | `0.0491%` | `99,373,056` |
| 9 | Raw downloaded corpora | `15` | `100,425,020` | `0.0497%` | `100,454,400` |
| 10 | Cleaned corpora | `1,181` | `27,054,283` | `0.0134%` | `29,605,888` |
| 11 | Dataset shards | `18` | `68,156,978` | `0.0337%` | `68,190,208` |
| 12 | Dataset archives | `2` | `104,674,511` | `0.0518%` | `104,677,376` |
| 13 | Model weights *(active/milestone `Checkpoints/`)* | `1,465` | `10,415,647,928` | `5.1537%` | `10,417,254,400` |
| 14 | Optimizer states *(active/milestone `Checkpoints/`)* | `338` | `935,768,769` | `0.4630%` | `936,165,376` |
| 15 | Recurrent states *(active/milestone `Checkpoints/`)* | `17` | `7,817,973` | `0.0039%` | `7,864,320` |
| 16 | Historical checkpoints *(`Checkpoints/**/historical/`)* | `396` | `9,930,660,213` | `4.9137%` | `9,931,800,576` |
| 17 | Experimental checkpoints *(`*_pilot`, `sigint/sigterm`, `experimental`)* | `940` | `7,441,660,860` | `3.6821%` | `7,442,722,816` |
| 18 | **Backup snapshots (`backups/**`)** | **`39,088`** | **`170,183,761,950`** | **`84.2071%`** | **`153,227,866,112`** *(136.21 GB exclusive)* |
| 19 | Telemetry | `2` | `10,241,382` | `0.0051%` | `10,244,096` |
| 20 | Training logs | `10` | `2,497,886` | `0.0012%` | `2,527,232` |
| 21 | Scientific evidence | `115` | `6,108,819` | `0.0030%` | `6,447,104` |
| 22 | Git objects | `42` | `2,023,186` | `0.0010%` | `2,158,592` |
| 23 | Temporary files *(`.DS_Store`, conflict symlinks, `.git/index 2`)* | `161` | `1,043,793` | `0.0005%` | `1,302,528` |
| 24 | Unknown files | `0` | `0` | `0.0000%` | `0` |
| — | **TOTAL (`100.0000%` Accounted)** | **`57,856`** | **`202,101,341,934`** | **`100.0000%`** | **`168,101,675,008`** *(global union)* |

*(Sub-attribution inside `Backup snapshots`: `144.24 GB` duplicated model weights, `19.55 GB` duplicated rolling historical checkpoints, `5.81 GB` duplicated optimizer states, `483.18 MB` duplicated datasets, `25.35 MB` logs/telemetry, `19.77 MB` source snapshots, `17.99 MB` recurrent states, `17.68 MB` docs, `7.45 MB` evidence, `7.11 MB` checkpoint metadata, `2.19 MB` unit tests.)*

---

## 4. Checkpoint Forensic Audit & Parameter Storage Audit (`Sections 5, 6, 7`)

- **Total Audited Checkpoint Bundles**: **`787`** (`142` in `Checkpoints/`, `645` in `backups/`)
- **Unique Full-State Checkpoints**: **`138`** (`128` unique weight states + `10` distinct full-state bundles sharing identical `weights.bin` with distinct optimizer/recurrent/scheduler/metadata states, e.g., `phase26_production_10m/{latest, graceful_shutdown}`, `phase27_dialogue_consolidation/{best_combined, best_dialogue, best_general, latest}`, `phase28_production_delta_10m/{best_combined, best_factual, latest, graceful_shutdown}`)
- **Backup Checkpoint Redundancy**: **`645 / 645` (`100.00%`)** of checkpoint bundles inside `backups/` are byte-verified exact duplicates of canonical bundles already preserved in `Checkpoints/` (**zero** model weights or optimizer states exist exclusively inside `backups/`).
- **Exact Duplicate / Orphaned Bundles Inside `Checkpoints/`**: `3` exact full-state category mirrors (`phase25_equivalence_test/latest == best_validation`, `phase25_unified_10m/historical/step_46800 == best_validation`, `phase28_production_delta_10m/best_validation == best_combined_validation`) + `1` orphaned copy (`Checkpoints/phase23_checkpoint/phase21 == phase23`). Notably, `Checkpoints/phase22_checkpoint/phase21` (`wSHA = 4114c38fe2c8...`) has **different weights** from `phase22` (`9db4e2b11aad...`) and is **preserved as a unique scientific checkpoint (`Class D`)**.
- **Corrupted Checkpoints**: **`0`** (`100%` JSON parseable; `100%` of metadata `weightsSHA256` fields match recomputed `weights.bin` `SHA-256`).

### Parameter Storage Amplification Summary (`Section 7`)
| Era / Architecture | Exact Parameters | Expected FP32 (`4 B/param`) | Actual Weight File Bytes | Amplification | Forensic Cause |
| :--- | ---: | ---: | ---: | :---: | :--- |
| Era 1: `PFParallelState-1B` (`P15/P16`) | `1,020,836,616` | `4,083,346,464 B` | `4,083,346,464 B` | **`1.0000x`** | Raw IEEE-754 `Float32` per-tensor `.bin` |
| Era 1: `PFParallelState-500M` (`P14/P15`) | `510,858,696` | `2,043,434,784 B` | `2,043,434,784 B` | **`1.0000x`** | Raw IEEE-754 `Float32` per-tensor `.bin` |
| Era 1: `PFParallelState-124M` (`P13/P14`) | `126,499,080` | `505,996,320 B` | `505,996,320 B` | **`1.0000x`** | Raw IEEE-754 `Float32` per-tensor `.bin` |
| Era 2/3: `PFUnifiedNeuralArchitectureV1` (`874K`) | `874,425` | `3,497,700 B` | `11,364,458 B` | **`3.2491x`** | `bplist00` `[String:[Float]]` (`13 B/float`) |
| Era 3: `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | `40,521,316 B` | `131,690,901 B` | **`3.2499x`** | `bplist00` `[String:[Float]]` (`13 B/float`) |
| Era 3: `PFUnifiedNeuralArchitectureV3-10M-Delta` | `10,130,713` | `40,522,852 B` | `131,695,960 B` | **`3.2499x`** | `bplist00` `[String:[Float]]` (`13 B/float`) |

---

## 5. Dataset, Build-Cache, and Backup Deduplication Findings (`Sections 8, 9, 10, 11`)

1. **Datasets (`Datasets/` = `399,747,555 B` logical / `402.49 MB` physical across `1,259` files)**:
   - All active partitions (`corpus_phase26`, `knowledge_phase28`, `dialogue_phase27`, `dialogue_phase28`, `corpus_phase25`, `corpus_store`, `sample`, legacy `controlled_*`/`natural_*`) are preserved as `Class D` (`0` train/eval mixing).
   - Identified `297` intra-`Datasets/` byte-identical files (primarily small Phase 21–24 POSIX/literature `.txt` files shared between `Datasets/corpus_store/` and `Datasets/corpus_phase25/`, plus `natural_corpus_100kb.txt == natural_corpus.txt` at `102,472 B` and `manifest_phase25_public.json == corpus_phase25/manifest_phase25.json` at `1,730 B`) and `5,338` redundant dataset copies (`483.18 MB`) inside `backups/`.
2. **Swift/MLX/Metal Build Cache (`.build/` = `2,759,115,101 B` logical / `2.72 GB` physical)**:
   - Regenerable compilation outputs (`Class A`: `Products/Debug` `697.7 MB`, `Products/Release` `488.7 MB`, `mlx-swift.build` `429.4 MB`, `ModuleCache.noindex` `401.6 MB`, `SDKExplicitPrecompiledModules` `284.0 MB`, `PFRealTime.build` `164.6 MB`, `XCBuildData` `81.6 MB`, `v5` `40.6 MB`, `swift-argument-parser/numerics` `26.7 MB`, `plugins` `8.9 MB`, `49` iCloud/Finder conflict symlinks `debug 2..38` & `release 2..13`) total **`2.63 GB` logical / `2.59 GB` physical**.
   - Offline dependency sources (`.build/checkouts` `109.1 MB` + `.build/repositories` `19.4 MB` + `Package.resolved`) are **preserved (`Class D`)** so `swift build` works offline without re-cloning MLX-Swift.
3. **Nested Backups & Unique Historical Files Inside `backups/`**:
   - **Zero** backups contain nested `backups/`, `.build/`, or `.git/` directories.
   - Crucially, `SHA-256` auditing discovered **`259` unique historical files (`7,642,543 B` = `7.64 MB`: `168` `.md`, `86` `.swift`, `3` `.jsonl`, `2` early `.txt` corpora, `0` `.bin` weights)** inside `backups/` whose contents evolved in subsequent phases. All `259` files are classified **`Class D — Irreplaceable`** and must be archived into `Storage/Objects/` + `Storage/Manifests/backups_legacy/` **before** any backup folder is removed.

---

## 6. Cleanup Classification & Exact Storage Recovery Plan (`Sections 13 & 14`)

| Cleanup Class | Files | Logical Bytes | Exact Physical NVMe Delta | Policy |
| :--- | ---: | ---: | ---: | :--- |
| **Class A — Regenerable** | `11,184` | `2,631,532,189` (`2.63 GB`) | **`-2,587,156,480` (`-2.59 GB`)** | Remove `.build/out`, `.build/plugins`, `.build/manifest.pif`, `49` conflict symlinks, `.git/index 2`, `.DS_Store` *(upon approval)* |
| **Class B — Exact Duplicate** | `38,829` | `170,176,119,407` (`170.18 GB`) | **`-136,205,643,776` (`-136.21 GB`)** | After archiving the `259` unique `7.64 MB` historical files & manifests into `Storage/`, remove byte-verified `backups/` duplicates *(upon approval)* |
| **Class C — Archivable (Optional)** | `336` | `9,618,256,083` (`9.62 GB`) | **`-3,345,072,013` (`-3.35 GB`)** | Optional verified lossless `zlib`/`zstd` compression of unpinned Phase 26 `historical/step_*` snapshots (`measured ratio 0.659`) |
| **Class D — Irreplaceable** | `7,507` | `19,675,434,255` (`19.68 GB`) | `0` (Preserved `100%`) | All unique weights, AdamW/8-bit optimizer states, recurrent states, datasets, evidence, `.git`, source, tests, docs, `.build/checkouts`, and `259` unique historical backup files |
| **Class E — Unknown / Unsafe** | `0` | `0` | `0` | None found |

### Expected Post-Consolidation Footprint (No Arbitrary Promises — Exact Extent Math)
- **Current Footprint**: `202.10 GB` logical / **`168.10 GB` physical NVMe**
- **After Approved `Class A + Class B` Consolidation**:
  - **Expected Logical Storage**: **`29,293,690,338 B` (`29.29 GB` / `27.28 GiB`, `-85.51%`)**
  - **Expected Physical NVMe Storage**: **`29,308,874,752 B` (`29.31 GB` / `27.30 GiB`)**, freeing **`138,792,800,256 B` (`138.79 GB` / `129.26 GiB`)** of real SSD capacity (`Available` space rises from `404.09 GB` → **`542.88 GB`**).
  - **Peak Temporary Disk Requirement**: **`24.42 MB`** (`7.64 MB` unique historical objects + JSON manifests).
- **If Optional `Class C` Lossless Archival Is Also Approved**:
  - **Expected Physical NVMe Storage**: **`25,963,802,739 B` (`25.96 GB` / `24.18 GiB`)**, with **`160.00 MB`** peak single-bundle temporary buffer.
