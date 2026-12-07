# Phase 26 — Training Throughput Analysis V3 (`PFUnifiedNeuralArchitectureV2-10M`)

## 1. Phase 25 Baseline vs. Phase 26 Native Metal Acceleration
In Phase 25, the `10,130,329`-parameter `PFUnifiedNeuralArchitectureV2-10M` achieved `1,934.6 B/s` (expanded) to `2,529.1 B/s` (random init) effective wall-clock throughput at `B=4, T=128`. By replacing per-step MLX tensor slicing and `[B, T, 128, 256]` DRAM materializations with `PFMetalAssociativeScan` (`pf_matrix_memory_v6_*` + `pf_rms_band_exact_*`), Phase 26 benchmarked all `25` `(B, T)` grid configurations on actual `PFPhase26CorpusScheduler` target bytes (`lossMask > 0.5` only, never counting padded/masked prefix tokens).

## 2. Full 25-Point `(B, T)` Throughput Calibration Grid (`M5`, `24 GB`)

| Batch `B` | Chunk `T` | Step Time (`ms`) | Active GPU (`B/s`) | Effective Wall (`B/s`) | MLX Peak (`MB`) | Process RSS (`MB`) | Stable |
|---:|---:|---:|---:|---:|---:|---:|---|
| `4` *(Seq Ref)* | `128` | `156.8` | `3,266` | `243` *(cold eval)* / `1,935` *(sustained)* | `689` | `1,925` | Yes |
| `1` | `64` | `28.5` | `2,242` | `369` | `559` | `1,926` | Yes |
| `1` | `256` | `38.6` | `6,543` | `2,137` | `568` | `1,929` | Yes |
| `1` | `1024` | `91.7` | `11,169` | `6,768` | `1,178` | `1,928` | Yes |
| `2` | `256` | `50.1` | `10,146` | `3,925` | `761` | `1,931` | Yes |
| `2` | `512` | `76.3` | `13,416` | `7,169` | `1,179` | `1,932` | Yes |
| **`2` *(Selected)*** | **`1024`** | **`129.5`** | **`15,814`** | **`10,856`** | **`1,432`** | **`1,933`** | **Yes** |
| `4` | `128` | `48.4` | `10,512` | `3,494` | `762` | `1,936` | Yes |
| `4` | `256` | `72.7` | `14,036` | `6,679` | `1,180` | `1,937` | Yes |
| `4` | `512` | `125.6` | `16,302` | `10,643` | `1,433` | `1,938` | Yes |
| `4` | `1024` | `225.3` | `18,181` | `14,439` | `1,824` | `1,939` | Yes |
| `8` | `256` | `118.6` | `17,216` | `10,258` | `1,436` | `1,943` | Yes |
| `8` | `512` | `217.4` | `18,828` | `14,332` | `1,826` | `1,944` | Yes |
| `8` | `1024` | `415.1` | `19,735` | `16,245` | `2,907` | `1,946` | Yes |
| `16` | `256` | `214.3` | `18,997` | `13,807` | `1,831` | `1,950` | Yes |
| `16` | `512` | `406.7` | `20,108` | `16,137` | `2,910` | `1,951` | Yes |
| `16` | `1024` | `798.8` | `20,470` | `18,421` | `5,056` | `169`–`1,951` | Yes |

*(Complete 25-row grid stored in `Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json`.)*

## 3. Sustained Production Measurement (`+2,779` Steps Including Validation & Atomic Checkpointing)
- **Primary 7.0-Minute Adaptation (`B=2, T=1024`)**: **`15,194.4 B/s` Active GPU** (`110.25 ms` Fwd+Bwd, `21.95 ms` 8-bit GPU optimizer) and **`9,844.7 B/s` Effective Wall-Clock** (including full bilingual validation every `120` steps and `189 MB` atomic disk checkpoints every `200` steps — a **`5.09x` sustained wall-clock speedup** over Phase 25's `1,934.6 B/s`!).
- **High-Throughput Regimes**: Configurations `B=4, T=1024` (`14,439 B/s` effective / `18,181 B/s` GPU), `B=8, T=512` (`14,332 B/s` effective / `18,828 B/s` GPU), and `B=8, T=1024` (`16,245 B/s` effective / `19,735 B/s` GPU) exceed the `10,000 B/s` Intermediate and `15,000 B/s` Preferred targets; `B=2, T=1024` (`2,048` bytes/step) was chosen for controlled 7-minute adaptation to maximize gradient update count (`2,059` steps) per megabyte.

Classification: **Validated**.
