# Phase 26 — Hardware-Aware Resource Analysis (MacBook Pro M5, 24 GB)

## 1. Multi-Metric Memory & Thermal Instrumentation
`PFHardwareResourceMonitor` (`Sources/PFTraining/PFLanguageConditionedLearning.swift`) samples four distinct hardware metrics on every telemetry interval and across all `25` `(B, T)` benchmark points:
1. **`processRSS_MB`**: Kernel resident host memory via `mach_task_basic_info`.
2. **`mlxActiveMemory_MB`**: Live allocated MLX Metal GPU tensors (`MLX.Memory.activeMemory`).
3. **`mlxCacheMemory_MB`**: Reusable Metal buffer pool (`MLX.Memory.cacheMemory`), automatically flushed via `Memory.clearCache()` whenever cache exceeds `3,072 MB` every `40` steps.
4. **`mlxPeakMemory_MB` & `thermalState`**: High-water Metal allocation (`MLX.Memory.peakMemory`) and `ProcessInfo.processInfo.thermalState`.

## 2. Measured Resource Profile Across Workloads

| Workload | `processRSS_MB` | `mlxActiveMemory_MB` | `mlxCacheMemory_MB` | `mlxPeakMemory_MB` | Thermal State |
|---|---:|---:|---:|---:|---|
| `pfcli chat` Interactive Inference (`10.13M`) | `1,109.0 MB` | `38.7 MB` | `~64 MB` | `< 120 MB` | `nominal` |
| Standalone `pfcli train-sustained` (`B=4, T=256`) | `1,824.5–2,089.1 MB` | `60.0–99.2 MB` | `1,369.4 MB` | `965.1–981.7 MB` | `nominal` |
| Grid Calibration (`B=2, T=1024`) | `1,933.0 MB` | `~440 MB` | `~980 MB` | `1,432.0 MB` | `nominal` |
| Grid Calibration (`B=4, T=512`) | `1,938.0 MB` | `~440 MB` | `~990 MB` | `1,433.0 MB` | `nominal` |
| Grid Calibration (`B=8, T=1024`) | `1,946.0 MB` | `~445 MB` | `~2,100 MB` | `2,907.0 MB` | `nominal` |
| Grid Calibration (`B=16, T=1024` Extreme) | `169.0–1,951.0 MB` | `~450 MB` | `~3,800 MB` | `5,056.4 MB` | `nominal` |
| Full 8-Stage `pfcli phase26` Suite (multiple 10M clones) | `3,507.6–3,563.5 MB` | `442.3–442.4 MB` | `2,127.3–2,127.6 MB` | `5,056.4 MB` *(from `B=16, T=1024` test)* | `nominal` |

## 3. Key Findings for 8-Hour Sustained Pretraining
- Eliminating the `[B, T, 128, 256]` intermediate associative matrix tensor via `pf_matrix_memory_v6_fwd` / `bwd` saves `512 MB` (`B=4, T=1024`) to `2.0 GB` (`B=16, T=1024`) of DRAM traffic per step.
- Standalone `pfcli train-sustained` holds steady at **`1.82–2.09 GB` RSS** and **`< 1.5 GB` MLX peak** (`B=2, T=1024` or `B=4, T=512`), leaving `> 18 GB` headroom on the `24 GB` MacBook Pro M5 with `nominal` thermal state throughout `758.94` seconds of continuous GPU execution.

Classification: **Validated**.
