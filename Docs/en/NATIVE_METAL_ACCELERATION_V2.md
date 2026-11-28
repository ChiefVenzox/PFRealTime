# Native Metal Computational Efficiency V2

## 1. Bottlenecks Diagnosed & Eliminated

Phase 24 sustained only `~625 B/s` due to three host-device bottlenecks:
1. **84 Synchronous `.item()` Stalls/Step**: `GradientEngine.computeGlobalNorm` called `.item(Float.self)` per tensor twice per step. Replaced by [`GradientEngine.clipGradientsGPU`](../../Sources/PFTraining/GradientEngine.swift) (100% GPU-resident reduction & scaling).
2. **`17 * T` Tiny Sequential Recurrent GEMMs**: All 17 input-only linear projections in `PFAdaptiveMemoryV5` and `V6` were fused into **one single `[B, T, E] x [E, D_proj]` Metal GEMM** (`forwardSequenceFused`), verified numerically equivalent (`< 1e-4` diff) in `Phase25ComprehensiveTests`.
3. **CPU `tokens.asArray()` Sync & Single-Stream Under-Occupancy**: Replaced CPU `<DOC_RESET>` scanning with pure GPU float masking `(tokens .!= 258)` and multi-lane stateful batching (`B = 8, T = 128` on 874K; `B = 4, T = 128` on 10.13M).

## 2. Physical Apple Silicon M5 Measurements (Separate Measurements, Zero Extrapolation)

| Architecture | Params | Batch × Seq | Fwd+Bwd (ms) | Opt (ms) | Active GPU Throughput | Effective Wall-Clock Throughput | Peak RSS RAM | Inference TTFB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 24 V1 Baseline** | `874,425` | `1 × 64` | — | — | `~656 B/s` | `625.0 B/s` | `~310 MB` | `50.40 ms` (chunk) |
| **Phase 25 V1 Accelerated** | `874,425` | `8 × 128` | `84.74 ms` | `6.03 ms` | **`11,193.6 B/s`** | **`10,045.8 B/s` (16.1x)** | `425.8 MB` | **`0.52 ms`** |
| **Phase 25 V2-10M (Expanded)** | `10,130,329` | `4 × 128` | `135.26 ms` | `22.49 ms` | **`3,220.2 B/s`** | **`1,934.6 – 2,529.1 B/s`** | `1,850.3 MB` | **`1.02 ms`** |
