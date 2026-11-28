# `PFUnifiedNeuralArchitectureV2-10M` & Unified Scaling Roadmap

## 1. Implemented ~10M Unified Architecture

Implemented in [`PFUnifiedNeuralArchitectureV2_10M.swift`](../../Sources/PFNeural/PFUnifiedNeuralArchitectureV2_10M.swift) with **10,130,329 instantiated trainable parameters** (strictly within the required `9,500,000–10,500,000` range):

- **Byte Embedding**: `[264, 512]` (`135,168` parameters).
- **`PFAdaptiveMemoryV6` (`2,956,161` parameters)**:
  - **5 Multi-Timescale Recurrent Bands**: Fast ($t_{1/2} \approx 0.41$ B, `256`-d), Mid ($1.46$ B, `256`-d), **Syntactic Phrase ($24.0$ B, `256`-d — bridges V1's timescale gap)**, Slow ($8.79$ B+, `256`-d), and Ultra-Slow ($2,980$ B, `256`-d).
  - **Expanded Associative Matrix Memory**: $M_t \in \mathbb{R}^{128 \times 256}$ (`32,768` persistent float slots per stream vs. `4,096` in V1).
- **Context-Modulated Hierarchical Stages (`768 -> 1152 -> 1536`, `5,782,272` parameters)**: Unlike V1's context-blind feed-forward stages, `memOut` (`1,280`-d) actively modulates every stage via `wMemToStage1`, `wMemToStage2`, and bottlenecked `wMemCtxBottleneck -> wCtxToStage3` gated pathways.
- **Supervised Early-Exit & Calibrated Output Heads (`1,256,728` parameters)**: Stage-1/2 exit heads + LayerNorm `[2816]` + calibrated `[2816, 264]` projection.

## 2. Scalable Unified Roadmap & Billion-Parameter Preservation

`PFParallelState1B` (`PFRT-1B-Parallel-Dense-27L`, **1,020,836,616** parameters) remains intact and verified. `PFUnifiedScalingRoadmap` explicitly distinguishes implemented unified models from planned unified scales and registered parallel profiles:

| Profile | Family | Status | Parameters | Memory Matrix | Est. 8-Bit Train RAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `PFUnifiedNeuralArchitectureV1` | Unified | **Implemented & Trained** | `874,425` | `64x64` | `18.5 MB` |
| `PFUnifiedNeuralArchitectureV2-10M` | Unified | **Implemented & Trained** | **`10,130,329`** | `128x256` | `142.0 MB` |
| `PFUnified-50M` | Unified | Planned Roadmap (Parallel 50.4M Registered) | `50,184,456` | `256x512` | `620.0 MB` |
| `PFUnified-124M` | Unified | Planned Roadmap (Parallel 124M Registered) | `124,862,216` | `384x768` | `1,480.0 MB` |
| `PFUnified-250M` | Unified | Planned Intermediate Unified Scale | `251,412,744` | `512x1024` | `2,890.0 MB` |
| `PFUnified-500M` | Unified | Planned Roadmap (Parallel 510.8M Registered) | `503,884,040` | `512x1536` | `5,640.0 MB` |
| `PFRT-1B-Parallel-Dense-27L` | ParallelDense | **Implemented & Certified on 24 GiB M5** | **`1,020,836,616`** | 27L Affine | `11,088.0 MB` |
| `PFUnified-1B` | Unified | Long-Term Unified Convergence Target | `1,020,836,616` | `768x2048` | `11,420.0 MB` |
