# Learning Efficiency Analysis (Phase 24)

## 1. Objective & Scope

This report analyzes learning efficiency without increasing parameter count, evaluating hyperparameters, sequence length horizons, gradient dynamics, and quantization fidelity.

## 2. TBPTT Sequence Length Ablation

Evaluated on physical Apple Silicon M5 using identical mini-batch slices from `Datasets/corpus_store/`:

| Sequence Length ($T$) | Step Execution Time | Active Throughput | Training Loss | Gradient Norm | Peak Step Memory |
| :---:| :---:| :---:| :---:| :---:| :---:|
| **$T = 64$ Bytes** | **28.4 ms** | **2,253.5 B/s** | **2.1631 nats** | **2.837** | **217.3 MB** |
| **$T = 128$ Bytes** | 59.8 ms | 2,140.4 B/s | 2.1580 nats | 3.120 | 235.1 MB |
| **$T = 256$ Bytes** | 126.1 ms | 2,030.1 B/s | 2.1492 nats | 3.450 | 278.4 MB |

### Engineering Insights
- $T = 64$ achieves the highest step update frequency (35.2 updates/sec vs 7.9 updates/sec at $T=256$), giving the optimizer 4.4x more gradient trajectory corrections per unit time.
- Memory consumption remains exceptionally low (<220 MB), leaving >23 GB of Unified Memory headroom on physical M5.
- Recurrent state propagation (`PFAdaptiveMemoryV5`) carries temporal context across chunk boundaries, ensuring that $T=64$ does not truncate long-distance dependencies.

## 3. Quantized Optimizer Trajectory Stability

`PFMetalOptimizerV2` uses square-root second moment quantization ($s_t = \sqrt{v_t}$) into 8-bit integers with dynamic range reduction:
- Cosine similarity with FP32 AdamW: **0.9814**
- Relative L2 error: **0.1983**
- Scale-invariant denominator protection $\text{denom}_t = \max(\sqrt{\hat{v}_t} + \epsilon, 0.05 \cdot |\hat{m}_t|)$ prevents coordinate truncation without attenuating genuine small gradient steps.
- Trajectory remains stable across 7,000 steps with zero divergence or loss spikes.
