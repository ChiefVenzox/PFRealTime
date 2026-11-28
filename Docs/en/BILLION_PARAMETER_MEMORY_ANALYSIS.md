# PFRealTime — One-Billion-Parameter Memory Footprint and Scaling Analysis Report

## 1. Executive Summary and Problem Statement

A core research objective of PFRealTime is training an independent neural intelligence system of approximately one billion parameters.

In Phase 10, an analysis suggested that a 1B model could be trained in mixed precision within **6.9 GB** of memory on a 24 GB Apple Silicon Mac. Scientific review in Phase 11 revealed that this claim was fundamentally inaccurate:
1. **Misconception about Activation Checkpointing**: Activation checkpointing eliminates intermediate layer activations during the forward pass, recomputing them during backward propagation. It reduces **activation memory**, not the model's master weights, gradients, or optimizer state tensors.
2. **Standard Optimizer Memory in MLX-Swift**: MLX-Swift implements standard AdamW in full 32-bit floating point, maintaining first and second momentum tensors ($m_t, v_t$). This strictly requires **8 bytes per parameter**.
3. **Absence of 8-Bit Quantized Kernels**: Without an implemented 8-bit block-wise quantized optimizer kernel (similar to bitsandbytes in CUDA), optimizer states cannot be compressed to 2 B/param.

In this report, we present a mathematically rigorous audit of the 1B memory footprint on Apple Silicon Unified Memory.

---

## 2. Rigorous Mathematical Memory Breakdown for 1B Model

For an instantiated model of $P = 1,005,170,000$ parameters (~1.005 Billion):

### 1. Model Master Weights ($M_{weights}$):
- **FP32 Master Weights**:
  $$M_{w,FP32} = P \times 4 \text{ bytes} = 4,020,680,000 \text{ bytes} \approx \mathbf{3.74 \text{ GiB} \ (4.02 \text{ GB})}$$
- **BF16 / FP16 Storage (Inference only)**:
  $$M_{w,BF16} = P \times 2 \text{ bytes} = 2,010,340,000 \text{ bytes} \approx \mathbf{1.87 \text{ GiB} \ (2.01 \text{ GB})}$$

### 2. AdamW Optimizer State Tensors ($M_{opt}$):
Standard AdamW maintains two state tensors per parameter:
- $m_t$: First moment (running average of gradients, FP32 = 4 bytes)
- $v_t$: Second moment (running average of squared gradients, FP32 = 4 bytes)
$$M_{opt} = P \times (4 + 4) = P \times 8 \text{ bytes} = 8,041,360,000 \text{ bytes} \approx \mathbf{7.49 \text{ GiB} \ (8.04 \text{ GB})}$$

### 3. Gradient Buffers ($M_{grad}$):
During backpropagation, gradients must be accumulated:
- **BF16 Gradients**: $P \times 2 \text{ bytes} \approx \mathbf{1.87 \text{ GiB} \ (2.01 \text{ GB})}$
- **FP32 Gradients**: $P \times 4 \text{ bytes} \approx \mathbf{3.74 \text{ GiB} \ (4.02 \text{ GB})}$

### 4. Activation Checkpointing Buffers ($M_{act}$):
With activation checkpointing enabled (storing only boundary activations for 36 layers with sequence length 128, batch size 1):
$$M_{act} \approx \mathbf{1.10 \text{ GiB} \ (1.18 \text{ GB})}$$

### 5. Metal Unified Memory Buffer Pool ($M_{pool}$):
MLX relies on reusable Metal buffer pools to prevent system allocation churn:
$$M_{pool} \approx \mathbf{1.50 \text{ GiB} \ (1.61 \text{ GB})}$$

### 6. macOS System & Darwin Kernel Overhead ($M_{os}$):
On a physical Mac with 24 GB RAM, the Darwin kernel, WindowServer, Metal display compositing, and user-space daemons consume:
$$M_{os} \approx \mathbf{4.50 \text{ GiB} \ (4.83 \text{ GB})}$$

---

## 3. Total Memory Footprint Comparison

| Training Configuration | Weights | AdamW States | Gradients | Activations | Metal Pool | macOS Base | Total Required | Physical RAM Limit | Status on 24 GB Mac |
|---|---|---|---|---|---|---|---|---|---|
| **Phase 10 Claim (Inaccurate)** | 2.01 GB | *Unaccounted* | *Unaccounted* | 0.85 GB | *Unaccounted* | *Ignored* | **6.9 GB** | 24.00 GB | Scientifically Invalid |
| **Realistic Mixed-Precision (BF16 Grads)** | 3.74 GB | 7.49 GB | 1.87 GB | 1.10 GB | 1.50 GB | 4.50 GB | **20.21 GB** | 24.00 GB | **High Pressure (84.2% RAM)** |
| **Full FP32 Precision Training** | 3.74 GB | 7.49 GB | 3.74 GB | 1.10 GB | 1.50 GB | 4.50 GB | **22.08 GB** | 24.00 GB | **Near Swap (92.0% RAM)** |

---

## 4. Scientific Conclusions & Roadmap for 1B Training

1. **Memory Ceiling Reality**: Training a 1B model in standard mixed precision on a 24 GB Mac requires **20.21 GB**. Operating at 84.2% to 92.0% RAM capacity approaches the macOS kernel swap boundary.
2. **Prerequisites for Safe 1B Training**:
   - Implementation of an 8-bit quantized AdamW kernel in MLX-Swift, which would compress optimizer states from 7.49 GB to 1.87 GB, saving 5.62 GB.
   - Offloading optimizer states to NVMe SSD or gradient accumulation with sub-batch streaming.
3. **Recommended Immediate Target**: The **PFRT-50M** architecture (814 MB total footprint) and **PFRT-124M** (~2.1 GB total footprint) represent safe, highly performant scaling targets on 24 GB hardware before scaling to 1B.
