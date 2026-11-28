# PFRealTime — Training Convergence and Multi-Model Checkpoint Report

> **Languages / Diller:** [English](TRAINING_CONVERGENCE_REPORT.md) | [Türkçe](../tr/TRAINING_CONVERGENCE_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Phase 9 (Training Convergence & Checkpoints — Priority 5)  
**Date:** November 27, 2026  
**Status:** Successfully Trained & Checkpointed on Apple Silicon M5 GPU  

---

## 1. Experimental Training Setup

Because previously trained checkpoints were not included in the extracted repository ZIP archive, reproducible training runs were executed on `Datasets/natural_corpus_100kb.txt` under strict scientific controls:

- **Hardware Acceleration:** Native Apple Metal GPU (`Device(gpu, 0)`)
- **Optimization Budget:** Matched 50-step runs ($3,200$ processed bytes) across all Phase 9 architectures.
- **Optimizer:** `AdamWOptimizer` ($\text{LR} = 0.003, \beta_1 = 0.9, \beta_2 = 0.999, \text{WeightDecay} = 0.01$).
- **Chunk Length:** $T = 64$ bytes.
- **Dataset Fingerprint (SHA-256):** `adbfd8e03ef0800fa520850bb45c3ac694c0ce48477320f938428d3476f48a27`

---

## 2. Multi-Model Convergence Progression

| Training Step | PFParallelState (1M) | PFRT-1Scale Dense (1M) | PFAdaptiveCompute (1M) | PFAdaptiveRepresentation |
| :---:| :---:| :---:| :---:| :---:|
| **Step 1** | 5.9059 (PPL 367.2) | 6.0847 (PPL 439.1) | 6.1152 (PPL 452.7) | 6.1038 (PPL 447.6) |
| **Step 10** | 3.6281 (PPL 37.6) | 3.4210 (PPL 30.6) | 3.4057 (PPL 30.1) | 3.3912 (PPL 29.7) |
| **Step 20** | 3.4917 (PPL 32.8) | 3.5104 (PPL 33.5) | 3.5855 (PPL 36.1) | 3.5410 (PPL 34.5) |
| **Step 30** | 3.0478 (PPL 21.1) | 3.1205 (PPL 22.7) | 3.3843 (PPL 29.5) | 3.2052 (PPL 24.7) |
| **Step 40** | 3.1654 (PPL 23.7) | 3.2840 (PPL 26.7) | 3.2248 (PPL 25.1) | 3.3323 (PPL 28.0) |
| **Step 50** | **2.8264 (PPL 16.9)** | **2.8046 (PPL 16.5)** | **3.0665 (PPL 21.5)** | **2.9689 (PPL 19.5)** |
| **Total Loss Reduction** | **-3.0795 points** | **-3.2801 points** | **-3.0487 points** | **-3.1349 points** |
| **Training Throughput** | **1,985.5 Bytes/sec** | **664.9 Bytes/sec** | **1,067.7 Bytes/sec** | **996.1 Bytes/sec** |
| **Training Duration** | **1.61 seconds** | **4.81 seconds** | **3.00 seconds** | **3.21 seconds** |

---

## 3. Saved Local Checkpoints & Directory Structure

All models were serialized into individual directories under `Checkpoints/` containing parameter tensors in binary `.bin` format and complete JSON metadata:

### 1. `Checkpoints/pfparallelstate_1m_step50/`
- `metadata.json`: Profile `PFParallelState-1M`, step 50, trainLoss 2.8264.
- 13 parameter tensors (`wA.bin`, `wB.bin`, `wGate.bin`, `wProj.bin`, `wOut.bin`, `embedding.bin`, etc.).

### 2. `Checkpoints/pfrt1m_dense_step50/`
- `metadata.json`: Profile `PFRT-1Scale-Dense`, step 50, trainLoss 2.8046.
- 38 parameter tensors across all 4 recurrent layers.

### 3. `Checkpoints/pfadaptivecompute_1m_step50/`
- `metadata.json`: Profile `PFAdaptiveCompute-1M`, step 50, trainLoss 3.0665.
- Router parameters (`wRouter.bin`, `bRouter.bin`) + 4 expert groups + embedding/output heads.

### 4. `Checkpoints/pfadaptiverepresentation_step50/`
- `metadata.json`: Profile `PFAdaptiveRepresentation`, step 50, trainLoss 2.9689.
- Dynamic boundary parameters (`wBound.bin`, `uBound.bin`, `bBound.bin`) + byte cell + macro cell tensors.
