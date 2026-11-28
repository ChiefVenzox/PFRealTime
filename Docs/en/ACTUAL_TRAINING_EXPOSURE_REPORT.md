# Actual Training Exposure & Physical Byte Accounting Report

## 1. Scientific Background & The Critical Problem

In scientific research on neural networks, reporting training progress requires absolute fidelity in accounting for the computational exposure of the model. Prior to Phase 12, PFRealTime experiments frequently described training budgets by citing the storage size of the corpus file (e.g., "100 KB budget" or "1 MB budget") rather than the physical number of bytes consumed by the forward-backward passes.

A dataset file containing 1,000,000 bytes on disk does **not** imply that the model has processed 1,000,000 bytes. If a model trains for 350 optimizer steps with a sequence length of 64 tokens and batch size 1:
$$\text{Actual Processed Bytes} = 350 \times 64 = 22,400\text{ bytes}$$
This constitutes only **2.24%** of a 1 MB corpus. Similarly:
- `PFRT-10M` (100 steps $\times$ 64 bytes) processed exactly **6,400 bytes** (0.64% of 1 MB).
- `PFRT-50M` (10 steps $\times$ 64 bytes) processed exactly **640 bytes** (0.06% of 1 MB).

Phase 12 eliminates this scientific ambiguity by introducing `TrainingExposureTracker`.

---

## 2. Mathematical Definition of Physical Counters

`TrainingExposureTracker` implements 8 explicit physical metrics:

1. **Unique Corpus Bytes ($B_{corpus}$)**:
   The total number of non-duplicate UTF-8 bytes present in the training splits of the active dataset.
2. **Processed Input Bytes ($B_{in}$)**:
   $$\sum_{t=1}^{T_{steps}} B_{batch} \times L_{seq}$$
   The actual count of byte tokens fed as input embeddings into the neural network.
3. **Supervised Target Bytes ($B_{target}$)**:
   The actual count of next-byte targets evaluated in the categorical cross-entropy loss function.
4. **Padding Bytes ($B_{pad}$)**:
   Zero-padding tokens introduced in fixed-length batches (strictly 0 in PFRealTime's streaming sliding window).
5. **Control Symbol Bytes ($B_{ctrl}$)**:
   Special byte tokens representing document boundaries, reset delimiters, or domain switches.
6. **Optimizer Updates ($U_{opt}$)**:
   The exact count of weight tensor updates applied by the AdamW or MemoryOptimizer kernel.
7. **Completed Epochs ($E$)**:
   $$E = \frac{B_{in}}{B_{corpus}}$$
   The exact fractional or integer coverage of the unique underlying dataset.
8. **Cumulative Training Exposure ($B_{total}$)**:
   The running sum of all bytes processed across sequential checkpoint resumptions.

---

## 3. Empirical Exposure Audit Across Models in Phase 12

During Phase 12, training was performed using explicit physical byte goals on `Datasets/controlled_10mb.txt` ($B_{corpus} = 2,725,468\text{ unique bytes}$):

| Model Architecture | Target Stage | Optimizer Updates | Processed Input Bytes | Supervised Target Bytes | Completed Epochs | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PFParallelState-1M** | 100 KB Milestone | 1,562 | 99,968 B | 99,968 B | 0.037 | Completed |
| **PFParallelState-1M** | 1 MB Milestone | 15,625 | 999,936 B | 999,936 B | 0.367 | Completed |
| **PFParallelState-1M** | 2.5 MB Milestone | 39,062 | 2,499,904 B | 2,499,904 B | **0.917** | Completed |
| **PFParallelState-10M** | 10 KB Milestone | 156 | 9,984 B | 9,984 B | 0.004 | Completed |
| **PFParallelState-10M** | 100 KB Milestone | 1,562 | 99,968 B | 99,968 B | 0.037 | Completed |
| **PFParallelState-10M** | 500 KB Milestone | 7,812 | 499,968 B | 499,968 B | **0.183** | Completed |
| **PFParallelState-50M** | 15-Step Pilot | 15 | 960 B | 960 B | 0.0004 | Completed |

---

## 4. Exact Training Resumption vs Weight Continuation

A critical scientific distinction formalized in Phase 12 is the state of the optimizer upon checkpoint resumption:
1. **Exact Training Resumption**:
   Requires restoring:
   - Model parameter tensors ($\theta_t$).
   - AdamW first moment vectors ($m_t$).
   - AdamW second moment vectors ($v_t$).
   - Internal step count ($t$).
   - `TrainingExposureTracker` state.
   When exact resumption is executed, the loss trajectory continues smoothly without gradient shock.
2. **Weight-Only Continuation**:
   When only model weights ($\theta_t$) are restored while $m_t$ and $v_t$ are re-initialized to zero:
   - The effective learning rate experiences a transient spike during the initial steps until the second moments re-accumulate.
   - Phase 12 formally marks checkpoints with `isExactTrainingState: Bool` to prevent conflating weight continuation with mathematically exact resumption.

All Phase 12 full checkpoints now serialize optimizer moments under `optimizer/m.bin` and `optimizer/v.bin`, ensuring 100% reproducible exact resumption.
