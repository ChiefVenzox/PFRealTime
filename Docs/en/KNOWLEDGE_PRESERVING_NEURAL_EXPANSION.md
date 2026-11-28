# Knowledge-Preserving Neural Expansion (874K → 10.13M)

## 1. Subspace-Isometric 4x Block Replication Mathematics

Implemented in [`UnifiedKnowledgeExpansion.swift`](../../Sources/PFGrowth/UnifiedKnowledgeExpansion.swift), expanding `PFUnifiedNeuralArchitectureV1` (`874,425` params) into `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` params) solves LayerNorm, RMSNorm, and outer-product scaling exactly:

1. **Exact Mean, Variance & RMS Preservation**: Replicating each V1 stage/band activation $k=4$ times ($u_2 = [u_1, u_1, u_1, u_1]$) guarantees $\mu(u_2) \equiv \mu(u_1)$, $\sigma^2(u_2) \equiv \sigma^2(u_1)$, and $\text{RMS}(u_2) \equiv \text{RMS}(u_1)$.
2. **Matrix Memory Inner-Product Compensation**: Setting `normGammaState[1024..<1280] = 1/sqrt(2)` exactly cancels the $\sqrt{128/64} = \sqrt{2}$ retrieval inner-product gain while $k_2 = [k_1, k_1]$ preserves exact row-mean highway residuals.
3. **Zero-Sum Orthogonal Symmetry Breaking**: Input block weights use $W_{\text{block } j} = \frac{1}{k_{\text{in}}} W_{\text{V1}} \pm \Delta_j$ ($\sum_j \Delta_j = 0$, $\epsilon = 5\times 10^{-4}$), preserving exact $t=0$ outputs while delivering distinct non-zero gradients to 56 active parameter tensors (`67` total including zero-gated auxiliary/exit biases) from step 1.

## 2. Empirical Verification Results

| Initialization Strategy (`10,130,329` Params) | Val NLL ($t=0$) | Test NLL ($t=0$) | Mean JSD vs. Source | Test NLL After 300 Steps |
| :--- | :---: | :---: | :---: | :---: |
| **Source `PFUnifiedNeuralArchitectureV1` (874K)** | `2.219913` | `2.136331` | `0.0000000` nats | — |
| **Knowledge-Preserving Expanded V2-10M** | **`2.219920`** | **`2.136358`** | **`3.12e-7` nats** (`RelErr = 0.012%`) | **`2.0864` nats (`PPL 8.06`)** |
| **Naive Top-Left Zero-Padded V2-10M** | `27.879840` | — | Catastrophic norm shift | — |
| **Randomly Initialized V2-10M** | `5.572159` | `5.568639` | Uninformed uniform | `2.2110` nats (`PPL 9.13`) |
