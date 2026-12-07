# Delta-Rule Production Candidate Architecture (`PFUnifiedNeuralArchitectureV3-10M-Delta`)

**Source Implementation:** `Sources/PFNeural/PFUnifiedNeuralArchitectureV3_10M_Delta.swift`  
**Candidate Identifier:** `PFUnifiedNeuralArchitectureV3-10M-Delta`  
**Exact Instantiated Parameter Count:** **`10,130,713`** (Target: `~10.13M`; Delta vs `V2-10M`: `+384` parameters = `+0.0038%`)

---

## 1. Architectural Overview

`PFUnifiedNeuralArchitectureV3-10M-Delta` consolidates PFRealTime's non-Transformer tokenizer-free byte intelligence pipeline with a multi-byte context-conditioned Delta-Rule relational memory (`PFDeltaRuleMemoryV3`), while preserving `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` parameters) untouched as the trusted fallback.

### Preserved Unified Subsystems
- **264-Symbol Byte Vocabulary & Embedding**: `[264, 512]` (`135,168` parameters) supporting raw UTF-8 bytes `0..255` and native control symbols `256 <PAD>`, `257 <EOS>`, `258 <DOC_RESET>`, `259 <REVISION>`, `260 <GENERATE>`, `261 <USER_TURN>`, `262 <ASSISTANT_TURN>`, and `263 <SYSTEM_CONTEXT>`.
- **5-Band Multi-Timescale RMS Recurrence (`PFMetalAssociativeScan`)**: `fastDim = 256`, `midDim = 256`, `phraseDim = 256`, `slowDim = 256`, `ultraDim = 256`, with inter-band couplings (`wFastToMid`, `wMidToPhrase`, `wMidToSlow`, `wPhraseToSlow`, `wSlowToUltra`) and highway skip (`highwayBeta`).
- **Context-Modulated 3-Stage Hierarchy**: `Stage 1 (768)` -> `Stage 2 (1152)` -> `Stage 3 (1536)` with `ctxBottleneckDim = 96` (`wMemCtxBottleneck [1280, 96]`, `wCtxToStage3 [96, 1536]`), entropy-guided early-exit heads (`wExitStage1`, `wExitStage2`), and final LayerNorm readout (`[2816, 264]`).

### New Delta-Rule Relational Memory (`PFDeltaRuleMemoryV3`)
Instead of single-byte elementwise selective erasure (`PFAdaptiveMemoryV6`), `PFDeltaRuleMemoryV3` computes multi-byte context summary $c_t = \frac{1}{3}(s_t^{\text{fast}} + s_t^{\text{mid}} + s_t^{\text{phrase}}) \in \mathbb{R}^{256}$ and forms L2-normalized keys and queries via a single fused GEMM:

$$
k_t = \frac{x_t W_K + c_t W_{\text{ctx}K} + b_K}{\max(\|x_t W_K + c_t W_{\text{ctx}K} + b_K\|_2, 10^{-3})} \in \mathbb{R}^{128}, \quad
q_t = \frac{x_t W_Q + c_t W_{\text{ctx}Q} + b_Q}{\max(\|x_t W_Q + c_t W_{\text{ctx}Q} + b_Q\|_2, 10^{-3})} \in \mathbb{R}^{128}
$$

$$
v_t = \tanh(x_t W_V) \in (-1, 1)^{256}, \quad \beta_t = 0.98 \cdot \sigma(x_t w_\beta + b_\beta) \in (0, 0.98)
$$

$$
M_t = (r_t M_{t-1})(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top = r_t M_{t-1} + \beta_t (v_t - r_t M_{t-1} k_t) k_t^\top \in \mathbb{R}^{256 \times 128}
$$

$$
o_t^{\text{delta}} = \alpha \cdot g_{\text{path}} \odot (M_t q_t) \in \mathbb{R}^{256}
$$

---

## 2. Exact Tensor-Level Parameter Accounting (`V2` vs `V3`)

| Component | `V2-10M` Tensors | `V3-10M-Delta` Tensors | Scalar Diff |
| :--- | :---: | :---: | :---: |
| Embedding `[264, 512]` | `135,168` | `135,168` | `0` |
| 5-Band Multi-Timescale Recurrence + Highway | `2,824,704` | `2,824,704` | `0` |
| Matrix Key / Val / Query / Write-Beta Projections | `328,193` | `328,193` | `0` |
| Removed V2 Selective Erase Gate (`wEraseGate [512, 128] + bEraseGate [128]`) | `65,664` | `0` | `-65,664` |
| Added V3 Multi-Byte Context Projections (`wCtxKey [256, 128] + wCtxQuery [256, 128]`) | `0` | `65,536` | `+65,536` |
| Added V3 Key/Query Biases & Pathway Gate (`bKey [128] + bQuery [128] + deltaPathwayGate [256]`) | `0` | `512` | `+512` |
| Hierarchical Stages 1–3 (`768 -> 1152 -> 1536`, `ctxBottleneckDim = 96`) | `5,833,824` | `5,833,824` | `0` |
| Early-Exit Heads + LayerNorm + Final Output Projection `[2816, 264]` | `942,776` | `942,776` | `0` |
| **Total Instantiated Parameters** | **`10,130,329`** | **`10,130,713`** | **`+384`** |

Persistent recurrent state per stream remains strictly $O(1)$ (`5 x 256 + 256 x 128 = 34,048` floats = **`133.0 KiB`** per active conversation).
