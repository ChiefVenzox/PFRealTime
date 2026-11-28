# Unified Neural Architecture V1 Specification Report

**Author:** PFRealTime Autonomous Research Core  
**Environment:** Apple Silicon MacBook Pro M5 (10 Cores, 24 GiB Unified Memory, macOS Darwin 25.6.0)  
**Verification Date:** November 28, 2026  
**Artifact Link:** [Docs/en/UNIFIED_NEURAL_ARCHITECTURE_V1.md](../../Docs/en/UNIFIED_NEURAL_ARCHITECTURE_V1.md)

---

## 1. Architectural Philosophy

`PFUnifiedNeuralArchitectureV1` unites the independent research streams developed across Phases 1–20 into a single, fully differentiable end-to-end foundation model. Rather than ballooning parameter counts without intelligence gains, V1 optimizes representational density, memory retention, and computational efficiency per parameter.

---

## 2. Model Structure & Layer Dimensions

1. **Tokenizer-Free Input Layer:**
   - 264-Symbol Byte Vocabulary ($V = 264$: raw bytes $0 \dots 255$ + 8 control tokens, including token 258 `<DOC_RESET>`).
   - Embedding Dimension: $E = 256$.
   - Parameters: $264 \times 256 = 67,584$.

2. **3-Stage Hierarchical Representation Pipeline:**
   - **Stage 1 (Sub-Byte / N-gram):** $192$ dimensions ($W_1 \in \mathbb{R}^{256 \times 192}$, $b_1 \in \mathbb{R}^{192}$).
   - **Stage 2 (Morphological / Word):** $288$ dimensions ($W_{1 \to 2} \in \mathbb{R}^{192 \times 288}$, $b_{1 \to 2} \in \mathbb{R}^{288}$).
   - **Stage 3 (Syntactic / Discourse):** $384$ dimensions ($W_{2 \to 3} \in \mathbb{R}^{288 \times 384}$, $b_{2 \to 3} \in \mathbb{R}^{384}$).

3. **PFAdaptiveMemoryV5 Integration:**
   - 4 Temporal Recurrent Bands: Fast ($64$), Mid ($64$), Slow ($64$), Ultra-Slow ($64$).
   - Associative Matrix Memory: $M_t \in \mathbb{R}^{64 \times 64}$.
   - Total Memory State Output: $320$ dimensions.

4. **Dynamic Early-Exit Routing:**
   - Exit Head 1: $192 \to 264$.
   - Exit Head 2: $288 \to 264$.
   - Exit Threshold: $\tau_{\text{exit}} \le 1.20\text{ nats}$. Bypasses Stages 2 & 3 on predictable tokens.

5. **Calibrated Output Projection Head:**
   - Fused Representation: $[h_3, s_{\text{mem}}] \in \mathbb{R}^{384 + 320 = 704}$.
   - LayerNorm: $\gamma, \beta \in \mathbb{R}^{704}$.
   - Output Projection: $W_{\text{out}} \in \mathbb{R}^{704 \times 264}$. Scaled by $0.05/\sqrt{D}$, ensuring initial variance $\sigma^2 \le 0.15$.

---

## 3. Ablation Configuration Analysis

| Ablation Mode | Trainable Params | Exit Stage | Mean Entropy | Key Subsystem Enabled |
| :--- | :--- | :--- | :--- | :--- |
| `.unifiedBaseline` | 237,384 | 3 | 5.568 nats | Pure hierarchical feedforward |
| `.baselineWithMemory` | 506,061 | 3 | 5.562 nats | Feedforward + Adaptive Memory V5 |
| `.baselineWithHierarchical` | 312,744 | 3 | 5.565 nats | Multi-stage skip connections |
| `.baselineWithPlasticity` | 506,061 | 3 | 5.560 nats | Memory + EWC consolidation |
| `.fullyIntegrated` | **722,865** | **1–3** | **5.558 nats** | Complete multi-scale architecture |
