# PFRealTime: An Experimental Non-Transformer Stateful Neural Architecture Built from Scratch in Swift

**Technical Research Report — Phases 1 through 25 (`v0.1.0-alpha` Research Preview)**
**Author**: Hakan Batuhan Kaba (`ChiefVenzox`) — Independent Research
**Date**: November 2026 | **Repository**: https://github.com/ChiefVenzox/PFRealTime
**Languages**: English | [Türkçe](PFRealTime_Teknik_Arastirma_Raporu_TR.md)

> **Scientific Status Notice**: This document is an independent open-source technical research report, not a peer-reviewed academic publication. PFRealTime is an experimental byte-level neural language modeling framework; it does **not** achieve general intelligence, reliable instruction following, factual question answering, or symbolic reasoning.

---

## Abstract

We present the design, mathematical formulation, systems engineering, and empirical evaluation of **PFRealTime** through Phase 25 (`v0.1.0-alpha`), an experimental non-Transformer neural architecture implemented from scratch in Swift 6 using native Apple Metal GPU execution (`MLX-Swift`) on a `24 GiB` Apple Silicon M5 system. Operating directly over a tokenizer-free `264`-symbol UTF-8 byte and control-event vocabulary with strictly bounded $O(1)$ per-step inference memory, PFRealTime integrates multi-timescale sigmoid-gated recurrent bands (`0.41` to `2,980` bytes half-life), an error-corrective outer-product associative matrix memory, context-modulated hierarchical computation stages, and GPU-resident 8-bit block-quantized optimization (`PFMetalOptimizerV2`, `71.88%` optimizer-state memory savings).

In Phase 25, forensic investigation of the step-`44,100` `874,425`-parameter checkpoint (`PFUnifiedNeuralArchitectureV1`) isolated five root causes behind severe Perl/`roff` formatting specialization and weak Turkish generation: a final-byte double-ingestion bug (`Mean JSD = 0.0891` nats), single-byte UTF-8 CLI character dropping, `99.89%` English `roff`-skewed training data, context-blind feed-forward stages, and a main-thread `SIGINT` deadlock. Reconstructing a cleaned `3,114,547`-byte deduplicated bilingual corpus (`49.52%` English / `50.48%` Turkish, `210,292` macros stripped), fusing 17 gate projections into a single batched Metal GEMM (`16.07x` speedup from `625 B/s` to `10,045.8 B/s`), and expanding `874,425` parameters into `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` parameters) via subspace-isometric block replication preserved $t=0$ validation loss (`2.219913 -> 2.219920`, `Mean JSD = 3.12e-7` nats) and achieved **`2.0864` held-out bilingual Test NLL (`3.010` bits per byte, `77.34%` Top-5 accuracy)** with `0` `roff` generation artifacts across 20 prompts. At the same time, zero-shot contextual reasoning (`0/32` exact match) and semantic-domain linear probing (`52.63%` vs. `50%` chance) confirm that semantic comprehension and reasoning remain open future research challenges.

---

## 1. Research Objectives & Philosophy

Conventional autoregressive language models rely on subword tokenizers ($V \in [32\text{K}, 256\text{K}]$) and quadratic self-attention ($O(N^2)$ compute, $O(N)$ KV-cache growth). PFRealTime explores an alternative research direction:

**Maximize useful learning capacity, temporal retention, continual adaptability, and computational efficiency per parameter within a bounded-state streaming neural architecture.**

Core constraints enforced throughout Phases 1–25:
1. Pure Swift 6 implementation on Apple Silicon Metal (`MLX-Swift`), zero Python/PyTorch/external LLM dependencies, and zero pretrained weights.
2. Tokenizer-free `264`-symbol UTF-8 byte processing (`0..255` raw bytes + `8` control symbols).
3. Falsifiable empirical validation (`172/172` automated unit tests) with full disclosure of negative results.

---

## 2. Historical Development (Phases 1–25)

- **Phases 1–8 (Foundation & Parallel Recurrence)**: Built the 128-bit binary event codec (`PFCore`), lossless `ByteEncoder` and incremental `StreamingByteDecoder` (`PFByteEngine`), gated stateful recurrence and associative prefix scan (`PFNeural`), TBPTT training loop (`PFTraining`), and state rollback (`PFRuntime`).
- **Phases 9–16 (Scaling & Associative Memory)**: Investigated dynamic Top-1 sparse routing, multi-head associative matrix memory, 8-bit AdamW state quantization, and verified runtime memory feasibility of the 27-layer affine parallel-scan architecture `PFRT-1B-Parallel-Dense-27L` (`1,020,836,616` parameters, `~11.09 GB` peak RSS on `24 GiB` M5).
- **Phases 17–20 (Mathematical Stabilization & GPU Optimizer)**: Derived variance-bounded output calibration ($\mathbb{E}[\text{NLL}] \approx \ln 264 \approx 5.576$ nats at $\sigma \to 0$), implemented 100% GPU-resident `PFMetalOptimizerV2`, and introduced multi-timescale softplus retention bands up to $t_{1/2} \approx 2,980$ bytes.
- **Phases 21–24 (Unified Architecture & Sustained Pretraining)**: Consolidated multi-timescale bands, associative matrix memory, and 3-stage hierarchy into `PFUnifiedNeuralArchitectureV1` (`874,425` parameters); proved $\exp(-\text{softplus}(z)) \equiv \sigma(-z)$ to eliminate `0x00` null-byte overflow; calibrated square-root second-moment quantization ($s = \sqrt{v}$, $\cos(\Delta W) = 0.9814$); and ran sustained pretraining to step `44,100` (`2,822,400` supervised bytes).
- **Phase 25 (Forensic Recovery, Balanced Bilingual Learning & 10M Expansion)**: Resolved prompt-boundary and UTF-8 CLI bugs, reconstructed a clean `50/50` English-Turkish corpus, accelerated Metal GPU training `16.07x`, implemented 4-slot atomic state persistence and non-deadlocking `SIGINT`/`SIGTERM` shutdown, and expanded `874K -> 10.13M` (`PFUnifiedNeuralArchitectureV2-10M`).

---

## 3. Mathematical Foundations & Architecture Evolution

### 3.1 Multi-Timescale Sigmoid-Gated Recurrence (`PFAdaptiveMemoryV6`)
Each band $k \in \{\text{fast}, \text{mid}, \text{phrase}, \text{slow}, \text{ultra}\}$ ($B_d = 256$ in `V2-10M`, $64$ in `V1`) updates under `<DOC_RESET>` (`258`) mask $m_t = \mathbb{I}[c_t \neq 258]$:

$$a_{k,t} = \sigma\!\left(-(x_t W_{R,k} + b_{R,k} + \tilde{u}_{k,t})\right), \quad \tilde{s}_{k,t} = a_{k,t} \odot (m_t s_{k,t-1}) + \sigma(x_t W_{G,k} + b_{G,k}) \odot \tanh(x_t W_{B,k} + b_{B,k})$$

followed by per-band RMS normalization. Retention biases span five linguistic horizons: Fast ($b_R = +1.50, t_{1/2} \approx 0.41\text{ B}$), Mid ($-0.50, 1.46\text{ B}$), Syntactic Phrase ($-3.52, 24.0\text{ B}$, added in `V2-10M`), Slow ($-2.50, 8.79\text{ B}+$), and Ultra-Slow ($-8.366, 2,980\text{ B}$).

### 3.2 Error-Corrective Associative Matrix Memory
A bounded key-value matrix $M_t \in \mathbb{R}^{d_k \times d_v}$ (`128 x 256` in `V2-10M`) applies selective erasure before outer-product writing:

$$M_t = (m_t M_{t-1}) \odot \left(\mathbf{1} - (w_t e_t)\mathbf{1}^\top\right) + w_t (k_t v_t^\top), \qquad r_t = q_t^\top M_t, \quad q_t = \frac{\tanh(x_t W_Q)}{\sqrt{d_k}}$$

### 3.3 Context-Modulated Hierarchy (`768 -> 1152 -> 1536`)
Unlike `V1` where feed-forward stages saw only $x_t$, `V2-10M` modulates every stage with recurrent readout $h_{\text{mem},t} \in \mathbb{R}^{1280}$:

$$h_t^{(1)} = \text{ReLU}\!\left(x_t W_1 + b_1 + g^{(1)} \odot \tanh(h_{\text{mem},t} W_{m\to 1})\right)$$

and analogously for Stages 2 and 3 (via a rank-`96` context bottleneck), before `LayerNorm([h_t^{(3)} || h_{\text{mem},t}])` projects to `264` calibrated logits.

---

## 4. Optimization & Native Metal Acceleration

1. **Fused 17-Projection GEMM**: Concatenating all 17 input projection matrices into a single contiguous weight tensor turns 2,176 small kernel dispatches per `128`-byte sequence into **one high-occupancy Metal GEMM**.
2. **GPU-Resident Clipping & 8-Bit Moments**: `GradientEngine.clipGradientsGPU` eliminates 84 per-step `.item()` CPU synchronization stalls, while `PFMetalOptimizerV2` quantizes $m$ and $s = \sqrt{v}$ into `Int8` blocks ($B_q = 32$) with denominator safeguard $\max(\sqrt{\hat{v}_t} + \epsilon, 0.05|\hat{m}_t|)$, saving `71.88%` optimizer-state memory.

---

## 5. Dataset Methodology & Continual Learning

`PFNativeCorpusReconstructor` audited `20,120,677` raw bytes, stripping `210,292` `roff`/`pod2man`/HTML artifacts (`17.01 MB` removed) and deduplicating via SHA-256 and 6-shingle MinHash into **`3,114,547` unique bytes (`269` documents: `49.52%` English, `50.48%` Turkish)**. `PFAdaptiveCorpusScheduler` reweights `(language, domain)` deficits dynamically, achieving **`0.0%` catastrophic forgetting** on prior technical English (`2.6361 -> 2.5854` NLL) while reducing Turkish general NLL from `10.2127` to `4.1621` nats in controlled 60-step continual-learning tests.

---

## 6. Knowledge-Preserving Expansion & Benchmark Results

Expanding `Phase 25 Improved V1` (`874,425` params, step `46,600`) into `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` params) via $4\times$ subspace-isometric replication with zero-sum $\pm\Delta$ symmetry breaking (`\epsilon = 5\times 10^{-4}`) yielded:

- **$t=0$ Zero-Shot Fidelity**: `Source Val NLL = 2.219913` vs. `Expanded Val NLL = 2.219920` (`Mean JSD = 3.12e-7` nats, `RelErr = 0.0119%`), compared against `27.8798` for naive zero-padding and `5.5722` for random initialization.
- **Post-Expansion Generalization (`+300` steps / `152,400` bytes)**: Held-out bilingual **Test NLL `2.0864` nats** (`3.010` BPB, `8.06` perplexity, `31.64%` Top-1, `77.34%` Top-5), improving over both Improved 874K (`2.1363` Test NLL, `10,045.8 B/s`) and fresh random 10M at equal 300 steps (`2.2110` Test NLL).
- **State Continuity & Graceful Shutdown**: 12-step cold-restart equivalence achieved `MaxWeightDiff = 2.55e-5` (`4.1480498` vs. `4.1480503` loss), and live OS `SIGINT` and `SIGTERM` tests exited with code `0` after saving verified `graceful_shutdown/` bundles.

---

## 7. Failed Experiments & Scientific Limitations

1. **Zero Contextual Reasoning Accuracy (`0/32`)**: Across associative recall, multi-KV binding, `64B+` distractor retrieval, compositional rules, and single-digit arithmetic, exact-match accuracy was `0.0%`.
2. **Semantic Linear Probe Near Chance**: Hidden states linearly separated byte categories (`100%`), Turkish vowel harmony (`100%`), sentence boundaries (`98.68%`), and word boundaries (`86.84%`), but failed on Natural vs. Technical semantic domain (`44.08%–52.63%`).
3. **Multi-Horizon ($t+2$) Auxiliary Loss**: Yielded `3.7619` vs. `3.7653` baseline validation NLL (`auxBeneficial = false`).
4. **Generation Coherence & Corpus Scale**: Outputs are 100% free of `roff` formatting macros (`84 -> 0`), but remain at the emergent lexical/sub-syntactic stage with frequent EN/TR code-switching due to limited unique corpus size (`2.97 MB` total; `8,177` unique dialogue bytes) and short post-expansion adaptation (`300` steps on `10.13M`).

---

## 8. Future Research Objectives (Phase 26+)

Phase 26 will focus on: (1) expanding clean open-license English/Turkish prose and multi-turn dialogue corpora to `50 MB–250 MB+`; (2) running multi-hour (`8h+`) sustained pretraining on `PFUnifiedNeuralArchitectureV2-10M`; (3) response-masked conversational consolidation (`responseLossMask`); and (4) custom Metal parallel prefix-scan kernels to scale unified pretraining toward `50M–1.02B` parameters.
