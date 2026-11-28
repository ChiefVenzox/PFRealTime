# PFRealTime — Research Program, Hypotheses & Experimental Findings

**PFRealTime** investigates a specific foundational question in machine learning:

> *How much linguistic structure, temporal retention, and adaptive computation can an independent, non-Transformer stateful neural architecture acquire per parameter when trained from scratch directly on raw UTF-8 bytes on consumer Apple Silicon hardware?*

For detailed empirical tables see [`BENCHMARKS.md`](BENCHMARKS.md); for exact mathematical formulations see [`ARCHITECTURE.md`](ARCHITECTURE.md); for comprehensive bilingual narratives see [`Docs/research/PFRealTime_Technical_Research_Report_EN.md`](Docs/research/PFRealTime_Technical_Research_Report_EN.md) and [`Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.md`](Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.md).

---

## 1. Core Research Hypotheses & Empirical Status (`v0.1.0-alpha`)

| Research Pillar | Hypothesis | Status Through Phase 25 |
|---|---|---|
| **H1: Tokenizer-Free Byte Recurrence** | A `264`-symbol byte vocabulary with streaming UTF-8 decoding can learn English and agglutinative Turkish orthography without subword tokenizers. | **Validated at lexical/morphological level**: `100%` UTF-8 validity on Improved 874K, `100.0%` Turkish vowel-harmony probe accuracy, `86.84%` word-boundary probe accuracy (`V2-10M`). Full syntactic fluency remains open. |
| **H2: Multi-Timescale + Associative State** | Combining exponential half-life bands (`0.41 B .. 2,980 B`) with an error-corrective outer-product matrix $M_t$ outperforms single-scale recurrence per parameter. | **Validated on language-modeling NLL**: `PFUnifiedNeuralArchitectureV1` (`874K`) achieves `2.1363` Test NLL (`3.082` BPB), outperforming smoothed $N$-gram baselines (`3.6858` Bigram) and short-run vanilla RNNs at strictly $O(1)$ inference state memory. |
| **H3: Subspace-Isometric Knowledge Expansion** | Learned representations in a compact recurrent-associative model (`874K`) can be transferred at $t=0$ into a `10.13M` model without loss spikes. | **Validated**: `Mean JSD = 3.12e-7` nats (`Val NLL: 2.219913 -> 2.219920` at $t=0$), versus `27.88` nats for naive zero-padding and `5.57` nats for random init. |
| **H4: GPU-Resident 8-Bit Optimization** | Block-quantized `Int8` moments (`m` and $\sqrt{v}$) on Metal GPU can match FP32 AdamW update geometry while cutting optimizer RAM by `>70%`. | **Validated**: `71.88%` optimizer-state memory reduction, $\cos(\Delta W) \approx 0.98$, and `16.07x` throughput acceleration (`625 -> 10,045.8 B/s` on `874K`) once projections and clipping are fused on GPU. |
| **H5: Emergent Zero-Shot Symbolic Reasoning** | Compact byte-level stateful pretraining (`~5.5 MB` exposure) yields exact multi-step key-value recall and arithmetic reasoning. | **Falsified / Unsuccessful at current scale & exposure**: `0 / 32` (`0.0%`) exact-match accuracy across 5 reasoning benchmarks, though cross-entropy conditioning beats state-reset baselines on multi-KV and morphological rules. |

---

## 2. Key Diagnostic Lessons from Phases 1–25

1. **Data Hygiene Dominates Architecture Tweaks**: Between Phases 21 and 24, `44,100` optimization steps on a `99.89%` English `pod2man`/`roff`-dominated corpus caused the model to emit syntactically structured Perl manual macros (`\f(CW\*(C`, `"\"\(bu\" 4"`) in response to `"Hello, how are you?"`. Reconstructing a clean `50/50` English-Turkish corpus (`210,292` macros removed) and scheduling deficits dynamically (`PFAdaptiveCorpusScheduler`) eliminated `100%` of `roff` artifacts (`84 -> 0`) within `2,500` steps.
2. **Subtle Inference Boundary Bugs Mask Learned Representations**: Feeding the final prompt byte $x_T$ twice on generation step 0 distorted prompt-boundary probabilities (`Mean JSD = 0.0891` nats), while single-byte `String(bytes:encoding:)` calls silently dropped multi-byte UTF-8 Turkish output bytes.
3. **Persistent State Self-Contamination**: Carrying uncurated model generations forward in persistent recurrent state (`persistent` mode) amplified domain attractors `4x` in Phase 24 (`JSD = 0.0346` nats vs. clean reset), whereas updating persistent memory strictly on user turns (`user_input_only`) reduced drift by `84%`.
4. **Numerical Identities Prevent Silent FP32 Divergence**: Replacing $\exp(-\text{softplus}(z))$ with $\sigma(-z)$ and bounding output-head initialization variance ($\sigma^2 \le 0.15$) permanently eliminated `0x00` null-byte collapse and `NaN` weight corruption.
5. **Single-Slot Checkpointing Loses Best Generalization**: Overwriting a single weights file lost Phase 24's step-`40,200` validation minimum (`2.1652` nats), motivating atomic four-category persistence (`latest/`, `best_validation/`, `historical/`, `graceful_shutdown/`) and dedicated background-queue `SIGINT`/`SIGTERM` handling.

---

## 3. Open Scientific Problems for Phase 26+

1. **Corpus Volume Bottleneck**: `2.97 MB` of unique cleaned text (`8,177` unique bytes of native dialogue) is far below the data regime required for `10,130,329` parameters to acquire broad syntactic fluency and world regularities without multi-epoch memorization.
2. **Sequential Recurrence Scan Overhead at `10M+` Scale**: Although input projections are fused into a single Metal GEMM, the recurrent loop over $T=128$ steps still launches per-step elementwise/matrix ops (`1,934.6 B/s` effective on `V2-10M`). Custom Metal parallel prefix-scan kernels are needed to scale unified training toward `50M–1B`.
3. **Bridging Statistical Compression to Reasoning**: Achieving `0/32` exact match on associative and symbolic reasoning demonstrates that low byte-level perplexity (`8.06`) does not automatically yield exact algorithmic recall or conversational comprehension.
