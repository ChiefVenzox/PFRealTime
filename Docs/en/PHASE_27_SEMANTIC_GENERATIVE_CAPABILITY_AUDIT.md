# PFRealTime — Phase 27 Semantic and Generative Capability Audit

**Date:** 7 December 2026 · **Verdict:** **PARTIAL** · **Scope:** diagnostic audit of the completed Phase 26 checkpoint. No production architecture change, production training, or Phase 28 implementation.

## Executive summary

The Phase 26 independent sample result was reproduced exactly at **2.115358 → 2.061087 BPB**; the complete test-document result was reproduced at **1.913521 → 1.828310 BPB**. Yet greedy generation produced **0/30 acceptable answers** on a new bilingual held-out semantic set. Correct-answer ranking among two candidates was **23/30** for the final checkpoint, **24/30** for the Phase 26 source checkpoint, and **17/30** for a random model. The audit does not demonstrate semantic-ranking improvement during Phase 26. The correct answer's average advantage over a word-shuffled context was only **0.0000133 nats per answer byte**; replacing an answer with its contradiction reversed the ranking in only **7/28** applicable cases.

The predeclared **0.02 maximum absolute logit** threshold for full-sequence versus incremental inference failed: observed maximum **2.24434**, with one argmax change across 27 positions. The maximum probability-distribution Jensen–Shannon divergence was small (**0.0000691 nats**) in that probe, so this discrepancy alone cannot explain the poor conversation results. Target alignment, masking, causality, and the finite-difference gradient test passed. Gate C therefore fails and the final diagnostic verdict is **PARTIAL**. Poor generation results are reported without claiming unverified semantic capability.

## Reference, integrity, and corpus separation

The request's V1/874,425-parameter baseline is inconsistent with the actual checkpoint. Metadata and 67 decoded parameter tensors identify **PFUnifiedNeuralArchitectureV2-10M with 10,130,329 parameters**, at step **294,860** after **28,800.026 seconds** of recorded sustained training. The FP32 AdamW normalized step cap is **20**. Weight SHA-256 is `2b952911f9f0f11890875f4bebc89452ef66d7b4737596b265cd3f863af26ade`; optimizer SHA-256 is `3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518`. We found no nonfinite weights, moments, or variances, no negative variances, and no optimizer-shape mismatch. Stored hashes for the source checkpoint and all **2,018** backup files still match.

The corpus contains **8,759 training documents / 47,768,880 bytes**, **758 validation documents / 4,538,750 bytes**, and **763 test documents / 4,171,964 bytes**. Cross-partition exact-content SHA-256 overlap and original document-identifier overlap are both zero. This does not rule out near duplicates or semantic contamination. Corpus manifest SHA-256: `46179f769002b2a995305c1af710934409d58b556f3b59e8b8d86e64caab996b`; record-list SHA-256: `552d1f5628fae0cf40c73105a0af1315379483430fa568b3e8f08ae1bff099e2`.

## Protocol and controls

The [protocol](../../Experiments/Phase27/experiment027_protocol.md) was frozen before measurement. Fixed seeds were **270027** (audit and random model), **270029** (decoding), and **270031** (micro training). Hardware was an Apple M5 with 10 CPU cores and 24 GB unified memory; experiments used Swift 6, MLX-Swift, and Metal where applicable. Production checkpoints and datasets were read only. One isolated diagnostic copy received **40** FP32 AdamW steps on four short synthetic answers at learning rate **1e-4** and clip norm **1**; no diagnostic weights were written into a production checkpoint.

The semantic benchmark has **15 categories × two languages × development and held-out cases = 60 cases**, with fixed prompts, expected answers, and distractors. The predeclared capability criterion was **>50% acceptable held-out free generation** and **>0.02 nats per answer byte** of correct-context advantage over both context-free and shuffled-context controls. It was not met. A completed diagnostic measurement is distinct from a capability pass.

## Experiments 27.01–27.04: baseline and implementation correctness

**27.01 — Baseline reproduction.** The same Swift evaluator scored **23,934 targets** in the 24,576-byte independent sample and **4,172,663 targets** in complete test documents. Source/final sample BPB: **2.115358/2.061087**. Source/final complete BPB: **1.913521/1.828310**. All four absolute differences from the recorded results were **zero** (predeclared tolerance 0.0002). Final complete-test NLL was **1.267288** and perplexity **3.55121**. Fresh validation NLL **1.412091** exactly matched checkpoint metadata (tolerance 0.001). Language diagnostic subsets yielded EN **2.042993 BPB** on 15,868 targets and TR **2.032267 BPB** on 15,870; these small subsets are not all-document language estimates. Sample and complete-document evaluations remain separate.

**27.02 — Tokenizer integrity.** Valid UTF-8 cases including Turkish/English text, whitespace, numbers, and rare words round-tripped with **zero loss**. All 256 raw byte tokens were injective with **zero collisions**. Training-byte entropy was **4.9868 bits/byte**; the sample averaged **1.053 bytes per Unicode scalar** and **7.192 bytes per whitespace word**. Invalid UTF-8 remains byte-preserving at the token level but becomes U+FFFD on text decoding. A real boundary defect exists: `C3, <DOC_RESET>, A9` decodes as a single `é`, because the streaming decoder retains an unfinished UTF-8 scalar across reset. This is not general valid-text information loss and does not establish the main semantic cause.

**27.03 — Objective integrity.** Manual shifted-target NLL differed from implementation by **2.09e-7**; masked NLL differed by **4.11e-8**. Changing a masked final target changed loss by **zero**, and changing a future token changed preceding logits by **zero**. Relative finite-difference error for a final-output bias gradient was **2.24e-5** against a 0.05 bound. Shuffled-target manual NLL was **6.0467** versus **4.7720** original. Causality here comes from recurrent state and scan, not a Transformer attention mask. Teacher forcing uses `inputs=tokens[0..<T-1]` and `targets=tokens[1..<T]` correctly.

**27.04 — Autoregressive inference.** Repeated cached versus full inference had **zero** difference. EOS, greedy, temperature, top-k/top-p, stable softmax with extreme logits, and deterministic seeded sampling checks passed. Full versus incremental maximum absolute logit error was **2.24434** on plain text and **0.27246** with a middle reset. Metal versus sequential scan reached **1.45247**; sequential scan versus step reached **0.79187**. A random initialized model showed only about **7.7e-5** maximum full-versus-step error. This is a numerical path-consistency failure, not merely a decoding-choice issue. The first divergent internal memory term has not been isolated. The maximum dialogue-distribution difference was approximately **1.05e-5 nats**, so the observed inconsistency is not assigned sole responsibility for incoherent answers.

## Experiments 27.05–27.08: information flow and meaning

**27.05 — Activations and routing.** On one fixed 64-byte prompt, the trained model's near-zero activation fractions in stages 1/2/3 were **97.68% / 87.01% / 85.17%**, versus **50.34% / 47.00% / 49.61%** for a random model on the same prompt. Final normalized-representation variance was **0.1246**, logit variance **495.46**, and **79.89%** of absolute logits exceeded 5. Centered hidden-state participation-ratio rank proxy was **17.03/63** across 64 positions. These results support an investigation of sparse active routes and calibration; a single prompt does not prove global representation collapse.

**27.06 — Bilingual semantics.** Every one of the 15 categories has Turkish and English development and held-out cases. Raw prompts, alternatives, and generations are in the [benchmark JSON](../../Experiments/Phase27/experiment027_semantic_benchmark.json). Acceptable free generation was **0/30** in both development and held-out sets. Held-out two-candidate rank-1 was final **23/30**, source **24/30**, random **17/30**. Candidate ranking is not a substitute for free generation. Each category has only two held-out examples, making category rates imprecise. Candidate scores use mean NLL per byte; answer priors and length effects remain possible.

**27.07 — Memorization versus generalization.** None of the 30 held-out contexts and one held-out question appeared as exact byte strings in training data; exact overlap absence does not prove conceptual novelty. Correct context improved answer NLL over no context by **0.03749 nats/answer byte**, but over word-reversed context by just **0.0000133**. Contradictory context flipped the answer ranking in **7 of 28** applicable probes. A separate 12-item fixed-question control found only **0.00678 nats** of NLL penalty for shuffling question bytes; paraphrasing improved mean NLL by **0.03573 nats**. Strong semantic use of context is unsupported.

**27.08 — Effective context.** The synthetic test counterbalanced both color assignments in English and Turkish, with and without a competing fact, at 8–1,024-byte distances: **64 conditions**. Correct-answer rank was **4/8 = 50% at every distance**. Mean correct-answer advantage over no context was **−0.0371 nats/answer byte at 8 bytes** and **−0.7170 at 1,024 bytes**. No distance met the predeclared 75% rank plus 0.02-nat signal. The configured training chunk is 1,024 bytes and inference has no explicit hard truncation. This probe cannot identify a natural-language memory horizon because it fails already at the shortest distance.

## Experiments 27.09–27.11: learnability, utilization, and BPB

**27.09 — Bounded micro overfit.** On an isolated copy, four short examples trained for 40 FP32 AdamW steps reduced mean training NLL **3.29139 → 0.19142**, a **94.18%** reduction above the predeclared 20% learnability threshold. No nonfinite values occurred. Held-out entity NLL improved **2.5124 → 2.2116**, but held-out composition worsened **3.9941 → 4.2973**. This demonstrates local fitting, not compositional generalization. No trained copy was saved to production.

**27.10 — Parameter efficiency.** Of **10,130,329** parameters, 30.12% are in hierarchical stages, 29.18% in memory, 26.96% in context modulation, 7.40% in final output, and 1.33% in the embedding. The **507,408 early-exit parameters (5.01%)** had zero gradient on a measured production-loss batch: auxiliary loss is disabled and measured inference forces `allowEarlyExit=false`. They are unused on that path. Final-output participation-ratio rank proxy was **4.95** in the source checkpoint, **5.10** at completion, and **241.26** in a random model. This is not algebraic matrix rank and does not show that Phase 26 reduced rank. One-batch gradients are not a lifetime utilization estimate.

**27.11 — BPB decomposition.** Within the same 23,934-target independent sample, total change was **−0.05427 BPB**. ASCII letters improved **−0.07517**, non-ASCII UTF-8 bytes **−0.07975**, digits **−0.16441** (278 targets), and punctuation **−0.01844**; whitespace worsened **+0.02388**, rare bytes **+1.26045** (103 targets), and control tokens **+2.78033** (42 targets). Bytes seen in the preceding 256 but not 32 positions improved **−0.12748**; this is a repeated-byte proxy, not proof of long-range semantics. Scientific-domain rows improved **−0.15112**, dialogue **−0.12749**, while mathematics worsened **+0.01264**. Domain samples may overlap; do not sum them into the overall result. BPB improvement did not coincide with better candidate ranking in this 30-item set (24/30 → 23/30), but the set is too small for a causal or definitive regression claim.

## 27.12 — Root-cause assessment

The [complete root-cause matrix](../../Experiments/Phase27/experiment027_root_cause_matrix.csv) records each hypothesis's mechanism, evidence, reproducibility command, severity, confidence, computational impact, possible correction, and implementation risk.

| Finding | Classification | Limit |
| --- | --- | --- |
| Weak free generation and semantic conditioning | **SUPPORTED** | 0/30; shuffled-context advantage near zero; 7/28 contradiction flips. Exact architectural cause remains unproven. |
| Sequence/incremental numerical disagreement | **CONFIRMED** | 2.24434 logit maximum and one argmax change; distribution effect small; first internal source not isolated. |
| Unused early-exit allocation on production path | **CONFIRMED** | 5.01% of registered parameters, zero measured gradient and disabled auxiliary path. |
| Sparse stages and concentrated output spectrum | **SUPPORTED** | One prompt and rank proxies; no claim of universal collapse. |
| Dialogue data imbalance and weak supervision | **SUPPORTED** | Earlier forensic audit found only 87 KB Turkish dialogue in 9.51 MB dialogue; this audit did not independently recrawl quality. |
| Valid UTF-8 tokenizer loss, target-shift error, future leakage | **REJECTED** | Direct synthetic checks passed. |
| Parameter count as primary limit; FP32 optimizer instability | **INCONCLUSIVE** | No equal-budget scale or optimizer comparison in this phase. |
| Interpreting BPB as semantic success | **CONFIRMED interpretation error** | BPB improved while held-out free generation was 0/30. |

The previous [dialogue corpus forensic audit](../tr/DIALOGUE_PIPELINE_FORENSIC_AUDIT.md) supplies separate evidence about data and role tokens. Its findings are not presented as newly reproduced measurements here.

## Acceptance gates and verdict

| Gate | Outcome | Evidence |
| --- | --- | --- |
| A Integrity | **PASS** | Final/source/backup hashes; finite 67 tensors and optimizer state. |
| B Baseline reproduction | **PASS** | Four BPB results match exactly; validation NLL difference zero. |
| C Mathematical correctness | **FAIL** | Target/mask/gradient checks pass; full/incremental 2.24434 exceeds 0.02. |
| D Semantic measurement | **PASS (measurement)** | 15 bilingual categories with development/held-out controls; capability criterion failed. |
| E Root-cause evidence | **PASS** | Thirteen classified hypotheses and explicitly unresolved causes. |
| F Reproducibility | **PASS** | Source, raw JSON, CSV, frozen protocol, bilingual Markdown/PDF, and commands. |

**Final verdict: PARTIAL.** Most diagnostic objectives were completed, but the frozen inference-equivalence gate failed. The BPB result and the lack of demonstrated conversational ability are separate findings.

## Prioritized Phase 28 research direction — no implementation performed

1. **Mathematical inference equivalence:** compare intermediate memory states across Metal scan, sequential scan, and single-step inference on the same short sequences to locate the first difference; report probability and argmax consequences under fixed thresholds. Validate any kernel correction in a separate prototype.
2. **Conditional data and evaluation:** make small, provenance-tracked, held-out-clean Turkish and English sets with balanced short responses, context reversals, contradictions, and free-generation scoring. Address the previously measured 87 KB Turkish dialogue share and very long answer distribution directly.
3. **Information routing and parameter efficiency:** run isolated equal-compute ablations of stage activation density, output spectrum, memory queries, and the 5.01% unused early-exit allocation. Judge changes with held-out context controls as well as NLL.
4. **Scaling decision:** discuss more parameters or another optimizer only after controlled efficiency tests. Four-example memorization does not establish a scaling requirement.

## Evidence and reproduction

[Experiment summary](../../Experiments/Phase27/experiment027_summary.md) · [metrics](../../Experiments/Phase27/experiment027_metrics.csv) · [failures](../../Experiments/Phase27/experiment027_failures.md) · [reproduction guide](../../Experiments/Phase27/experiment027_reproducibility.md) · [combined raw results](../../Experiments/Phase27/experiment027_results.json). All numbers come from recorded raw JSON. The English PDF copy is under `output/pdf/`.
