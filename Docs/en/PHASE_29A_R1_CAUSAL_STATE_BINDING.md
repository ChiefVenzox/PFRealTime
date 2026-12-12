# PFRealTime Phase 29A-R1: Causal State Binding and Answer Selection

**11 December 2026 · Reference commit `e7ea2769bc723fffb0905fda3026a1aac3c51ba8` · Verdict: BLOCKED**

## Scope and controls

This bounded phase examined why contradictory contexts yield nearly identical answers. V2 (10,130,329 parameters, step 294860) and V3 Delta (10,130,713 parameters, preferred step 179082) were retained as separate lineages. All model execution used native Swift, MLX-Swift and Metal with TF32 disabled. The 264-symbol vocabulary, native optimizers, SwiftState control plane, and historical numerical thresholds were retained. No locked repository test answers, Git changes or push, parameter expansion, retrieval fallback, or production promotion were used.

The protocol was frozen before training. The new `pfphase29ar1` executable runs state capture, interventions, gradient checks, synthetic capacity, repository evaluation, four adaptation arms, and fixed-sample language retention. Raw outputs and the exact run commands are in `Experiments/Phase29AR1`.

## Causal state and readout

Three minimal contradictory pairs (English blue/green, Turkish mavi/yeşil, and shared-prefix red/rose) were measured at six causal boundaries and distractor distances from 0 to 1024 bytes. Independent stage reconstruction had zero reported maximum discrepancy. The relative distance is `||A-B|| / max(||A||+||B||, epsilon)`; cosine distance, variance, gate values and centered stable rank were also recorded for each component.

| Lineage | Mean matrix distance after attribute | After question | Mean output-logit distance after question | Interpretation |
| --- | ---: | ---: | ---: | --- |
| V2 | 0.599 | 0.000 | 0.00884 | The differing state enters memory but is no longer distinguishable in the recorded memory components at the question boundary. |
| V3 | 0.227 | 0.0741 | 0.00305 | Matrix information survives, while key/query and final answer distribution separate much less. |

V3 answer-boundary matrix stable rank across six contexts was about 1.50; output-logit stable rank was about 1.05. These small ranks describe the sampled variation, not semantic understanding. Exact same-state swaps reproduced baseline. Full-state swaps reversed answer-likelihood margins on the tested pairs, but yielded **0 correct unrestricted generations** at the after-question boundary. Matrix-only swaps changed likelihood modestly and did not yield correct generation. Key and query are transient projections, so they cannot be swapped independently as persistent state; their activations were measured, and upstream state was swapped. An existing V3 read-path interpolation sweep at gains 0, 0.5 and 1 yielded 0 both-correct pairs at each gain. It changed no weights or parameter count. The observations favor weak retention in V2 and weak readout/output selection in V3, without proving one exclusive root cause.

## Objective and gradient audit

The first-byte objective compares the correct and alternate byte after their shared UTF-8 prefix using a stable softplus margin. The complete-answer objective compares **summed** log probabilities including newline termination; mean-normalized scores are reported separately to expose length effects. Free generation never receives the expected answer prefix.

All seven finite-difference checks passed the retained 0.05 relative-error threshold (maximum 0.03747), covering embeddings, temporal retention, relational write/read, context modulation, hierarchical stages and final output. Every audited group received a nonzero update. Answer-versus-auxiliary gradient cosine ranged from -0.298 (context modulation) to +0.349 (relational read), showing mixed and often conflicting directions. This does not isolate a sole defective component.

## Capacity and matched adaptation arms

The frozen synthetic response-masked screen ran 48 steps on 2- and 8-pair corpora and 128 steps on 32 pairs, from random and pretrained V2 starts. Every pair had the same question in both contradictory variants. Random starts reached 0 both-correct pairs at zero distractor distance. Pretrained V2 reached 0/2, 0/8 and 2/32 respectively at zero distance. No run established robust tiny-set overfit; 16–1024-byte results are retained in `minimal_capacity.json`. This short diagnostic is not an architecture impossibility result.

All four real-data arms restarted from the same V2 checkpoint, used seed 291011, 100 AdamW steps, LR 0.0001, clip norm 1, and the same 1,865 main answer targets. General-language replay was zero in every arm. The decision and pair coefficients were 0.3 with margin 0.2 nats.

| Arm | Added objective | Both-correct /20 | Identical outputs /20 | First-byte both-correct /20 | Summed-pair both-correct /20 | Forward calls | Sample BPB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Answer only | 0 | 19 | 2 | 2 | 300 | 2.6404 |
| B | Decision | 1 | 16 | 2 | 2 | 500 | 2.5696 |
| C | Complete-answer pair | 0 | 20 | 2 | 2 | 500 | 2.5993 |
| D | Both | 1 | 18 | 3 | 3 | 700 | 2.5875 |

The immutable V2 baseline was 0/20 both-correct, 0/20 first-byte both-correct and 0/20 summed-pair both-correct. No arm met the original +10 percentage-point development improvement, equal to at least 2/20. Therefore none was extended to 400 steps. Equal main target counts did not imply equal graph cost: B/D added 200 decision targets and C/D added 1,272 negative-context targets. The fixed 4096-byte general-language sample had baseline V2 BPB 2.0493; all trained arms regressed on this diagnostic sample. It does not replace the historical 24,576-byte Gate H measurement. The V3 preferred cross-lineage sample BPB was 2.0866, also not a replacement for the historical matched Gate I failure.

## Repository knowledge and leakage

Before evaluating new records, the 97-record historical and 12-record addition were compared. Eight source-file overlaps were found; exact question, answer, symbol-family and question-template overlaps were zero. This does not rule out broader semantic leakage, and the addition was not used for training. On a bounded V3 sample, exact and predefined acceptable answers were 0/8 for seen-training recall, 0/8 for paraphrased seen-training questions, and 0/2 with source excerpts supplied in the prompt. Unseen API questions without facts were excluded from memorization scoring. The historical held-out-symbol validation remained 0/25 free generation; its eight locked test records were untouched.

## Integrity, tests and gate decision

Streaming SHA-256 checked 294 available checkpoint bundles after the run, including 286 historical bundles. Every inspected weight digest matched its metadata. All 282 pre-run scanned entries and all five historical reference bundles remained byte-identical. Metadata directories lacking a verifiable weight pair were recorded separately. Every R1 arm checkpoint was written to a new research directory and independently manifested by PFControlPlane.

The full root and PFControlPlane release builds succeeded, and both complete test suites passed. An existing corpus deduplication test initially failed because its fixture was rejected by the separate near-duplicate filter; a deterministic unique fixture was substituted. A second existing numerical test fluctuated slightly across random model starts, so its seed was fixed while preserving the 0.0005 tolerance. Focused checks passed, and the full root suite was rerun. Logs and `acceptance_matrix.json` record the final result.

Historical gates C–J remain failed or unverified. The official Phase 29 verdict is **BLOCKED**. The next research step should isolate the V2 overwrite and V3 readout transfer with an independent numerical and gradient check before considering any parameter-neutral mechanism. The present evidence does not authorize production changes.
