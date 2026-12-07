# Phase 28 experimental protocol — frozen before Phase 28 numerical measurements

Date: 2026-12-07 (Europe/Istanbul). Protected reference: `Checkpoints/phase26_fp32_completion_20261207/latest`, V2-10M, 10,130,329 parameters. Phase 27 raw evidence is the historical baseline. `integrity_before.json` was generated before this protocol and passed for the final weights, FP32 optimizer, source checkpoint, and all 2,018 backup files.

## Execution boundary

Phase 28A is mandatory before semantic training. If any required 28A criterion fails, work is restricted to bounded numerical diagnosis, minimal mathematically justified fixes, decoder correction, and their regression measurements. No Phase 28B–E training, no production checkpoint migration, and no eight-hour run until 28A passes. An unachieved gate is reported as a blocker, never relabeled as a pass.

## Fixed numerical suite and acceptance

1. Use the exact Phase 27 trained plain, leading-reset, middle-reset, and dialogue token streams, plus random initialized controls and deterministic repeated-byte/reset probes. Fix audit seed 280028. Evaluate full Metal sequence, full sequential sequence, and incremental step with the same checkpoint and initial state. Compare every output position, argmax, maximum absolute logit difference, and maximum Jensen–Shannon divergence in nats.
2. **Gate 28A logit rule:** for every trained test, maximum absolute full-Metal versus incremental-step logit difference <= **0.02**. An argmax difference is allowed only if the top-two logit gap in both paths is <= **0.02**; otherwise it fails. The Phase 27 value 2.24434 fails. This threshold will not be relaxed.
3. Trace intermediate embedding projections, five recurrent band states, associative matrix state/retrieval, fused memory output, three hierarchical stages, normalization, and final logits at each position. Record the first component/position where absolute difference exceeds **1e-4**, plus maximum difference by component. A small Double-precision native Swift recurrence checks the mathematics of `s_t=(a_t s_{t-1}+u_t)/sqrt(mean((a_t s_{t-1}+u_t)^2)+1e-5)` and `M_t=(1-e_t w_t)M_{t-1}+w_t k_t v_t^T`; its result is a reference for controlled scalar/vector inputs, not a replacement for GPU training.
4. Test reset semantics with a reset at the first and middle position. Test `C3, DOC_RESET, A9` decoding: no Unicode scalar may merge across reset; valid UTF-8 text within a document must still round trip exactly. Regression tests must pass.
5. Recheck shifted-target manual NLL within **1e-4**, masked-target invariance, no future-prefix logit change above **1e-4**, finite-difference gradient relative error <= **0.05** where gradient magnitude >1e-5, and all finite checkpoint values. Reevaluate the original Phase 26 sample/complete test BPB and any corrected inference-path BPB separately; do not silently substitute one for the other.
6. A correction that changes the mathematical checkpoint function requires a compatibility analysis. Reusing the original FP32 optimizer state is prohibited until equivalence and migration are demonstrated. Keep all experimental weights in `Checkpoints/phase28_semantic_learning/` only.

## Conditional semantic curriculum protocol (only after 28A passes)

- Native Swift deterministic data generator, seed **280041**, balanced TR/EN and counterbalanced answers; partitions by held-out entity pair, relationship combination, and template family. Save exact prompts/answers, provenance, hashes, leakage audit, and controls. The Phase 27 benchmark is read only.
- Seven curriculum levels: single and multiple entity attributes, directional relationships, negation/contradiction, two-hop composition, small numerical/logical relations, and multi-turn dialogue/unknown answers. Predeclare normalization: Unicode case folding, outer whitespace/punctuation trim, no answer inferred from a candidate list. Main result is one greedy answer capped at 64 UTF-8 bytes; sampled generation is secondary.
- Freeze a development set for model choice and a separate Phase 28 held-out test before training. At least 40 basic held-out cases per language and at least 20 counterfactual pairs per language; report Wilson 95% intervals. Pair success requires both answers correct.
- Four matched adaptation arms from isolated Phase 26 copies: complete-sequence language modeling, answer-only masked NLL, counterfactual margin objective, hybrid. Initial diagnostic ceiling **100 optimizer steps per arm**, FP32 AdamW LR <= **1e-4**, clip norm **1**, identical example ordering and processed-byte record. Increase to at most **400 steps per arm** only if development both-correct accuracy increases by >= **10 percentage points** over immutable baseline and no nonfinite values occur. No hyperparameters chosen on held-out tests. If a required arm cannot be executed, record the reason.
- Candidate selection is development-only in order: math correctness, both-correct contextual use, greedy answer accuracy, unseen-combination generalization, Phase 26 language modeling preservation, compute, parameter efficiency. Evaluate the locked test exactly once after selection. Record every raw generation and failed case. No parameter increase above 10,130,329.

## Mandatory final gates

- A mathematical/inference: conditions 1–6 above, especially <=0.02 full/step logit difference and decoder reset fix.
- B data: exact and semantic-group split disjointness, answer balance, deterministic generation and hashes.
- C basic semantics: each language >=75% acceptable greedy and candidate rank; paired contradiction both-correct >=70%; correct context advantage >0.02 nats/answer byte over no/reordered context.
- D unseen combinations: >=60% acceptable free generation, above Phase 26 baseline and context-free control, with separate synthetic/natural/compositional scores.
- E language modeling: independent BPB <=2.10 with sample, complete-document, validation, perplexity, rare-byte, and control-token deltas reported; no hidden regression.
- F efficiency: parameter count <=10,130,329; record train/inference throughput, RAM, processed bytes and steps, and gains per computation.
- G protected integrity and reproducibility: final and source checkpoints/optimizer states and all 2,018 backups hash-match before and after; all executed experiments and failures are reproducible.

Final verdict `PASS` requires all mandatory gates. `PARTIAL` denotes completed useful work with a failed gate, `BLOCKED` an external condition preventing diagnosis, and `FAIL` verified severe regression or integrity loss. No Phase 29 implementation.
