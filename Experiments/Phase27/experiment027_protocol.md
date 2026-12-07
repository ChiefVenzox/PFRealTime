# Phase 27 diagnostic protocol (frozen before model measurements)

Date: 2026-12-07 (Europe/Istanbul). This is an audit of the completed Phase 26 checkpoint, not production training. The observed source architecture will be reported from checkpoint metadata and decoded tensors; the user-supplied V1/874,425 value is an unverified claim until tested.

## Immutable inputs and controls

- Production checkpoint: `Checkpoints/phase26_fp32_completion_20261207/latest` (read only).
- Corpus: `Datasets/corpus_phase26` (read only). Existing Phase 26 source checkpoint and rollback backup are also read only.
- Diagnostic output: `Experiments/Phase27/` only; no checkpoint write to production directories.
- All model experiments use Swift 6, MLX-Swift, native Metal scan where applicable. No external weights.
- Fixed seed: 270027 for audit probes and random baseline; 270029 for controlled decoding; 270031 for the optional bounded micro-overfit. Every raw result records its seed.
- Machine: Apple M5, 10 CPU cores, 24 GB unified RAM. Record actual OS, Swift, MLX package version, GPU mode, dataset/weight hashes in `experiment027_integrity_manifest.json`.

## Predeclared acceptance rules

| Gate | Predeclared rule | Failure interpretation |
| --- | --- | --- |
| A integrity | Checkpoint SHA-256 equals metadata; 67 model tensor keys/shapes load; all model and FP32 optimizer values finite; optimizer state matches each tensor shape; original and backup hashes unchanged after audit. | Any mismatch blocks inference from that checkpoint. |
| B reproduction | Re-run the Phase 26 24,576-byte held-out protocol and full test-document protocol. BPB within 0.0002 of stored source/final results; final checkpoint validation NLL within 0.001 of metadata if exact same validation procedure can be reconstructed. | Discrepancy is investigated, not silently rounded away. |
| C mathematics | On fixed synthetic sequences, mean NLL equals independently gathered token log-probabilities within 1e-4; masked positions have no effect; prefixes before a changed future token differ by at most 1e-4; sampled finite-difference gradient relative error <= 5e-2 when magnitude > 1e-5; full versus incremental logits max absolute error <= 2e-2, with sequence reset cases reported separately. | Failed target alignment, future leakage, or causal mismatch is a critical blocker. |
| D semantics | Evaluate at least 15 capability categories in English and Turkish with separate development and held-out examples, fixed prompts, answers, distractors, and controls. Report exact, acceptable, rank-1, and context-sensitive scores even if zero. No accuracy target is required for *diagnostic completion*. Capability evidence requires held-out acceptable accuracy > 50% and correct-context answer advantage > 0.02 nats over both shuffled and context-free controls. | Below threshold means no supported semantic-capability claim, not an invalid audit. |
| E root causes | Each major hypothesis is classified CONFIRMED, SUPPORTED, INCONCLUSIVE, REJECTED, or NOT TESTABLE with quantitative evidence, severity, confidence, cost, correction, and implementation risk. | Missing controls or evidence force INCONCLUSIVE/NOT TESTABLE. |
| F reproducibility | Every requested CSV/JSON/Markdown deliverable and both PDF reports exist; deterministic seeds, hashes, commands, raw prompts/responses, and failures are recorded. | Missing artifacts make Phase 27 PARTIAL. |

## Planned experiments and bounds

1. **27.01 baseline:** Reproduce source and final checkpoint test metrics with the same Swift evaluator; inspect metadata, shapes, optimizer, validation, partition disjointness. Keep 24,576-byte and complete-document aggregates separate.
2. **27.02 tokenizer:** UTF-8 byte round trips for deterministic English/Turkish/Unicode/whitespace/numeric/rare-word cases, all 256 single bytes, invalid UTF-8 decoder behavior, control IDs, byte frequencies, and bytes per Unicode scalar/word. Record data loss count and special-token effects.
3. **27.03 objective:** Synthetic 8- and 32-token sequences, explicit shifted-target manual log-probability, masks, finite-difference gradient, future perturbation, reset boundary. No training.
4. **27.04 inference:** Compare full sequence with stepwise Metal inference, fresh/cached states, reset behavior, greedy/temperature/top-k/top-p with seed 270029, and EOS handling. Record each discrepancy.
5. **27.05 propagation:** Fixed prompts with one earlier byte changed at distances 8/16/32/64/128/256/512/1024 where supported; compare final distributions, hidden activation variance, context sensitivity and effective-rank proxy. No architectural modification.
6. **27.06 semantics:** Deterministic bilingual cases covering all 15 categories. One development and one held-out case per category/language at minimum. Freeze answer variants and distractors before running; held-out prompts are never used to tune decoding. Greedy generation cap 64 bytes per case. Rank responses against equal-length semantic alternatives where possible.
7. **27.07 generalization:** Classify exact, paraphrase, contradictory, unseen-combination and context-free probes; scan train-document exact overlap. Do not treat zero literal overlap as proof of conceptual novelty.
8. **27.08 capacity:** Test fixed facts at 8/16/32/64/128/256/512/1024 byte distances with distractors; score answer likelihood and rank. Do not change the model's context implementation.
9. **27.09 bounded micro-overfit:** Only if objective/inference checks do not already explain failure. Isolated copy, at most 40 optimizer steps on <= 4 synthetic sequences, LR <= 1e-4, gradient clip 1, no production checkpoint write. Predeclared learnability signal: train NLL drops >= 20% while held-out relationship NLL is separately reported. Stop after 40 steps regardless of result.
10. **27.10 capacity/parameters:** Count all tensors by component; record nonzero fractions, magnitude, participation-ratio rank proxy for selected matrices, and selected gradient norms. Do not infer absolute effective rank from a proxy.
11. **27.11 BPB decomposition:** Use disjoint held-out bytes; report category-weighted NLL/BPB for letters, whitespace, punctuation, digits, other bytes, sequence positions and domains. Compare with semantic scores without causal inference.
12. **27.12 synthesis:** Classify hypotheses with controls: random initialized, trained Phase 26, context-shuffled, target-shuffled, context-free, synthetic ground truth. Mark unexecuted controls as failures or limitations.

The final verdict is PASS only if all six diagnostic gates pass. A semantic model failure is compatible with a diagnostic PASS. Critical mathematical defects prevent Gate C and make the verdict at most PARTIAL. Phase 28 may be proposed but will not be implemented.
