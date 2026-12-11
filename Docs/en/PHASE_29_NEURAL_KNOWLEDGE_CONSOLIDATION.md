# PFRealTime Phase 29 — Neural Knowledge Consolidation, Contextual Intelligence and Structural Runtime Integration

**Date:** 10 December 2026
**Reference commit:** `f92271593cc48ac6697dea2ded6254d9a15d11be`
**Official verdict:** **BLOCKED**. Phase 29A readiness work produced numerical and infrastructure improvements, but the Phase 28A-R1 semantic entry gate remains unsatisfied. Official Phase 29 has not started. No historical checkpoint, partition, or acceptance threshold was changed.

## 1. Audit and experimental boundary

The Swift 6 / MLX-Swift macOS 14 package retains the 264-symbol byte vocabulary, native Metal execution, five-band recurrent memory, and its separate V2 (10,130,329 parameters) and V3 Delta (10,130,713 parameters) lineages. An inventory of `Checkpoints`, `Storage/Checkpoints`, and `backups` found 716 checkpoint metadata files. Five reference checkpoint file sets matched their embedded hashes before work and their recorded hashes again afterward; `integrity_after.json` reports `allReferenceFilesUnchanged=true`. New A–D checkpoints live only under `Checkpoints/phase29_research/`.

The historical V2 locked semantic result remains TR 8/40 and EN 9/40 basic generation, with both-correct counterfactual pairs TR 0/20 and EN 1/20. V3 repository QA has a distinct dataset and checkpoint lineage. The historical repository dataset stays 69 SwiftCryptEngine plus 28 SwiftState records, split 64/25/8; its eight locked records were not used here. The new versioned 12-record source-linked dataset has an 8/2/2 split, exact repository revisions, source locations, symbols, MIT attribution, source digests and record digests. Within the new dataset the source files and symbol families are split-disjoint. It has **not** been used to train or test a model; cross-version semantic leakage remains to be audited.

## 2. Why likelihood improves without answer generation

For a correct answer byte sequence `y_1…y_n` and prompt `c`, teacher-forced NLL measures `−(1/n) Σ_i log pθ(y_i | c,y_<i)`. Free generation instead feeds each predicted byte back into the recurrent state. A lower NLL therefore does not establish correct first-byte selection or recovery after a wrong byte.

The repository QA supervised prefix is `<DOC_RESET><SYSTEM_CONTEXT>LANG=EN…<USER_TURN>…<ASSISTANT_TURN>`; answer bytes and EOS are the loss targets. Inference uses that same prefix. This route does not use `<GENERATE>`. All 97 historical records fit the training row, so the inspected dataset has no chunk truncation. Raw prompt-end full-sequence versus incremental logit differences are at most 0.000153 in the V3 runs; a large numerical execution mismatch is unsupported at that point.

| V3 repository checkpoint | Step | Validation teacher NLL | Free exact | Wrong first byte | EOS termination |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 176,882 | 1.876573 | 0/25 | 23/25 | 0/25 |
| Preferred | 179,082 | 1.507047 | 0/25 | 20/25 | 11/25 |
| Focused | 180,744 | 1.252227 | 0/25 | 19/25 | 22/25 |

Free exact 0/25 has Wilson 95% interval approximately 0–13.3%. Per-prompt artifacts record UTF-8 bytes, first error, correct-byte rank, entropy, EOS probability, teacher NLL, recurrent and Delta norms, gate statistics, and one-byte branch trajectories. The errors commonly begin at the first answer byte, so later error accumulation alone cannot explain the failure. UTF-8 decoding is not the primary cause. Weaker answer selection and inadequate semantic conditioning remain supported explanations; the experiment does not identify a unique cause.

At the preferred checkpoint, disabling the Delta read pathway raises validation NLL from 1.507047 to 1.511990 (+0.004943), while removing prompt state raises it to 1.970956 (+0.463909). Free exact match stays 0/25 in both controls. Prompt state matters for likelihood; the isolated Delta read contribution is small on these questions. This is a diagnostic ablation, not evidence that Delta memory is universally unnecessary.

## 3. Controlled V2 readiness objective

The bounded screen reuses the frozen Phase 28A-R1 semantic dataset (SHA-256 `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21`). For a masked answer target, `L_answer = NLL(c,y)`. For a minimally altered context `c−` paired with the same answer, `L_context = softplus(0.2 + NLL(c,y) − NLL(c−,y))`; this rewards a lower loss under the correct context. `L_robustness` is response NLL after one model-generated incorrect byte, an explicit `<REVISION>` marker, and a fresh correct answer, avoiding contradictory suffix supervision. `L_replay` would be bilingual general-language NLL. The candidate objective is `L_total = L_answer + λ_context L_context + λ_robustness L_robustness + λ_retention L_replay`. The first screen sets `λ_retention=0`; replay and retention are untested.

All arms start from the same V2 step 294,860 weights with a fresh FP32 Metal AdamW optimizer, seed 290151, learning rate 1e−4, clip norm 1 and matched 1,865 cumulative supervised answer bytes across 100 steps. A uses answer loss; B adds robustness at 0.3; C adds context at 0.3; D adds both. A finite-difference check passed for all four terms, with maximum relative gradient error 2.81e−5. All 400 training steps were finite. Development alone determined expansion; the locked semantic test was not re-evaluated.

| Arm | TR basic | EN basic | Both-correct pairs | Training seconds | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0/20 | 0/20 | 0/20 | — | — |
| A: answer | 5/20 | 3/20 | 0/20 | 11.95 | 2.72 GB |
| B: answer + robustness | 5/20 | 6/20 | 0/20 | 12.32 | 2.85 GB |
| C: answer + context | 5/20 | 3/20 | 0/20 | 12.96 | 2.81 GB |
| D: all tested terms | 5/20 | 6/20 | 0/20 | 13.71 | 2.80 GB |

The best basic score is 11/40 (Wilson 95% interval 16.1–42.8%); every arm has 0/20 both-correct pairs (upper bound 16.1%). The frozen expansion rule requires at least 2/20, a 10-point development gain. None qualified, so no 400-step run was made. The generated revision marker was not used in development outputs. Unique supervised bytes and total forward-graph work were not independently counted; the matched cumulative answer-byte schedule does not imply matched total compute.

## 4. Causal memory diagnostic

An isolated V3 synthetic probe used English and Turkish blue/green counterfactual facts followed by 16, 64, 128, 256, 512 or 1,024 ASCII distractor bytes. It compared correct, context-free and reordered fact prompts, plus Delta-disabled and zero-state controls. It generated 0/24 individual correct answers and no both-correct pair at any distance. English mean correct-versus-free NLL advantage fell from +0.0322 at 16 bytes to +0.0025 at 1,024; Turkish ranged from +0.0999 to −0.0100 and was −0.0012 at 1,024. Correct-versus-reordered advantage was usually near zero or negative. The probe does not establish stable relational retrieval, relation reversal, multiple-entity interference tolerance, or unseen-combination generalization. Those broader mechanisms remain unverified.

## 5. Numerical correctness and runtime integration

The historical Phase 28A-R1 numerical path was rerun with TF32 disabled in an isolated output tree. Gate A1 passed: maximum raw full/step logit difference 0.00097656 (limit 0.02); canonical prefix and future leakage errors were zero (causality limit 0.0001); shifted and masked NLL errors were about 3.1e−7; objective finite-difference relative error was 1.12e−5 (limit 0.05). The matching independent sample had 23,934 targets, full BPB 2.061273, step BPB 2.061273 and maximum sample logit difference 0.002289. The historical masked arm's separate BPB 2.484339 remains a failed semantic-retention result; no matching general-language BPB was measured for new arms.

`PFControlPlane` now has explicit preparing, running, evaluating, checkpointing, verifying, completed, stopped and failed states; deterministic transition and monotonic-step checks; experiment/checkpoint IDs; persisted state; resume eligibility; and structured failures. It does not put neural tensors into SwiftState. The bounded research trainer catches SIGINT/SIGTERM at a step boundary and saves its partial checkpoint; an actual interrupted Metal training run was not separately exercised. A 100,000-transition control-only benchmark took 0.752242 seconds (7.522415 µs/transition); it is not neural inference overhead. All nine control-plane tests pass, including graceful stop/resume, corruption, and required research-input cases.

The pinned compatible SwiftCryptEngine SHA-256 code now supports streaming verification. Versioned integrity manifests hash weights, metadata, shapes, optimizer, recurrent and scheduler state when present, plus dataset manifest and experiment configuration. Historical checkpoints without sidecars remain loadable. The four new A–D checkpoints each have a verified six-file sidecar. SHA-256 checks integrity, not origin or authenticity. The latest observed upstream SwiftCryptEngine commit `6347227…` failed a macOS 14 build because of newer API availability; it was not substituted for the compatible pinned source.

## 6. Acceptance and efficiency

Gates A and B pass; control and full-test gates K–M pass. Historical semantic gates C–G fail. H is unverified for new arms despite the passing independent V2 sample, because their matching BPB was not measured. Historical V3-versus-V2 general-language regression fails I; repository generation fails J. No gate was relaxed. The original root release build and 192 root tests passed; the control-plane release build and nine tests passed. The Phase 29 research executable also builds in release mode.

The V2 arm has 10.130329 million trainable parameters. Its best observed basic development yield is 11/10.130329 = 1.086 correct basic answers per million parameters, on this small fixed development set; counterfactual yield is zero. V3 repository free-generation yield is zero on 25 validation questions. Supervised bytes per correctly solved counterfactual task and training time per such task are undefined because none were solved. Measured arm training was 136–156 cumulative supervised answer bytes per second and peak RSS 2.72–2.85 GB; this is not full neural token throughput or total system memory pressure. Checkpoint weights are about 131.7 MB and optimizer state about 81.0 MB per arm. V3's 256×128 Float32 Delta matrix alone costs 128 KiB per state; complete recurrent-state cost and inference throughput were not instrumented.

## 7. Conclusion and evidence

The independent generation gap remains open. Better answer likelihood, basic development gains, a functioning control plane, and complete numerical checks are measurable advances, but none demonstrates reliable contextual use of learned knowledge. Official Phase 29 stays **BLOCKED**. The next bounded research step must improve both-correct development generation under the frozen rule and separately measure language retention before any locked evaluation or production promotion.

Machine-readable evidence is in `Experiments/Phase29/`: `generation_forensics_*.json`, `memory_ablation*.json`, `contextual_memory_probe.json`, `training_*.json`, `numerical_correctness.json`, `acceptance_matrix.json`, `integrity_after.json`, `failure_register.md`, and `reproducibility.md`. Raw `.log` files and the 812 MB research checkpoint binaries remain local under the repository's ignore rules.
