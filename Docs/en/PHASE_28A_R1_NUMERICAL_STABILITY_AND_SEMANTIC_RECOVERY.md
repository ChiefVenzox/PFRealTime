# PFRealTime — Phase 28A-R1: Numerical Stability and Semantic Learning Audit

**Date:** 7 December 2026 · **Decision:** **PARTIAL** · **Hardware:** Apple M5, 24 GiB unified memory · **Software:** Swift 6.4.3, MLX-Swift, Metal

## Executive summary

The Phase 26 V2-10M checkpoint at **294,860 steps** and **10,130,329 parameters** remained unchanged. The dominant cause of the prior **2.186218** raw-logit mismatch was the MLX Metal matmul numerical route selected by default TF32 for float32 tensors. The R1 runner sets `MLX_ENABLE_TF32=0` before its first matmul. With this controlled change, the largest full-sequence versus step difference across four frozen probes was **0.000977**; the maximum on an independent **24,576-byte** test sample was **0.002289**. Both satisfy the **0.02** absolute-logit gate: **A1 PASS**. An optional canonical route also passed its research audit (**A2 PASS**); semantic adaptation used the optimized A1-qualified Metal route.

Numerical equivalence did not yield semantic competence. After correcting template leakage in the pilot dataset, four isolated learning objectives ran for **100 optimizer steps each** from the same Phase 26 weights. The development-set expansion condition was not met. The masked-answer arm selected in advance for a diagnostic locked test achieved **8/40** Turkish and **9/40** English exact free responses, with **0/20** and **1/20** counterfactual pairs respectively. Its independent BPB was **2.484339**, above the **2.10** guardrail. In the direct Ali's-cat blue/yellow test, all four generated answers were wrong. **Semantic acceptance FAIL**. No research checkpoint was promoted and Phase 29 was not started.

## Protected baseline and frozen protocol

Original weight SHA-256: `2b952911f9f0f11890875f4bebc89452ef66d7b4737596b265cd3f863af26ade`; optimizer SHA-256: `3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518`. [Before](../../Experiments/Phase28AR1/integrity_before.json) and [after](../../Experiments/Phase28AR1/integrity_after.json) manifests verified the final and source checkpoints and **all 2,018 backup files**, with **zero** integrity failures. Original optimizer state and datasets were preserved. No Git operation was performed.

The [numerical protocol](../../Experiments/Phase28AR1/protocol.md) fixed the **0.02 raw absolute-logit** limit and four probes before experiments. Differences were not centered, clipped, or realigned. The later dataset correction is documented in a [separate replication protocol](../../Experiments/Phase28AR1/semantic_replication_protocol.md) and the preserved pilot archive; acceptance thresholds and the training budget did not change.

## 28A-R1.01: projection and root cause

The MLX source defaults `enable_tf32()` to **1** and uses the setting when choosing the NAX float32 Metal matmul route. Tensor storage remained **float32** in both conditions. An independent native Swift `Double` dot product referenced the stored Float32 inputs and weights. At position 26 of the trained `r_ultra` projection, fused-sequence error against that reference was **0.00564431** with TF32 on and **0.000004218** with TF32 off; the separate single-token error was **0.000000924**. The comparable fused error for a random model with identical dimensions was only **0.00008504** with TF32 on. Larger trained weights and subsequent nonlinear stages magnified the initial discrepancy. The [TF32-on](../../Experiments/Phase28AR1/projection_reference_tf32_on.json) and [TF32-off](../../Experiments/Phase28AR1/projection_reference.json) traces include dtype, shapes, strides, magnitudes, maximum, mean, p95, RMS, and relative errors.

| Controlled candidate | Largest raw-logit difference on four probes | 0.02 gate |
| --- | ---: | --- |
| Original fused projection, TF32 on | 2.186218 | FAIL |
| Separate sequence projections, TF32 on | 1.592087 | FAIL |
| Separate token projections, TF32 on | 1.592087 | FAIL |
| Original fused projection, TF32 off | **0.000977** | **PASS** |

This did not require changing the symbolic recurrence. NAX's internal multiply/accumulation operations were not separately instrumented. The supported root-cause claim is the **numerical effect of the selected backend path**. The research projection switch defaults to the original fused mode. See the [error-propagation analysis](../../Experiments/Phase28AR1/mathematical_error_propagation.md).

## 28A-R1.02: error amplification

At position **8** in the plain-text probe, where the largest mismatch occurred, the TF32-on differences were **0.009565** at `r_ultra` projection, **0.021358** at memory output, **0.217787** at the second context modulation, **0.138009** at final normalization, and **2.186218** at actual logits. With TF32 off, the corresponding values were **0.00000763**, **0.00001907**, **0.00012302**, **0.00007771**, and **0.00097656**. The local second-context difference was about **10.2 times** the memory-output difference; the final logit difference was about **229 times** the chosen projection difference. These are observed joint-stage differences, not isolated causal Jacobian coefficients.

The [TF32-on raw trace](../../Experiments/Phase28AR1/trace_fused_tf32_on.json) and [precision-route raw trace](../../Experiments/Phase28AR1/trace_fused.json) retain five recurrence bands at every position, 128×256 matrix memory, query and retrieval, context layers, hierarchy, activations, final normalization, output projection, JSD, argmax, and top-two gap. The residual between manually recomputed single-token stages and actual full-sequence output at position 8 was **0.074890** with TF32 on versus **0.000366** with it off; the final GEMM shape also matters. A random-weight control gave a full-versus-step difference of **7.80e-5** with TF32 on and **1.32e-7** with it off.

## 28A-R1.03–04: A1 and optional canonical A2

**A1 PASS.** Under precise FP32 Metal execution, maximum differences were **0.000977** for plain text, **0.000214** for leading reset, **0.000397** for middle reset, and **0.000244** for dialogue. There were **zero** unexplained argmax mismatches and **zero** nonfinite logits. Across **23,934** targets in the independent sample, the largest raw difference was **0.002289**. Full Metal yielded **2.06127255 BPB** and the step route **2.06127261 BPB**, both below **2.10**. The earlier TF32-on full-sequence sample BPB was **2.06108665**, a measurement of that different numerical route. See [A1 results](../../Experiments/Phase28AR1/gate_a1_fused.json) and [sample results](../../Experiments/Phase28AR1/sample_bpb_fused.json).

In the optimized-loss audit, shifted-target NLL error was **3.10e-7**, masked NLL error **3.13e-7**, future-token leakage **0**, and relative finite-difference gradient error for an output weight **1.12e-5**. Against native Swift `Double`, the four-step RMS band differed by at most **4.61e-7**, middle-reset matrix-memory final state by **2.92e-10**, and retrieval by **2.77e-9**. See [objective and gradient audit](../../Experiments/Phase28AR1/optimized_objective_audit.json). UTF-8 reset/EOS tests passed **9/9** and mathematical regression tests passed **2/2**.

**A2 PASS as a separate research route.** A tokenwise canonical path using the same checkpoint and symbolic recurrence matched independently computed causal prefixes at every position of four streams with **zero** raw difference. Two-segment execution difference and future leakage were also **zero**. Masked-loss error was **1.06e-7**, finite-difference gradient error **4.27e-6**, and the `Double` recurrence limits passed. A 66-token prompt plus 64 generated bytes took **0.116 seconds**, with peak RSS **1.186 GB**; pre-adaptation step BPB was **2.061273**. See [canonical audit](../../Experiments/Phase28AR1/canonical_audit.json) and [speed measurement](../../Experiments/Phase28AR1/canonical_speed.json). A2 is an optional research result. It was not the semantic-training route or a production performance claim.

The small 95-token full/step probe took **0.107 s** with TF32 on and **0.416 s** with it off; the 24,576-byte sample full-plus-step audit took **22.51 s** in the earlier TF32-on run and **19.92 s** on the precision route. Cache and workload differences prevent a production speed conclusion from these times. Peak RSS in the A1 audit was about **1.187 GB**. Metal acceleration was retained.

## 28B: bilingual data and pilot defect

The first pilot separated exact contexts and entities, but sentence-template families recurred across splits. Its [raw data and responses](../../Experiments/Phase28AR1/pilot_shared_templates/semantic_dataset.json) and four research checkpoints were archived separately. The clean replication kept the original gates while using disjoint sentence families across train, development, and locked test for ten categories: entity-property binding, multiple entities, relation, negation, contradiction, correction, composition, number, multi-turn context, and unknown answers. Each language had **120 basic + 40 pairs** in training, **20 basic + 10 pairs** in development, and **40 basic + 20 pairs** in locked test. Exact-context overlap and normalized-template overlap were both **zero**; pair-format errors were **zero**. Each of four color answers appeared **18 times** per language in the locked test, preventing a single-color shortcut from scoring highly. The [dataset](../../Experiments/Phase28AR1/semantic_dataset.json) and [manifest](../../Experiments/Phase28AR1/semantic_manifest.json) were frozen with SHA-256 `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21`.

## 28C: four learning objectives and development results

Each arm began from identical Phase 26 weights with a **fresh** FP32 AdamW optimizer: learning rate **1e-4**, clip **1**, **100 steps**. `L_LM` is mean NLL over all shifted next-byte targets. `L_A` is mean NLL over answer bytes and newline only; context gradients remain enabled. Counterfactual loss averages `softplus(0.2 − [NLL_wrong − NLL_right])` for each of the two changed contexts. Hybrid loss is `0.30 L_LM + 0.40 L_A + 0.30 L_counterfactual`. Every free answer was scored from one greedy generation of at most 64 UTF-8 bytes; candidate ranking was recorded separately.

| Arm | Basic correct TR/EN (20 each) | Both pair answers correct TR/EN (10 each) | Independent BPB | Train time |
| --- | --- | --- | ---: | ---: |
| Standard LM | 4 / 3 | 0 / 0 | 2.513955 | 4.35 s |
| Masked answer | **4 / 5** | 0 / **1** | 2.484339 | 4.16 s |
| Counterfactual | 0 / 0 | 0 / 0 | **2.097306** | 4.90 s |
| Hybrid | 4 / 4 | 0 / 0 | 2.389807 | 8.80 s |

Baseline development free responses were **0/20** in both languages. The best aggregate pair gain was only **1/20 = 5 percentage points**, below the prespecified **10-point** expansion gate. **No 400-step run occurred.** The masked arm led on development pair and free-response metrics and was selected only for a **diagnostic** locked test. It exceeded the BPB limit and was not an accepted candidate. See the [frozen selection](../../Experiments/Phase28AR1/semantic_selection.json), [masked training log](../../Experiments/Phase28AR1/training_masked.json), and all other arm logs and raw development outputs in `Experiments/Phase28AR1/`.

The arms did not use equal work: standard and masked used **300** forward-graph calls, counterfactual **400**, and hybrid **800**; input/target positions, counting repeated contexts, were **34,634**, **34,634**, **45,954**, **92,245**, with **34,634**, **1,887**, **2,544**, **16,088** supervised target positions respectively. All arms had 100 backward/optimizer steps. Work differences limit direct objective attribution. See [cost accounting](../../Experiments/Phase28AR1/semantic_cost_accounting.json). Gradients stayed finite; peak RSS was about **1.20 GB**. Four isolated checkpoints reside under `Checkpoints/phase28ar1_semantic_research/`.

## Locked test and critical counterfactual

The locked test ran once, after selection, only for the masked arm. Confidence intervals are Wilson 95%. [Raw locked results](../../Experiments/Phase28AR1/locked_test_masked.json) retain every generation, correct/alternative NLL, and failed item.

| Metric | Turkish | English | Acceptance |
| --- | ---: | ---: | ---: |
| Basic exact free response | **8/40 = 20%** (CI 10.5–34.8%) | **9/40 = 22.5%** (CI 12.3–37.5%) | ≥75% |
| Correct answer ranked first | **21/40 = 52.5%** (CI 37.5–67.1%) | **22/40 = 55%** (CI 39.8–69.3%) | ≥75% |
| Both counterfactual answers correct | **0/20 = 0%** (CI 0–16.1%) | **1/20 = 5%** (CI 0.9–23.6%) | ≥70% |
| Context advantage over no context | 0.086402 nat/answer byte | 0.054197 nat/answer byte | >0.02 |
| Context advantage over reordered words | **0.001523** | **−0.006562** | >0.02 |

Locked entities and combinations were unseen during training. Exact free responses on these combinations were therefore **20%/22.5%**, below the **60%** unseen-combination threshold. Advantage over no context alone does not establish correct context use: the reordered-context control and two-correct counterfactual condition failed. Turkish generations often collapsed to “yeşil” (“green”). In the [Ali's-cat blue/yellow test](../../Experiments/Phase28AR1/critical_pair_masked.json), both Turkish contexts yielded “yeşil” and both English contexts “green”: **0/4** correct free responses. Changes in some candidate probabilities were not counted as context-grounded generation.

## Checkpoint/optimizer compatibility and final decision

The TF32 setting changes execution precision/order while preserving parameter layout and the symbolic model; training gradients are not guaranteed bitwise identical. The original FP32 optimizer state loaded, but its stored step was **248,260** versus the checkpoint global step **294,860**. From identical starting weights and gradient, the one-step maximum weight difference between restored and fresh optimizer options was **0.00037665**. The old state was therefore not resumed automatically; every semantic arm used fresh optimizer state. See the [compatibility report](../../Experiments/Phase28AR1/checkpoint_compatibility.md).

**Final decision: A1 PASS, A2 research PASS, semantic acceptance FAIL, integrity PASS; overall PARTIAL.** Precise Metal execution reached the measured numerical equivalence target. The tested 100-step adaptations did not jointly meet independent context-use and language-model-preservation gates. No research model was deployed; the general `pfcli` production entry point was not automatically changed. The [gate summary](../../Experiments/Phase28AR1/final_gate_summary.json), [failure register](../../Experiments/Phase28AR1/failure_register.md), and [reproduction commands](../../Experiments/Phase28AR1/reproducibility.md) document all limits and raw evidence. Phase 29 was not started.
