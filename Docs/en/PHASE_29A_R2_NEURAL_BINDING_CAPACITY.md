# PFRealTime Phase 29A-R2: Neural Binding Capacity and Causal Bottleneck

**11 December 2026 · Previous public reference `e7ea2769bc723fffb0905fda3026a1aac3c51ba8` · Official verdict: BLOCKED**

## Scope and frozen controls

R2 used the local R1 implementation as its baseline. The protocol, budgets, seeds, 2/20 development expansion rule, historical evaluation partitions, and numerical thresholds were frozen before training. All model execution used Swift 6, MLX-Swift and native Metal on an Apple M5 with TF32 disabled. V2 retained 10,130,329 parameters; V3 retained 10,130,713. The 264-symbol byte vocabulary and both checkpoint formats stayed intact. No external pretrained weights, Transformer, Python training, retrieval fallback, benchmark-specific inference, Git operation, or official Phase 29 promotion was used. Raw evidence and run instructions are in `Experiments/Phase29AR2/`.

The R1 audit found that arm B's one successful pair was `en-development-2-1` (red/blue), while D's was `en-development-0-1` (yellow/green). This is not reproducible evidence for the decision objective. R1 V2 initially encoded attribute differences but lost them by the question boundary. V3 retained a matrix difference, yet its state-swap and readout sweeps did not produce correct unrestricted answers. The existing V3 memory already uses normalized keys/queries, a residual Delta update and a learned gated readout. A second matching mechanism would be redundant. See `r1_evidence_audit.md`, `mathematical_derivation.md`, and the frozen `research_decision.json` lineage.

## Minimal binding capacity

The isolated response-masked curriculum used the same question in both variants of each contradictory context pair and balanced answer frequencies. Four starts (random/pretrained V2/V3) were tested at 2, 8, 32 and 128 pairs. Three predetermined seeds were run for the smallest level. Each start reached **128/128 train-only both-correct free generations** by the 2,000-step ceiling; the 2-pair level reached 2/2 for each recorded seed. First-distinguishing-byte and complete-answer rankings also reached 128/128 at the final 128-pair milestone. The 24-run capacity screen completed in 939 seconds. This demonstrates that the model can learn a small contradictory binding task under repeated exposure. It does not demonstrate transfer to new contexts or general knowledge.

## Causal diagnosis and transfer

Fresh random V2 and V3 two-pair models were trained for 400 steps and tested with independent free generation. Counts below are both-correct pairs out of two, not guided answer likelihoods.

| Probe | V2 | V3 |
| --- | ---: | ---: |
| Training pairs | 2 | 2 |
| Unseen entities | 2 | 2 |
| Attribute replacement | 0 | 0 |
| Relation reversal | 2 | 2 |
| Multiple entities | 1 | 1 |
| Contradictory correction | 0 | 0 |
| 16-byte delay | 2 | 2 |
| 64-byte delay | 0 | 1 |
| 128–1024-byte delays | 0 | 0 |

The final state-instrumented V3 run scored 1/2 on multiple entities; an earlier identical-budget run scored 2/2. A separate 100-step follow-up generated `greeen` for one expected `green` and scored 1/2. Those runs are preserved, not averaged away. On the 400-step two-pair model, zeroing relational matrix state throughout inference still yielded 2/2 in both lineages; zeroing temporal state yielded 0/2. This tiny learned solution therefore relies on temporal state. It does not show that relational memory is globally unnecessary.

<!-- PDF_PAGE_BREAK -->

At the answer boundary, the trained V3 matrix state still differed between contradictory contexts after 1024 bytes (mean relative distance 0.0958), while its fast temporal-state difference approached zero and free generation was 0/2. V2's matrix difference was near zero even without distractors. The evidence selects **Case E** as the primary R2 decision: train-only binding can be learned, but independent context transfer fails. Delayed retention is a secondary **Case B** symptom. It does not identify one exclusive production bottleneck or justify adding another Delta memory/readout path. Further work should separate temporal retention, matrix use and output selection on broader held-out tasks.

## Controlled development arms

All 12 runs restarted from the same V2 source checkpoint, used 100 optimizer steps and the identical main-example multiset. A kept the original objective; B added the first-distinguishing-byte objective; C reordered the same examples within an easy-to-hard curriculum; D combined C and B. There was no general-language replay in any arm. B/D used 500 forward-sequence calls per run versus 300 for A/C; all used 100 backward graphs. This graph-cost difference is reported rather than called a matched compute budget.

| Arm | Seeds 291201 / 291202 / 291203, both-correct /20 | 400-step eligible? |
| --- | --- | --- |
| A | 0 / 0 / 0 | No |
| B | 1 / 1 / 0 | No |
| C | 0 / 0 / 0 | No |
| D | 1 / 0 / 0 | No |

B's two successful seeds solved different pairs (`en-development-2-1` and `en-development-4-0`); D seed 291201 solved `en-development-0-1`. No arm reached 2/20, so none was expanded to 400 steps. Neither a lower NLL nor an isolated solved pair is evidence of contextual intelligence.

## General-language retention and repository QA

The baseline and the seed-291201 checkpoint from each arm were evaluated on matching historical Phase 26 validation/test partitions, including English and Turkish. The R2 diagnostic test sample has 24,576 bytes. Baseline test BPB was **2.0613**; A/B/C/D were **2.4909 / 2.4298 / 2.4471 / 2.4669**. Validation NLL rose from **1.5139** to **1.8131 / 1.7759 / 1.7928 / 1.8111**. English and Turkish test NLL worsened in every arm. Seen-training repository QA free generation was 0/8 for the baseline and evaluated arms. Held-out-symbol validation was 0/25, but unseen symbols were not supplied as memorized knowledge. The original eight locked repository test records were not used for tuning. These matched R2 diagnostics do not substitute for the historical Gate H/I evaluators.

## Numerical checks, integrity and status

Seven finite-difference gradient checks passed the 0.05 relative-error bound; the maximum was 0.0460. Native Metal versus independent Swift reference differed by at most 0.0000611 raw logit; full sequence versus incremental by 0.0003662, below the historical 0.02 raw-logit limit. Future-prefix leakage was zero. Reset isolation differed by 0.000152588 (Swift reference 0.000183105): below 0.02 but above the stricter 0.0001 comparison. Both outcomes are retained. No model architecture or checkpoint format changed in R2.

The before/after streaming integrity audit found all **294 prior checkpoint digests** and five reference bundles unchanged. The after scan verified 306 checkpoint weight digests, including 12 new isolated research-arm checkpoints. Peak measured RSS in the capacity screen was about 5.2 GB and Metal allocation about 1.3 GB, below the 22 GB ceiling. The capacity run's system-memory-pressure parser missed the macOS field label; separate native samples and the source fix are documented in `reproducibility.md`.

The complete root and PFControlPlane release builds and test suites passed. Historical gates C–J remain failed or unverified, and no controlled arm met the development expansion threshold. **Official Phase 29 remains BLOCKED.** See `acceptance_matrix.json`, `final_gate_summary.json`, `failure_register.md`, and the raw logs for exact status and limits.
