# PFRealTime Phase 29A-R3: Dynamic Relational Learning

**11–12 December 2026 · Official Phase 29 verdict: BLOCKED**

## Scope and controls

R3 tested whether the existing 10.13-million-parameter V2 neural model can learn a reusable relation from changing English and Turkish contexts. The architecture, 264-symbol vocabulary, optimizer implementation and source checkpoint remained fixed. V3 was reserved for replication if V2 supplied useful evidence; the frozen V2 extension rule was not met. No Transformer, external weights, retrieval, symbolic inference lookup, Python training, Git operation, production promotion or locked-test selection was used. The native Swift/Metal product is `pfphase29ar3`; the frozen protocol and raw evidence are under `Experiments/Phase29AR3/`.

The R2 audit found that its 128/128 result was **train-only** free generation after 2,000 updates over 256 fixed variants, with about 7.8 cumulative exposures per answer position. R2's two-example transfer failures did not establish an impossibility result. Its 12 real-data 100-step arms all missed the historical 2/20 expansion gate. The full accounting is in `r2_evidence_audit.md`.

## Generator, partitions and shortcuts

`PFDynamicRelationalEpisodeEngine` generated six families: basic binding, attribute replacement, multiple-entity interference, selective update, relation reversal and explicit correction. Each counterfactual pair used the **same question and lexical multiset** but a different correct answer. English and Turkish were balanced. Training, IID, withheld entity–attribute compositions, unseen entities, held-out templates, correction transfer and locked-test seed groups were audited for exact text, semantic identity, combination, template and pair overlap. Exact development/locked text overlap with training was zero; the locked test was never evaluated for model selection. A pair-shared, answer-independent case tag made exact texts distinct, so semantic uniqueness was reported separately.

Majority, question-only, entity-only and bag-of-words baselines solved **0/600 paired examples per language**. A last-mentioned-attribute rule solved 295/600 English and 309/600 Turkish pairs, including **100/100 replacement and 100/100 explicit-correction pairs per language**, but **0/100 selective-update and 0/100 relation-reversal pairs per language**. The random V2 baseline solved 0/12 per language. Replacement and explicit-correction scores must therefore be read beside that strong positional shortcut.

## Matched training and independent generation

Three fixed seeds (291301–291303) trained A (static examples, masked answer NLL), B (dynamic examples, same NLL) and C (dynamic examples plus the first-distinguishing-byte objective). All **18 runs** reached 100 and 400 updates; the frozen 1000-step rule required at least 16/32 IID pairs and a four-pair dynamic advantage in two seeds. No dynamic arm met it. Matching main answer targets and sequence-length hashes were checked within each seed. At 400 updates, A had 48 unique semantic tasks; B/C had 380. Each run used 120,058 main forward token positions for seed 291302. C added 117,118 auxiliary forward positions and 800 extra forward calls; it was not compute-matched to A/B. All arms had zero general-language replay.

The 400-step 32-pair IID screens across seeds were A **2/2/2**, B **1/2/2**, C **0/5/2**. The corresponding compositional screens were A **1/0/0**, B **0/1/0**, C **0/1/0**. C seed 291302 was selected for a diagnostic deep evaluation by that frozen development screen. This seed selection limits the inference. Full unrestricted generation on all 400 scheduled training pairs at that seed gave A **65/400**, B **20/400** and C **46/400** both-correct pairs. The initial 16-pair training screens were unrepresentative; full-set numbers are used here.

The independent deep evaluation used **100 counterfactual pairs per language and category**, 1,600 pairs per arm. Counts below are both-correct pairs out of 200, English and Turkish combined. No expected-answer prefix or candidate-constrained decoding was used.

| Development category | Static A | Dynamic B | Dynamic + objective C |
| --- | ---: | ---: | ---: |
| IID | 11 | 17 | 26 |
| Withheld composition | 1 | 6 | 9 |
| Unseen entity | 0 | 2 | 9 |
| Held-out template | 2 | 2 | 1 |
| Attribute replacement | 32 | 28 | 65 |
| Selective correction/update | 3 | 1 | 0 |
| Explicit correction | 15 | 23 | 39 |
| Relation reversal | 0 | 0 | 0 |

For C, IID was **13.0%** (Wilson 95%: 9.0–18.4%), composition **4.5%** (2.4–8.3%), replacement **32.5%** (26.4–39.3%) and selective updating **0%** (0–1.9%). The frozen targets were 80%, 70%, 70% and 70%. Per-language counts, individual accuracy, identical outputs, first-byte and full-answer rankings, validity, pair-level raw generations, Wilson intervals and family-cluster uncertainty are preserved in the JSON evidence. C's IID gain on the selected seed did not replicate as a qualifying two-seed advantage and came with roughly twice A/B's forward work.

## State, distance, language and numerical integrity

Sixteen IID pairs were instrumented per arm. C solved **4/16** normally and **0/16** after either temporal-band or matrix-memory ablation; matched full-state exchange also solved **0/16**. A and B each solved 1/16 normally. In C, mean relative matrix-state separation was 0.001 after the entity, 0.680 after the attribute and 0.209 after the context. It was zero at the answer boundary, while the mean maximum raw-logit difference there was 2.606. These interventions show that the few correct C generations depend on neural state during processing; they do **not** establish a reusable relational update. V3 Delta-read/write ablations were inapplicable because V3 was not selected. Distance zero is recorded for all six families; 16–1024-byte distractors were not run because the short-context 80% prerequisite failed.

Matched Phase 26 diagnostic test BPB was **2.0613** for the unchanged source, **3.3379** for A, **3.1282** for B and **3.0800** for C. English and Turkish validation/test NLL also worsened in every trained arm. Seen-training repository QA stayed 0/8; held-out-symbol validation stayed 0/25, which is not a sound memorization test for unseen symbols. No locked repository test was used. These diagnostics do not replace the original historical Gate H/I evaluators.

The reset audit isolated R2's reported **0.000152588** cross-length fused Metal difference (strict bound **0.0001**). Random/trained V2 and V3 had **zero** prior-dependent logit and state difference in independently executed stepwise, split and same-length paths. Trained V3's cross-length comparison still differed by 0.000152588 on Metal and 0.000183105 in the independent reference. Embeddings, recurrent outputs and the first two output stages matched exactly; the first difference appeared in dense stage 3 and was amplified by the head. This identifies a comparison-shape/floating-point effect, not detected cross-document retention. The original cross-length strict comparison remains a **failure**; it was not waived using the looser 0.02 historical raw-logit limit.

The before/after integrity scan verified **all 306 prior checkpoint weight digests**, including the 294 already verified before R2, unchanged. It verified 324 weight digests in total after the 18 isolated R3 checkpoints, with no mismatch; five reference bundles and 183 additional R1/R2 artifact files were preserved. Training stayed below the 22 GiB RSS ceiling. Full root and PFControlPlane release builds and test suites passed. Exact run commands, memory/cost measurements and logs are in `reproducibility.md` and `training_cost.json`.

## Six research answers and verdict

1. **Reusable relational operation?** Not demonstrated: independent composition was 9/200 for selected C, selective updating and relation reversal 0/200 each.
2. **Dynamic better than static?** C improved selected-seed IID from 11/200 to 26/200, but B reached 17/200, the 400-step seed screens did not meet the two-seed rule, C used more compute, and static A scored higher on the full training set. A general advantage is unproven.
3. **Selective update without destroying unrelated facts?** No: C solved 0/200 selective-update pairs.
4. **Causal neural memory rather than shortcuts?** Small state ablations support memory dependence for four C successes. Strong last-mentioned shortcuts on replacement/correction and transfer failures prevent a broader causal semantics claim.
5. **General-language preserved?** No: test BPB worsened from 2.0613 to 3.0800 in C without replay.
6. **Strict reset discrepancy resolved?** The source was localized to the fused cross-length comparison and dense-head numerical accumulation. Independent reset isolation passed; the original strict cross-length value still fails.

The synthetic targets and historical readiness conditions were not met. No real-data readiness expansion, V3 replication or official Phase 29 promotion occurred. **Official verdict: BLOCKED.**
