# PFRealTime Phase 29A-R4: Isolated Neural Relational Binding

**Research-only architecture · Official Phase 29 verdict: BLOCKED**

## Question, audit and design

R4 asked whether a small continuous neural binding path could learn relations without updating the language backbone. The R3 audit confirmed that its selected full-model C arm solved 26/200 independent IID pairs, 9/200 held-out combinations and 0/200 selective updates, while matched general-language test BPB worsened from 2.06127 to 3.08002. R3 changed embeddings, memory projections and output weights, used no language replay and did not isolate one cause of the regression. The original V3 different-length fused reset discrepancy was still above its separate strict threshold. See `r3_evidence_audit.md` for exact optimizer, exposure, per-seed and intervention evidence.

`PFRelationalBindingEngineV1` is an **isolated research component**, not a production V4. It learns a recurrent representation from UTF-8 bytes, a shared normalized write/query address, value, write gate and read gate. It calls the existing `PFDeltaRuleMetalEngine` for the corrective memory update; the Delta rule is **not** presented as a new invention. A matched recurrent control has the same 39,626 trainable tensors but no associative matrix lookup. An untrained research wrapper freezes V2's 10,130,329 parameters and combines its logits with a bounded neural gate and a zero-initialized output scale. The wrapper has 39,890 additional trainable parameters (about 0.394% of V2), versus the 1% ceiling of 101,303. Its initial logits exactly match V2 and the zero output scale receives a nonzero gradient. No trained integrated output was produced because the predeclared standalone transfer gate failed.

For a unit write key, `M' = M + β(v − Mk)kᵀ` implies `M'k = (1−β)Mk + βv`; an unrelated query changes by `β(v−Mk)(kᵀq)`. Thus preservation needs low address overlap and controlled residual size. The oracle-key Metal test matched the independent Swift reference exactly, preserved an orthogonal association and performed selective overwrite. This validates the mathematical operator, not learned addresses. V2's existing memory uses gated outer-product write/erase; V3 already implements normalized corrective Delta memory with separate learned key/query projections. R4's distinction is shared addressing, event eligibility and backbone isolation, not duplicate memory mathematics.

## Frozen dataset and bounded experiment

The first standalone level used compact byte expressions such as `Ari/cat=a; spare=b; Q:Ari/cat? A:`. Eight training names, four one-byte values, English/Turkish markers, two compact fact orders and pair-shared irrelevant case tags were used. Each counterfactual pair had the same question and byte multiset but a different answer. A separate reference solver checked all 400 training and 200-pair development partitions without entering neural inference. Exact train/development text overlap was zero. Training and IID shared **16 semantic tasks** despite different case tags; withheld combinations had zero semantic overlap. Training answer frequencies were exactly 200 per value. Majority, question-only, lexical bag and entity-only paired baselines were zero; last-mentioned-value solved 93/200 IID and 102/200 held-out-combination pairs. The compact syntax is a first-stage mechanism test, not natural language understanding. A separate natural-formulation probe is labeled supplemental and was never used for selection.

Seed 291401 trained the learned-memory pathway and equal-parameter recurrent control at 100, 400, 1000 and the 2000-step maximum. Both used the same paired examples, 1e-3 FP32 AdamW settings, 8,000 supervised answer targets and 172,000 main forward token positions at 2000 steps. The memory arm took 30.8 seconds of training versus 12.0 seconds for the control; parameters and exposure were matched, compute was not. New case tags supplied 4,000 distinct prompt variants at 2000 steps, but only 16 distinct semantic tasks. There was no general-language replay. The frozen extension rule authorized 1000 and 2000 from the IID screens. At 400, composition was 0/32, below the 30% trigger for the other two seeds; no three-seed replication, higher curriculum level or integrated A/B/C/D training was eligible.

| Mode and budget | Train /16 | IID /32 | Held-out combination /32 |
| --- | ---: | ---: | ---: |
| Memory 100 / 400 / 1000 / 2000 | 1 / 10 / 16 / 16 | 5 / 25 / 32 / 32 | 2 / 0 / 0 / 0 |
| Recurrent 100 / 400 / 1000 / 2000 | 0 / 7 / 16 / 16 | 0 / 23 / 32 / 32 | 0 / 0 / 0 / 0 |

At 2000 steps, unrestricted greedy generation on 200 independent counterfactual pairs per category gave:

| Category, both answers correct /200 | Memory | Equal-parameter recurrent control |
| --- | ---: | ---: |
| Seen-task training sample | 200 | 200 |
| New-text IID, same semantic tasks | 200 | 200 |
| Held-out entity–value combination | 0 | 0 |
| Unseen entity | 6 | 25 |
| Held-out compact template | 21 | 6 |
| Selective update | 0 | 5 |

IID 200/200 has a Wilson 95% lower bound of about 98.1%; 0/200 composition and selective update each have an upper bound of about 1.9%. This sharp split rules out a reusable-operation claim despite perfect IID within the tiny seen task set. English/Turkish counts, individual correctness, identical outputs, full pair predictions, Wilson intervals and entity-cluster bootstraps are retained in `standalone_binding_results.json` and the raw evaluation files. Neither mode met the predeclared 70% composition or selective-update target. The matched control also reached 200/200 IID, so extra associative structure did not establish superiority.

A **supplemental, post-training** probe used two new natural formulations per language on another 200 matched pairs. Its reference and lexical checks passed; the memory arm solved **0/200** and the recurrent control **4/200**. These examples were never used for selection. They reinforce the transfer failure but were not part of the frozen primary threshold.

## Neural state, numerical checks and language retention

Disabling memory readout, writes or reads in the trained standalone memory arm reduced its IID paired score from **200/200 to 0/200** in each condition. Memory is therefore causally used by that arm's narrow solution. The recurrent control reaches the same IID score without matrix memory, and neither system transfers to new combinations. On 100 state probes, the memory arm's mean write/query address dot product was 0.805 for the same entity and 0.776 for an unrelated entity, a gap of only 0.030; the different-relation dot product was 0.253. The learned write gate averaged 0.749 over all bytes and 0.764 even at questions. Mean write residual norm at a fact was 3.48; mean final matrix norm was 16.09. These measurements show weak entity separation and frequent writing. They do not establish a unique failure cause or matrix saturation. The operator-level oracle keys can overwrite selectively; learned selective updating was **0/200**.

Every new tensor received a nonzero gradient; the largest sampled finite-difference relative error was **0.04047**, below 0.05. New-module full versus incremental maximum raw-logit difference was **1.79×10⁻⁷**, future-prefix difference zero, and independent reset logit/state differences zero. Its random-module cross-length comparison also matched. The *original trained V3* fused cross-length result remains **0.000152588 > 0.0001**. R4 did not waive that strict comparison with the historical 0.02 raw-logit limit.

The frozen V2 source retained its historical diagnostic test BPB **2.06127**. The zero-initialized wrapper was initially logit-identical to that source, but **no trained combined-output BPB, English/Turkish NLL or gate activation on general language was measured**. Frozen backbone weights alone cannot establish language preservation once a residual is learned. The target BPB ≤2.10 therefore remains untested, and no R4 checkpoint was promoted. Peak recorded standalone training RSS stayed far below 22 GiB; the separate system snapshot reported 80% free memory. Exact resource, optimizer-state, exposure and inference-throughput values are in `training_cost.json`.

The after-scan verified all **324 pre-R4 checkpoint digests** unchanged, including all 306 pre-R3 and 294 pre-R2 entries, plus eight isolated R4 bundles: 332 total, zero mismatches. Five historical reference bundles and 323 R1–R3 research/report files were preserved. The first memory 100-step checkpoint needed a post-save manifest repair; its weights were never overwritten and its original training peak RSS is explicitly unavailable. PFControlPlane/SwiftCryptEngine verified checkpoints, but live SwiftState lifecycle orchestration was not used for these standalone training runs; this remains an unmet process requirement. Both full release builds and the PFControlPlane tests passed. The first full root `swift test` passed; a later full repeat failed one existing, unseeded depth-expansion equivalence test (0.0002086 against its unchanged 0.0001 limit), while a focused rerun passed. The root test gate is therefore marked failed/unstable; see `test_variability.json`. No Git operation or production selection change occurred.

## Eight decisions

1. **Mathematical selective update?** Yes for normalized oracle keys in the existing Delta operator; unrelated orthogonal information was preserved.
2. **Learned reusable addresses from raw bytes?** Not demonstrated: new combinations failed 0/200 and entity-address separation was weak.
3. **Generalization beyond memorized associations?** No: IID 200/200 reused only 16 semantic tasks; held-out combinations and selective updates were 0/200.
4. **Better than the equal-sized adapter?** No supported overall advantage: both solved IID 200/200 and composition 0/200; transfer categories were mixed and integrated comparison was not eligible.
5. **Frozen backbone plus acquired relation?** The frozen residual wrapper is structurally valid and initially equivalent; successful integrated acquisition was not tested.
6. **Combined-output language preserved?** Unknown after training; the only measured 2.06127 BPB belongs to the unchanged source.
7. **Causal relational-memory contribution?** Yes for the memory arm's seen-task IID solution (200→0 under ablation), not for compositional capability.
8. **Remaining strict reset discrepancy resolved?** The new module passes; the inherited trained-V3 cross-length strict comparison remains failed.

The precise observed blockers are sparse semantic coverage, weak entity address separation and nonsparse writes. None is established as the sole cause. Synthetic targets and historical Phase 29 entry gates were not met. **Official verdict: BLOCKED.**
