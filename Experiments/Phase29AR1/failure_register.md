# Phase 29A-R1 failure register

| ID | Observation | Scope and consequence |
| --- | --- | --- |
| F1 | Historical V2 counterfactual both-correct is 0/20 and V3 independent repository validation generation is 0/25. | Original Phase 29 gates C–J remain blocking; this phase does not open official Phase 29. |
| F2 | V2 state is distinguishable immediately after the differing attribute, but the relational matrix and temporal bands converge by the answer boundary. | Supports an overwrite or weak retention hypothesis. A unique causal mechanism is not established. |
| F3 | V3 relational matrix separation survives to the answer boundary, while key/query separation and output-logit separation are much smaller. | Supports a readout or output-selection bottleneck hypothesis; independent generation still fails. |
| F4 | Same-state interventions reproduce baseline exactly. Full-state swaps reverse some answer likelihood margins but do not produce the expected free answer. Matrix-only swaps have small effects. | State separation alone is insufficient evidence for semantic use. |
| F5 | Synthetic random-start 2/8/32-pair runs reach 0 both-correct pairs at zero distractor distance. The pretrained 32-pair run reaches 2/32 at zero distance under the frozen short budget. | Tiny overfit capacity was not convincingly demonstrated; no extrapolation to generalization or architectural impossibility. |
| F6 | Four matched 100-step arms reach at most 1/20 development both-correct; the expansion threshold is 2/20. General-language sample BPB rises for every arm. | No 400-step expansion or production promotion. The fixed 4096-byte retention sample is diagnostic, not the historical Gate H measurement. |
| F7 | New repository additions have eight source-file overlaps with the historical set, although no exact question, answer, symbol-family or template overlap was found. | Do not claim complete semantic independence. The new set was never used for training. |
| F8 | V3 seen-training recall, seen-training paraphrase and supplied-source comprehension produce 0/8, 0/8 and 0/2 exact answers in this bounded sample. | The supplied-source sample is small; unseen APIs without facts were excluded from memorization scoring. |

The finite-difference audit passed all seven checked parameter groups at the frozen 0.05 tolerance. Its mixed gradient cosine signs are evidence of possible objective conflict, not proof that one component is solely responsible.
