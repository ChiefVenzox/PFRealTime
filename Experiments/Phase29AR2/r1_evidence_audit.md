# Phase 29A-R2: R1 evidence audit

## What R1 actually established

The two R1 successes did **not** reproduce on the same pair. Arm B solved `en-development-2-1` (red/blue); arm D solved `en-development-0-1` (yellow/green). Each was 1/20 after 100 matched V2 steps, below the frozen 2/20 expansion gate. The other two arms solved 0/20. A single solved pair does not establish an effective distinguishing-byte objective.

| Pair | A free answer | B free answer | C free answer | D free answer | B first-byte margins | D first-byte margins |
| --- | --- | --- | --- | --- | --- | --- |
| yellow/green (`en-development-0-1`) | red/red | blue/red | red/red | yellow/green | +0.225/+0.418 | +0.465/+0.647 |
| red/blue (`en-development-2-1`) | red/red | red/blue | red/red | green/green | +0.071/+0.054 | +0.060/+0.043 |

On the red/blue pair, D ranked the correct first byte slightly above the alternative in both contexts, yet greedy generation produced green/green. This directly separates candidate discrimination from unrestricted answer selection. The full R1 per-pair logits, summed scores, means and generated strings are retained in `answer_discrimination_A/B/C/D.json`; no locked answers were used here.

R1 state capture showed that V2's differing relational matrix and query signals were large immediately after the differing attribute (relative distances 0.599 and 0.719 at zero distractor distance), then both measured as zero after the question. V3's matrix remained separated after the question (0.094), but query and output-logit relative distances were only about 0.000009 and 0.00478. V3 matrix state survives while the output distribution changes weakly. These are sample-specific activations and do not prove a unique root cause.

At the after-question intervention, exact same-state swaps reproduced the baseline. Full-state swaps reversed the mean expected-minus-alternative log-score margin (V2 +0.102 to -0.102; V3 +0.041 to -0.041), but all eight tested directions in either lineage still produced zero correct unrestricted answers. V3 matrix-only swaps changed the mean margin from +0.041 to +0.125 without producing a correct answer. Therefore state can causally affect likelihood, but the tested readout does not support reliable free selection.

All seven V2 finite-difference checks passed at the original 0.05 threshold (maximum 0.03747). Every audited group updated. Answer-versus-auxiliary gradient cosine was negative for six of seven groups (context modulation -0.298, relational write -0.239, final output -0.218) and positive for relational read (+0.349). This supports gradient interference as a live hypothesis, not a proven sole bottleneck.

The R1 train-only capacity screen used only 48 steps for 2/8 pairs and 128 for 32 pairs. Random V2 reached zero both-correct pairs; pretrained V2 reached 2/32 at zero distance. The screen was too short to establish either capacity or incapacity. R1 language retention worsened after every arm on the fixed 4096-byte diagnostic sample. Historical acceptance gates C–J remain blocked or unverified; official Phase 29 stays BLOCKED.

## Architectural reading before new code

Existing V3 already computes normalized learned keys and queries, a residual `v - M k`, a bounded beta update `M_next = M + beta * residual ⊗ k`, and retrieval `M_next q`. The proposed R2 associative rule differs mainly by an explicit retention multiplier alpha. Duplicating the same mechanism is unwarranted. Existing V3 sends the gated retrieval through the memory output, hierarchy and final projection, so the proposed direct memory logit term may overlap with a current path. R2 first tests minimal learning capacity and isolates state-to-logit transfer before considering a new path.
