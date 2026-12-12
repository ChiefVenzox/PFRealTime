# Phase 29A-R2 frozen protocol — 11 December 2026

This document is frozen **before R2 model training**. Official Phase 29 remains BLOCKED. The local R1 implementation is the baseline. No Git operations, historical output or checkpoint mutation, locked-test tuning, external weights, retrieval fallback, or production promotion are permitted.

## Fixed inputs and constraints

- V2 source: step 294860, 10,130,329 parameters. V3 source: preferred step 179082, 10,130,713 parameters. Source weights are loaded afresh for each experiment. Random controls instantiate the same architectures without loading weights.
- Native Swift/MLX-Swift/Metal only, 264-symbol vocabulary. Set `MLX_ENABLE_TF32=0` before model work. Use the existing FP32 Metal AdamW with LR 0.0001, clip norm 1, beta1 0.9, beta2 0.995, epsilon 1e-8 and weight decay 1e-5. New checkpoints, if saved, live only under `Checkpoints/phase29ar2_research`.
- Preserve raw full/step logit tolerance 0.02, future leakage tolerance 0.0001, finite-difference relative error tolerance 0.05, and the historical semantic gates.
- Stop at SIGINT/SIGTERM step boundaries. Check peak RSS against the 22 GiB ceiling and stop if exceeded. Record Metal working-set and system memory pressure when platform APIs provide them. Whole capacity run wall budget: 25 minutes. A stopped or capped run is incomplete, never a passing result.

## Train-only balanced capacity curriculum

- Levels: 2, 8, 32 and 128 contradictory pairs. Each pair uses an entity-specific context and the **same exact question** in both variants. Each answer occurs equally often within a pair. English and Turkish pair counts are equal. The entity ID appears in both variants and cannot predict the answer. No distractors in training.
- Four starts: random V2, pretrained V2, random V3, pretrained V3. Predetermined seeds for level 1: 291201, 291202, 291203. Higher levels use seed 291201. Each level and start begins afresh from its respective source, rather than inheriting weights from an easier level.
- Budgets are cumulative 100, 400, 1000 and at most 2000 optimizer steps. Level 1 runs all three seeds to 400 unless 2/2 both-correct is reached earlier. A deterministic seed-291201 failure at 400 extends to 1000, then 2000 if still unsolved and within the global wall/memory cap. Levels 2–4 run seed 291201 to 400; extension to 1000/2000 is allowed only when the preceding level reached at least 75% both-correct at its final budget. All starts are evaluated at 100 and 400 or at their stopping point. The 128-pair run may stop after 100 if the preceding level has 0 both-correct, recording that predeclared futility rule.
- Each step alternates the two variants of a pair; pair index cycles deterministically. Every pair's question is identical across its variants. Response mask covers all answer bytes and newline termination. No general-language replay is applied to these train-only capacity tests. No capacity score can unlock the official semantic gate.
- At milestones record response-masked loss, first distinguishing-byte pair accuracy, complete-answer summed log-likelihood pair accuracy, both-correct unrestricted greedy generation, unique and cumulative supervised positions, actual parameter changes, forward/backward counts, wall time and memory. Use a 32-byte greedy cap, fixed normalization and no oracle answer prefix for free generation. Report the per-variant predictions.

## Conditional follow-up

- Select one causal case (A–E) from the frozen decision tree using R1 and new capacity evidence. Existing V3 delta update is compared mathematically before any modification. The existing V3 read gate and state-to-logit path are ablated without weight changes first. A novel mechanism is considered only if these tests localize an unresolved deficiency.
- If a new computational path is implemented, require an independent Swift reference, native Metal comparison, full/step equivalence, finite differences, future causality, reset isolation and checkpoint round-trip before an adaptation arm. Otherwise do not fabricate a new mechanism or a passing validation claim.
- Controlled development A/B use the immutable V2 architecture with original and distinguishing-byte objectives. C/D use one evidence-selected intervention if justified; otherwise matched curriculum or learning-budget controls. All start from immutable V2, 100-step screen, same examples and replay, seeds 291201–291203, and require at least 2/20 both-correct before any 400-step expansion. Never expand the old R1 arms.
- If minimal training capacity is demonstrated, evaluate unseen entity combinations, attribute replacement, relation reversal, multi-entity interference, contradictory contexts and 0/16/64/128/256/512/1024-byte delays. Keep the historical locked set untouched. Eligible candidates get matching general-language BPB/NLL and repository generation checks; unmatched short samples remain diagnostic.
