# Phase 29A readiness protocol, frozen before further training

Status: official Phase 29 remains blocked by the Phase 28A-R1 semantic entry gate. This directory contains readiness recovery experiments, not a production promotion.

## Checkpoints and splits

- V2 source: `Checkpoints/phase26_fp32_completion_20261207/latest` at step 294860. Historical semantic locked-test counts remain TR 8/40, EN 9/40, both-correct TR 0/20 and EN 1/20. Do not reselect on those records.
- V3 repository source: `Checkpoints/phase28_production_delta_10m/latest` at step 176882; preferred: `Checkpoints/repository_qa_experiment/best_combined_validation` at step 179082; focused: `Checkpoints/repository_qa_experiment/latest` at step 180744. Evaluate the frozen 25 repository validation records. Do not inspect or tune on the eight locked repository test records.
- Preserve all original checkpoint directories and backup files. New research checkpoints go under `Checkpoints/phase29_research/` only.

## Predeclared measurements and expansion rule

Use `MLX_ENABLE_TF32=0` before first Metal matmul. Numerical gate: maximum raw full/step logit difference <= 0.02, future-prefix error <= 0.0001, finite-difference gradient relative error <= 0.05. Record raw differences without centering or clipping. Free generation is scored independently of teacher-forced NLL. Report exact match and Wilson 95% intervals. A candidate may expand from 100 to 400 steps only if both-correct development accuracy improves by at least 10 percentage points over the immutable development baseline. No automatic long run.

Forensics records expected and generated UTF-8, first incorrect byte, correct-byte rank, entropy, EOS probability, answer NLL, prompt state norms, Delta memory norm and write/read gate statistics. One-byte branch trajectories feed the same correct continuation after a single differing byte; this isolates a local autoregressive perturbation. A Delta-read-disabled control sets pathway interpolation alpha to zero without changing parameters. The zero-state control starts at `<ASSISTANT_TURN>` without the question history. These controls are diagnostic and are not evaluated as deployable models.

## Candidate training objective

For answer bytes `y_1...y_n` and context `c`, let `NLL(c,y) = -(1/n) Σ_i log pθ(y_i | c,y_<i)`, including the terminal byte or EOS as specified by the dataset. `L_answer` is response-only masked `NLL`. For a minimally altered context `c−` whose answer differs, `L_context = softplus(m + NLL(c,y) − NLL(c−,y))`; this asks the correct context to score the same answer better. `L_robustness` is response NLL after a model-generated prefix deviation followed by an explicit revision boundary and a correct full answer. The revision boundary prevents supervising an impossible continuation of an incorrect prefix. `L_replay` is next-byte NLL on a held-out-safe bilingual general-language training stream. `L_total = L_answer + λ_context L_context + λ_robustness L_robustness + λ_retention L_replay`. Every coefficient and byte budget must be logged. Arm A uses `L_answer`; B adds robustness; C adds context; D adds both. The objective is a hypothesis, not a proven improvement.

The initial diagnostics in this directory do not constitute A-D training. They establish numerical and behavioral baseline evidence first, as required by the entry gate.

## Bounded readiness adaptation

The V2 readiness arms reuse the immutable Phase 28A-R1 semantic dataset SHA-256 `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21`. Only `train` examples update weights; `development` selects whether any expansion is allowed; `locked_test` is untouched. Each arm starts from the same V2 step 294860 checkpoint with a fresh FP32 Metal AdamW optimizer (`learningRate=1e-4`, `beta1=0.9`, `beta2=0.995`, `eps=1e-8`, `weightDecay=1e-5`, normalized update cap 20), gradient clip norm 1 and MLX seed 290151. Each arm executes at most 100 steps. `λ_context=0.3` in C/D, `λ_robustness=0.3` in B/D, and `λ_retention=0` in this initial four-arm screen; retention ablation remains untested. A uses response loss only. The generated first byte is collected without gradient; if it differs, B/D supervise an explicit `<REVISION>` token and the full correct answer after it. Training schedules use the same deterministic basic and paired examples per step. The immutable development baseline is zero both-correct pairs out of 20 across both languages. Expansion requires at least two both-correct development pairs out of 20 at 100 steps, a gain of 10 percentage points, before any 400-step run.
