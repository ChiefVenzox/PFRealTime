# Phase 29A-R2 reproducibility

R2 uses the local Phase 29A-R1 work as its baseline. The previous public reference is `e7ea2769bc723fffb0905fda3026a1aac3c51ba8`. No Git commands are part of the R2 execution. No historical experiment output or checkpoint is an output target.

## Inputs and environment

- macOS Apple M5, 24 GiB unified memory, native Metal, Swift 6, pinned MLX-Swift.
- Immutable V2 source: `Checkpoints/phase26_fp32_completion_20261207/latest`, step 294860, 10,130,329 parameters.
- Immutable V3 source: `Checkpoints/repository_qa_experiment/best_combined_validation`, step 179082, 10,130,713 parameters.
- Before-run digest inventory: `integrity_before.json`, compared bytewise with all 294 R1 after-run digest entries and the five reference bundles.
- Frozen curriculum, seeds, budgets, stop rules, thresholds and selection policy: `protocol.md`. Model commands explicitly disable TF32.

## Native execution order

Run from repository root. The capacity command takes up to 25 minutes, stops at signal boundaries and writes `minimal_binding_capacity_progress.json` after each milestone. Its train-only runs never select a semantic candidate.

```sh
swiftc -O -framework CryptoKit Experiments/Phase29AR2/Integrity.swift -o /tmp/pfphase29ar2_integrity
/tmp/pfphase29ar2_integrity
swift build -c release --product pfphase29ar2
MLX_ENABLE_TF32=0 .build/release/pfphase29ar2 capacity
MLX_ENABLE_TF32=0 .build/release/pfphase29ar2 generalization
MLX_ENABLE_TF32=0 .build/release/pfphase29ar2 diagnostics
MLX_ENABLE_TF32=0 .build/release/pfphase29ar2 baseline-discrimination
MLX_ENABLE_TF32=0 .build/release/pfphase29ar2 baseline-retention
MLX_ENABLE_TF32=0 .build/release/pfphase29ar2 retention baseline
for arm in A B C D; do
  for seed in 291201 291202 291203; do
    MLX_ENABLE_TF32=0 .build/release/pfphase29ar2 train "$arm" "$seed" 100
  done
done
# Only if an arm reaches at least 2/20 at 100 steps, run its 400-step screen from the immutable source.
# Run retention for every such eligible 100-step candidate using: pfphase29ar2 retention ARM SEED 100
/tmp/pfphase29ar2_integrity --after
swift build -c release
swift test -c release
swift build --package-path Integrations/PFControlPlane -c release
swift test --package-path Integrations/PFControlPlane -c release
python3 Experiments/Phase29AR2/summarize.py
```

R2 controlled checkpoints are written only under `Checkpoints/phase29ar2_research/<arm>_seed<seed>_steps<budget>/latest`. The command refuses an existing destination. Use an isolated copy or move only R2 research outputs to reproduce a run. Each research checkpoint is independently manifested by PFControlPlane. `summarize.py` only assembles evidence; it performs no model execution or training.

The train-only curriculum has matching questions inside each contradictory pair and balanced answer frequencies. The 100-step controlled arms share the same example multiset and source checkpoint per seed; C/D change order within easy-to-hard blocks, while B/D add the first-byte objective. Their graph and supervision counts are distinct and reported. The original locked eight repository test records are never opened for tuning.

The capacity run was completed with an earlier resource parser that did not recognize macOS's `System-wide memory free percentage` label. The raw capacity milestones therefore say `unavailable` for system pressure. `resource_observations.json` contains separately sampled native `memory_pressure` readings; the parser is corrected in source. No capacity result was altered or rerun to replace this missing field. Peak RSS and Metal allocation were captured in the original milestones.

No controlled arm met the 2/20 expansion rule, so none was run for 400 steps. For a matched retention comparison, the R2 baseline and the 100-step seed 291201 checkpoints from all four arms were evaluated on the same historical English, Turkish, validation and test partitions. These are diagnostic retention results, not qualifying candidates. The R2 generalization probes were repeated as documented in `generalization_addendum.md`; the final run also wrote `trained_state_retention.json`.

The retention evaluator initially wrote a static `4096-byte test sample` description for every metric, even though the actual `sampleBytes`, hashes and target counts were correct and varied by partition. After the evaluations, only those description strings were corrected in the five `retention_*.json` artifacts and in the source. Numerical measurements were not modified.

The numerical record includes both the established raw-logit tolerance of 0.02 and a stricter 0.0001 comparison for reset isolation. The reset discrepancy is 0.000152588, so it meets the former and fails the latter. Both results remain explicit in `numerical_validation.json`; no threshold was relaxed.
