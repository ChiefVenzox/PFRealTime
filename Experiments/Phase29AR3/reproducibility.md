# Phase 29A-R3 reproducibility

Run from the PFRealTime repository root on the stated Apple M5/24 GiB host. R3 uses the local R2 implementation as its baseline and does not execute Git commands or modify historical outputs. All native model commands set `MLX_ENABLE_TF32=0`; the executable also sets it before loading models. The frozen protocol, seeds, partition rules, budgets and thresholds are in `protocol.md`. The full source is under `Sources/` and the entry product is `pfphase29ar3`.

## Inputs

- V2: `Checkpoints/phase26_fp32_completion_20261207/latest`, step 294860, 10,130,329 parameters.
- V3 reset audit: `Checkpoints/repository_qa_experiment/best_combined_validation`, step 179082, 10,130,713 parameters.
- R2 after-run SHA inventory: `Experiments/Phase29AR2/integrity_after.json` (306 entries, including all prior 294).
- Frozen real-language partitions: `Datasets/corpus_phase26`; repository QA validation is separate from the locked test.
- Research checkpoints: `Checkpoints/phase29ar3_research/<arm>_seed<seed>_steps<budget>/latest`. The command refuses an existing destination. Each bundle has a checked weight digest, optimizer state, shapes, configuration and PFControlPlane manifest.

## Native execution

```sh
swiftc -O -framework CryptoKit Experiments/Phase29AR3/Integrity.swift -o /tmp/pfphase29ar3_integrity
/tmp/pfphase29ar3_integrity
swift build -c release --product pfphase29ar3
MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 reset-audit
MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 dataset
MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 shortcuts
for budget in 100 400; do
  for arm in A B C; do
    for seed in 291301 291302 291303; do
      MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 train "$arm" "$seed" "$budget"
    done
  done
done
# Extend to 1000/2000 only if the exact frozen development rule in protocol.md is met.
# Evaluate the selected dynamic arm and its matched static control on frozen development.
# Run state-audit and retention for the selected checkpoint.
MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 cost-audit
for arm in A B C; do
  MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 evaluate "$arm" 291302 400
  MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 train-evaluate "$arm" 291302 400
  MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 state-audit "$arm" 291302 400
  MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 retention "$arm" 291302 400
done
MLX_ENABLE_TF32=0 .build/release/pfphase29ar3 retention baseline
/tmp/pfphase29ar3_integrity --after
swift build -c release
swift test -c release
swift build --package-path Integrations/PFControlPlane -c release
swift test --package-path Integrations/PFControlPlane -c release
python3 Experiments/Phase29AR3/summarize.py
swift Experiments/Phase29AR3/ReportPDF.swift Docs/en/PHASE_29A_R3_DYNAMIC_RELATIONAL_LEARNING.md Docs/en/PHASE_29A_R3_DYNAMIC_RELATIONAL_LEARNING.pdf
swift Experiments/Phase29AR3/ReportPDF.swift Docs/tr/PHASE_29A_R3_DYNAMIC_RELATIONAL_LEARNING.md Docs/tr/PHASE_29A_R3_DYNAMIC_RELATIONAL_LEARNING.pdf
```

Training starts from the immutable source for each requested budget; a 400-step run repeats the same first 100 deterministic episodes rather than resuming a modified 100-step checkpoint. Each optimizer update trains both counterfactual variants. The case tag is irrelevant to the label and identical between variants; it prevents exact-text overlap across disjoint episode seeds. `uniqueSemanticTasks` excludes the tag, whereas `uniqueExactPromptVariants` includes it. The three arms have identical main answer targets and sequence-length digests within each seed and budget. C has extra auxiliary graph cost, reported separately.

The reset audit's full-sequence comparison deliberately includes both long and short shapes to reproduce the R2 discrepancy. It also executes independent stepwise, split and same-length paths. The strict 0.0001 reset criterion is reported separately from the historical 0.02 raw-logit threshold. Training on a path stops if independent reset isolation fails. The locked test generator is used only for overlap and checksum audit; its predictions never select a checkpoint.

## Completed run and limits

All 18 A/B/C seed-by-budget runs completed at 100 and 400 steps. The highest dynamic 400-step IID screen was 5/32; the frozen two-seed 16/32 and four-pair advantage rule was not met, so no 1,000/2,000-step run or V3 replication was started. Detailed independent generation, complete 400-pair training generation, state interventions and retention were run for seed 291302. The global research training/evaluation wall budget stayed below 45 minutes. The maximum recorded training RSS was below 3.1 GB; Metal allocation varied by run and is recorded in `training_cost.json`, along with system-free percentage and the 81,042,632-byte optimizer state. Auxiliary C forward positions are reported separately. The full root and PFControlPlane release build and tests passed; their logs are `full_build.log`, `root_test.log`, `control_build.log`, `control_test.log`.

The streaming after-scan preserved all 306 prior weight digests and verified 324 total after 18 new R3 bundles. `artifact_integrity_before.json` and `artifact_integrity_after.json` separately compare 183 R1/R2 documents and experiment artifacts. The five historical references also matched. Generated reports and summary files are downstream evidence, not inputs to checkpoint selection. No Git operation was executed.
