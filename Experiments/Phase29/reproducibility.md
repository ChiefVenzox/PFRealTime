# Phase 29A reproducibility

All commands were run from the repository root on 10 December 2026. The reference Git commit was `f92271593cc48ac6697dea2ded6254d9a15d11be`. No git commit, push, reset, or branch modification was performed. `MLX_ENABLE_TF32=0` was set for Metal research evaluations. The semantic dataset SHA-256 is `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21` and the readiness seed is `290151`.

## Audit and numerical reproduction

- `swiftc -framework CryptoKit Experiments/Phase29/inventory.swift -o /tmp/pfphase29-inventory && /tmp/pfphase29-inventory`: exit 0, `baseline_inventory.json` and `integrity_before.json`.
- `/tmp/pfphase29-inventory --after`: exit 0, `integrity_after.json`; `allReferenceFilesUnchanged=true`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase28ar1 --gate-a1 --projection=fused`: exit 0, `reproduction/Experiments/Phase28AR1/gate_a1_fused.json` and `reproduction/gate_a1.log`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase28ar1 --objective-audit`: exit 0, `optimized_objective_audit.json` and `reproduction/objective_audit.log`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase28ar1 --canonical-audit`: exit 0, `canonical_audit.json` and `reproduction/canonical_audit.log`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase28ar1 --bpb --projection=fused`: exit 0, `sample_bpb_fused.json` and `reproduction/bpb.log`.

The Phase 28A-R1 commands were run from `Experiments/Phase29/reproduction` with links to original checkpoints and datasets so their output did not overwrite historical experiment files. See the raw logs in that directory for the exact command output.

## Forensics and bounded training

- `MLX_ENABLE_TF32=0 .build/release/pfphase29 forensics-v3 <checkpoint> 25 <output>`: exit 0 for initial, preferred and focused V3 checkpoints; raw outputs `generation_forensics_{initial,preferred,focused}.json` and `forensics_{initial,preferred,focused}.log`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase29 forensics-v3 <preferred-checkpoint> 25 <output> memory-off` and `zero-state`: exit 0; `memory_ablation_{off,zero_state}.json`, `memory_off.log` and `zero_state.log`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase29 gradient-check-v2`: exit 0, `gradient_check.json` and `gradient_check.log`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase29 readiness-v2 baseline`: exit 0, `development_baseline_v2.json`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase29 readiness-v2 A|B|C|D`: four exit-0 runs, `training_{A,B,C,D}.json`, `development_{A,B,C,D}.json` and matching logs. Each run starts from the same V2 checkpoint with a fresh optimizer; checkpoints are under `Checkpoints/phase29_research/`.
- `MLX_ENABLE_TF32=0 .build/release/pfphase29 memory-probe-v3`: synthetic contextual diagnostic; raw output `contextual_memory_probe.json` and log when complete.

## Integration and full validation

- `swift build -c release`: exit 0, `root_release_build.log`.
- `swift test`: exit 0, 192 passed, `root_tests.log`.
- `swift build --package-path Integrations/PFControlPlane -c release`: exit 0, `control_release_build.log`.
- `swift test --package-path Integrations/PFControlPlane`: exit 0, nine passed, `control_tests.log`.
- `swift build -c release --product pfphase29`: exit 0, `phase29_build.log`.
- `Integrations/PFControlPlane/.build/release/pfcontrol write-manifest <checkpoint>`: exit 0 for each new A–D checkpoint; `manifest_{A,B,C,D}.log`.
- `Integrations/PFControlPlane/.build/release/pfcontrol benchmark-control 100000`: exit 0, `control_overhead.json`.
- `swiftc Experiments/Phase29/summarize.swift -o /tmp/pfphase29-summarize && /tmp/pfphase29-summarize --root-tests-passed --control-tests-passed`: exit 0, summary JSONs and `summary.log`.

The logs and JSON reports record steps, hashes, measured costs and exit outcomes. Raw `.log` files are retained locally and excluded from Git by the repository's existing ignore rule; the versioned JSON evidence and commands above remain available for reproduction. Raw generation rows remain in the individual forensic files. The original checkpoints and historical dataset were not changed. New checkpoint manifests hash six files each. This run did not evaluate the historical locked repository test or the semantic locked test after adaptation.
