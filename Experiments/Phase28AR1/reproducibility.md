# Phase 28A-R1 reproducibility

Hardware: Apple M5, 10 CPU cores, 24 GiB unified memory. Swift **6.4.3**, MLX-Swift package resolved by `Package.swift`. Run from the PFRealTime repository root. The R1 executable sets `MLX_ENABLE_TF32=0` **before its first model matmul** by default; `--tf32-on-control` starts an explicit historical control in a fresh process. Do not set that flag for semantic training. The same source checkpoint and frozen four-probe streams are used throughout. No Python, external model, Git operation, or Phase 29 command is part of this workflow.

1. Read `protocol.md` and `semantic_replication_protocol.md`. Run the protected-artifact verifier (compile it with `swiftc` first if needed):

   ```sh
   swiftc Experiments/Phase28AR1/verify_integrity.swift -o /tmp/pfphase28ar1_integrity
   /tmp/pfphase28ar1_integrity before
   swift build -c release --product pfphase28ar1
   ```

2. Repeat isolated numerical controls before training. Preserve each control JSON before rerunning the same mode with a different precision setting.

   ```sh
   .build/release/pfphase28ar1 --projection-audit --tf32-on-control
   .build/release/pfphase28ar1 --gate-a1 --projection=fused --tf32-on-control
   .build/release/pfphase28ar1 --gate-a1 --projection=separateSequence --tf32-on-control
   .build/release/pfphase28ar1 --gate-a1 --projection=separateToken --tf32-on-control
   .build/release/pfphase28ar1 --projection-audit
   .build/release/pfphase28ar1 --gate-a1 --projection=fused
   .build/release/pfphase28ar1 --bpb --projection=fused
   .build/release/pfphase28ar1 --objective-audit
   .build/release/pfphase28ar1 --random-gate --tf32-on-control
   .build/release/pfphase28ar1 --random-gate
   .build/release/pfphase28ar1 --optimizer-compat
   .build/release/pfphase28ar1 --canonical-audit
   .build/release/pfphase28ar1 --canonical-speed
   ```

   The detailed `--projection=fused` trace was run once with `--tf32-on-control` and once without; the former was copied to `trace_fused_tf32_on.json` before the latter wrote `trace_fused.json`. The corresponding A1 and projection-reference JSON controls were likewise copied to `*_tf32_on.json`. No numerical threshold changed between runs. `MLX_ENABLE_TF32=0` can equivalently be set in the shell for the precise path; the executable's default does this automatically.

3. Generate the split-specific replication dataset, verify the manifest hash `cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21`, and run 100 fresh-state steps per arm:

   ```sh
   .build/release/pfphase28ar1 --semantic-manifest
   .build/release/pfphase28ar1 --semantic-baseline
   .build/release/pfphase28ar1 --semantic-arm=standard
   .build/release/pfphase28ar1 --semantic-arm=masked
   .build/release/pfphase28ar1 --semantic-arm=counterfactual
   .build/release/pfphase28ar1 --semantic-arm=hybrid
   .build/release/pfphase28ar1 --semantic-bpb=standard
   .build/release/pfphase28ar1 --semantic-bpb=masked
   .build/release/pfphase28ar1 --semantic-bpb=counterfactual
   .build/release/pfphase28ar1 --semantic-bpb=hybrid
   swift Experiments/Phase28AR1/cost_accounting.swift
   ```

   Choose a winner from development metrics and independent BPB, freeze `semantic_selection.json`, then run the locked test **once** on a fresh reproduction workspace. In this recorded run the diagnostic selection was `masked`; its aggregate development pair gain was 1/20 versus 0/20, below the 10-point expansion rule. The executable refuses a second locked-test write at the existing path.

   ```sh
   .build/release/pfphase28ar1 --semantic-heldout=masked
   .build/release/pfphase28ar1 --critical-pair=masked
   ```

4. Verify regression tests, protected artifacts, and the final gate summary:

   ```sh
   swift test --filter PFByteEngineTests
   swift test --filter Phase28MathRegressionTests
   /tmp/pfphase28ar1_integrity after
   swift Experiments/Phase28AR1/verify_gates.swift
   ```

   Expected recorded outcome: **A1 PASS, optional canonical research A2 PASS, semantic FAIL, integrity PASS; overall PARTIAL**. The 9 decoder and 2 mathematical tests pass. Raw JSON includes all candidate generations and incorrect answers. The pilot with shared sentence templates and its four experimental checkpoints remain separately archived. Binary property-list research weights can be restored using the `loadSemanticCheckpoint` helper in `SemanticTraining.swift`; the original Phase 26 checkpoint is never overwritten.

The split generator is deterministic enumeration and reports seed `280141` as protocol metadata; it does not draw pseudorandom values. Training starts MLX seed `280151`, but small cross-process floating-point differences in update order were observed between repeated runs from identical starting weights. Thus exact weight-file hashes are not guaranteed to repeat, and a fresh run should compare metrics within stated tolerances rather than demand bitwise equality.
