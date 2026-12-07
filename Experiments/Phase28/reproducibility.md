# Phase 28A reproducibility and execution limits

Run from the repository root on Apple Silicon/macOS with Swift 6 and resolved MLX-Swift dependencies. The Phase 26 checkpoint and corpus are read only. No Python, PyTorch, TensorFlow, or external weights are used.

## Protected artifact verification

```sh
swiftc Experiments/Phase28/verify_integrity.swift -o /tmp/pfphase28_integrity
/tmp/pfphase28_integrity before
/tmp/pfphase28_integrity after
```

The verifier streams SHA-256 over the final weights and FP32 optimizer, the four source checkpoint files listed in the Phase 26 run manifest, and every file in the 2,018-entry rollback manifest. It writes `integrity_before.json` and `integrity_after.json`. `swiftc` is used because the local `swift` JIT did not link CryptoKit symbols; the compiled Swift binary passed.

## Numerical trace and separate BPB paths

```sh
swift build -c release --product pfphase28math
./.build/release/pfphase28math
./.build/release/pfphase28math --bpb
```

The first command writes `inference_trace_after_outer_fix.json`: all four frozen token streams, per-position projection, five band/matrix state, memory-output, full Metal/sequential/step logit, JSD, argmax, and top-two-gap measurements, plus native Swift Double references. The second writes `sample_bpb_full_vs_corrected_step.json` on the same 24,576-byte test stream and scores 23,934 targets under each path independently. Seed **280028**. The original pre-fix full/step data and unchanged semantic benchmark remain in `Experiments/Phase27/experiment027_inference_localization.json` and `experiment027_semantic_benchmark.json`.

## Regression tests

```sh
swift test -c release --filter PFByteEngineTests
swift test -c release --filter Phase28MathRegressionTests
```

The first command passed **9 tests**, including two new reset/EOS UTF-8 cases; the second passed **2 tests** for Metal rank-one memory/reset and the RMS recurrence against a Double reference. Full command outputs are `decoder_regression_tests.log` and `math_regression_tests.log`. An earlier compile attempt of the new neural test used an internal MLX `broadcast` API and failed; it was corrected to use explicit arrays before the recorded passing run. No failures were hidden.

## PDF reports

```sh
swift Experiments/Phase28/ReportPDF.swift Docs/tr/PHASE_28_SEMANTIC_LEARNING_AND_CONTEXTUAL_INTELLIGENCE.md output/pdf/PHASE_28_SEMANTIC_LEARNING_AND_CONTEXTUAL_INTELLIGENCE_TR.pdf
swift Experiments/Phase28/ReportPDF.swift Docs/en/PHASE_28_SEMANTIC_LEARNING_AND_CONTEXTUAL_INTELLIGENCE.md output/pdf/PHASE_28_SEMANTIC_LEARNING_AND_CONTEXTUAL_INTELLIGENCE_EN.pdf
```

The frozen logit threshold remains **0.02**. The corrected path fails at **2.186218**, so no Phase 28B–E semantic training, curriculum dataset, objective-arm result, architecture ablation, held-out Phase 28 benchmark, or trained Phase 28 checkpoint was generated. `Checkpoints/phase28_semantic_learning/README.md` records this intentional empty checkpoint directory. The [failure register](failure_register.md) names every skipped measurement. No Phase 29 work was started.
