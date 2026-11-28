# Contributing to PFRealTime

Thank you for your interest in contributing to **PFRealTime**, an independent research framework exploring stateful non-Transformer neural architectures in Swift 6 on Apple Silicon.

## Core Engineering & Scientific Principles

1. **Pure Swift 6 & MLX-Swift**: All core modules (`PFCore`, `PFByteEngine`, `PFNeural`, `PFTraining`, `PFRuntime`, `PFGrowth`, `PFBenchmark`, `PFCLI`) must build cleanly with `swift build` without introducing Python, PyTorch, external tokenizers, or pretrained Transformer weights.
2. **Mathematical Transparency**: Architectural modifications must be accompanied by exact equations derived from the actual implementation and unit tests verifying numerical invariants (forward-step vs. sequence equivalence, gradient propagation, finite values, and parameter counts).
3. **Scientific Honesty**: Report negative results, failed ablations, and benchmark limitations openly. Never hardcode outputs, cherry-pick seeds without disclosure, or compare evaluations across mismatched test distributions without explicit notes.
4. **Bilingual Documentation**: Substantive architectural or benchmark updates should keep English (`README.md`, `Docs/en/`) and Turkish (`README.tr.md`, `Docs/tr/`) documentation consistent.
5. **Zero Secrets or Large Binaries**: Do not stage model checkpoints (`Checkpoints/`), multi-megabyte raw corpora, personal filesystem paths, or credentials.

## Local Verification Checklist Before Opening a Pull Request

```bash
swift build -c release
swift test
```

Ensure all existing unit tests pass (`0` failures) and add targeted unit tests under `Tests/` for any new neural, runtime, or training component.

## Licensing

By submitting a contribution to this repository, you agree that your contribution will be licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE)).
