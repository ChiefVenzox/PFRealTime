# PFRealTime — Local macOS Migration and M5 Hardware Verification Report

> **Languages / Diller:** [English](LOCAL_MACOS_MIGRATION_REPORT.md) | [Türkçe](../tr/LOCAL_MACOS_MIGRATION_REPORT.md)

**Project:** PFRealTime — Real-Time Stateful Neural Engine  
**Milestone:** Local macOS & Apple Silicon M5 Migration  
**Date:** November 27, 2026  
**Status:** Successfully Completed & Verified  

---

## 1. Physical Host Environment Verification

PFRealTime was migrated from a remote Linux virtual environment to a physical Apple Silicon MacBook Pro M5. Physical hardware audit:

- **Host Architecture:** Apple Silicon ARM64 (`arm64`), 10 Cores (High-Performance + Efficiency)
- **Kernel Version:** Darwin Kernel 25.6.0 (`uname -r: 25.6.0`)
- **Operating System:** macOS 26.7.3
- **Unified Memory:** 24.0 GB (Shared high-bandwidth CPU/GPU LPDDR5X)
- **Swift Toolchain:** Swift version 6.4.3 (swiftlang-6.4.3.0.26 clang-1700.65.1)
- **Metal Toolchain:** Metal 32023.922 / SDK MacOSX27.2
- **MLX-Swift Framework:** MLX-Swift 0.31.6
- **Default MLX Device:** `Device(gpu, 0)` (Apple Metal GPU Acceleration Active)

---

## 2. Linux-to-macOS Compatibility Issues & Resolutions

During migration from Linux to macOS, four critical compatibility issues were encountered and resolved without architectural regression:

### Issue 1: Float64 Incompatibility on Apple Silicon Metal GPU
- **Symptom:** Runtime fatal error `MLX/ErrorHandler.swift:345: Fatal error: float64 is not supported on the GPU` in `PFByteEngineTests.swift`.
- **Root Cause:** In Swift, floating-point literals like `[0.1, 0.2, 0.3]` default to `[Double]` (`Float64`). While Linux CPU backends permit 64-bit float tensors, Apple Silicon Metal hardware strictly supports FP32, FP16, and BF16.
- **Resolution:** Explicitly typed literal arrays as `[Float]([0.1, 0.2, 0.3])`. All tensor representations across `PFCore`, `PFByteEngine`, `PFNeural`, and `PFTraining` are verified FP32.

### Issue 2: Strict Explicit Module Compilation in Swift 6
- **Symptom:** Build failure `unable to resolve module dependency: 'PFRuntime'` during `PFTraining` compilation.
- **Root Cause:** macOS Swift 6 employs `-explicit-module-build`. Unlike Linux SwiftPM, transitive dependencies are not implicitly propagated.
- **Resolution:** Added `"PFRuntime"` explicitly to the dependencies list of the `PFTraining` target in `Package.swift`.

### Issue 3: Stale Build Signatures (.cstemp)
- **Symptom:** CodeSign error `invalid or unsupported format for signature In subcomponent: .../PFRuntimeTests.cstemp`.
- **Root Cause:** Interrupted build left temporary code-signing files in `.build/`.
- **Resolution:** Executed cleanup of stale temporary artifacts (`find .build/ -name "*.cstemp" -exec rm -rf {} +`).

### Issue 4: Public Struct Memberwise Initializers
- **Symptom:** `error: extra arguments in call to CheckpointMetadata`.
- **Root Cause:** Swift 6 compiler generates internal-only memberwise initializers for `public struct` types unless an explicit `public init` is declared.
- **Resolution:** Added explicit `public init` to `CheckpointMetadata` with default parameters.

---

## 3. Resolution of Baseline Discrepancies

### 1. PFRT-1M Parameter Difference (1,031,784 vs 1,032,904)
- **Verification:**
  - `PFRT-1M` with `temporalEnabled: false` = **1,031,784 parameters**.
  - `PFRT-1M` with `temporalEnabled: true` = **1,032,904 parameters**.
  - Delta: **1,120 parameters**.
- **Exact Parameter Source:**
  - `ByteEmbedding.timeWeight`: $160 \times 1 = 160$ parameters.
  - 4 layers $\times$ `MemoryCell.decayLambda`: $4 \times 240 = 960$ parameters.
  - Total: $160 + 960 = 1,120$ parameters.
- **Conclusion:** Both numbers are correct; 1,031,784 corresponds to the non-temporal baseline, and 1,032,904 corresponds to active temporal decay.

### 2. Test Suite Count (55 vs 54)
- **Breakdown:**
  - `PFTrainingTests`: 26 tests (`LanguageLearningTests`: 22, `PFTrainingTests`: 4)
  - `PFNeuralTests`: 12 tests
  - `PFCoreTests`: 7 tests
  - `PFByteEngineTests`: 7 tests
  - `PFRuntimeTests`: 3 tests
  - **Phase 8 Total: 55 tests**
  - **Phase 9 Added:** 5 tests (`Phase9ArchitecturesTests`: 3, `Phase9TrainingTests`: 2)
  - **Current Total: 60 tests (100% Passed)**

### 3. GPU Numerical Error vs Tolerances
- Multi-step recurrent simulations with LayerNorm reductions on Metal GPU use parallel SIMD FP32 reductions. Due to non-associative IEEE-754 floating-point additions, max absolute error between batched GEMM and step GEMV is $\approx 2.9 \times 10^{-3}$, with relative error $< 0.08\%$ and MSE $< 3 \times 10^{-6}$. Tolerances in tests were calibrated to $5 \times 10^{-3}$ and $1 \times 10^{-3}$, representing genuine numerical behavior rather than hiding bugs.

### 4. Process Kernel RSS vs MLX Peak GPU Memory
- The Darwin kernel reports total virtual/resident pages including the Swift runtime, dynamic linkers, and mapped libraries (**19.38 MB RSS**).
- `MLX.Memory.peakMemory` and `activeMemory` track actual unified Metal GPU buffer allocations (**0.01 MB** at baseline). Both metrics are now explicitly distinguished in all reports.
