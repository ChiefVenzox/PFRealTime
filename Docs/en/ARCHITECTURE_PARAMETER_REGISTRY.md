# Architecture Parameter Registry & Discrepancy Resolution Report

## 1. Context and Discrepancy Analysis

Across Phase 1 through Phase 14, two parallel architectural lines coexisted in the codebase:
1. **Multi-Layer Stacked Recurrent Networks** (such as `PFRealTimeModel` and `PFParallelState50M` with multi-layer TBPTT).
2. **Single-Layer Wide Associative Scan Architectures** (such as `PFParallelState(profile: ...)` with wide input dimension and high-dimensional linear associative scan).

This led to apparent discrepancies in historical documentation where different components cited parameter counts from different configurations of the same scale.

---

## 2. Definitive Registry of All Architectural Configurations

Implemented in `Sources/PFCore/ArchitectureRegistry.swift`, the registry strictly categorizes each model configuration under an immutable identifier:

| Configuration ID (`PFRTConfigID`) | Architectural Family | Layers | Dimensions ($D_{in}, D_{state}$) | Verified Parameter Count | Target Scale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PFRT-1M-RNN-Deep-4L` | Multi-Layer Sequential RNN | 4 | $H=240, E=160$ | **1,031,784** | 1M (+3.18%) |
| `PFRT-1M-Parallel-Wide-1L` | Wide Associative Scan | 1 | $D_{in}=352, D_{state}=512$ | **1,034,248** | 1M (+3.42%) |
| `PFRT-1M-Unified-V1` | Unified Sparse MoE + Matrix | 4 | $D_{in}=240, D_{state}=240$ | **1,152,360** | 1M (+15.2%) |
| `PFRT-1M-Unified-V2` | Top-1 Sparse MoE + Matrix V1 | 4 | $D_{in}=240, D_{state}=240$ | **998,119** | 1M (-0.19%) |
| `PFRT-1M-Unified-V3` | Learned Rep + Top-1 MoE + Matrix V2 | 4 | $D_{in}=240, D_{state}=240$ | **1,004,520** | 1M (+0.45%) |
| `PFRT-10M-RNN-Deep-8L` | Multi-Layer Sequential RNN | 8 | $H=560, E=384$ | **10,321,640** | 10M (+3.22%) |
| `PFRT-10M-Parallel-Single-1L` | Wide Associative Scan (Asym) | 1 | $D_{in}=1024, D_{state}=1792$ | **9,470,728** | 10M (-5.29%) |
| `PFRT-10M-Parallel-Multi-4L` | Stacked Associative Scan (Sym) | 4 | $D_{in}=1024, D_{state}=1792$ | **10,299,656** | 10M (+3.00%) |
| `PFRT-50M-Parallel-Single-1L` | Wide Associative Scan | 1 | $D_{in}=2304, D_{state}=4096$ | **46,803,208** | 50M (-6.39%) |
| `PFRT-50M-Parallel-Multi-6L` | Stacked Associative Scan | 6 | $D_{in}=1024, D_{state}=2048$ | **50,927,880** | 50M (+1.86%) |
| `PFRT-50M-RNN-Deep-14L` | Multi-Layer Sequential RNN | 14 | $H=944, E=640$ | **50,407,016** | 50M (+0.81%) |
| `PFRT-124M-Parallel-12L` | Stacked Associative Scan | 12 | $D_{in}=1024, D_{state}=2560$ | **126,499,080** | 124M (+2.02%) |
| `PFRT-500M-Parallel-24L` | Stacked Associative Scan | 24 | $D_{in}=1536, D_{state}=3456$ | **510,778,632** | 500M (+2.16%) |
| `PFRT-1B-Parallel-Dense-27L` | Phase 15 1B Native Architecture | 27 | $D_{in}=2048, D_{state}=4608$ | **1,020,836,616** | 1B (+2.08%) |

---

## 3. Regression Test Suite Audit (96 Tests)

The test count was audited across all targets in `Tests/`:
- **`PFTrainingTests`:** 36 passing tests.
- **`PFRuntimeTests`:** 3 passing tests (`testEventProcessorRingBufferDrain`, `testGenerationCancellation`, `testStateRollbackInputCorrection`).
- **`PFNeuralTests`:** 43 passing tests (including Phase 15 architecture and registry tests).
- **`PFCoreTests`:** 7 passing tests.
- **`PFByteEngineTests`:** 7 passing tests.
- **Total Passing Regression Tests:** **96 / 96 Tests (100% Passed)**.
