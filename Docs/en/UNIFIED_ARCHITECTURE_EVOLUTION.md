# Unified Architecture Evolution & Dynamic Sparsity Audit

## 1. Executive Summary & Scientific Clarification

Phase 10 and Phase 11 established `PFUnifiedState`, an architecture uniting associative parallel state recurrence, adaptive representation, and sparse Mixture-of-Experts routing. However, earlier reports claimed a dynamic computational sparsity of 48.5% across all workloads.

In Phase 12, a rigorous computational graph audit was conducted to distinguish between:
1. **Theoretical Parameter Activation**: Counting non-zero router weights.
2. **Actual Executed Floating-Point Operations (FLOPs)** in Metal GPU kernels.

This investigation revealed a fundamental duality between training and real-time streaming inference.

---

## 2. Training vs Inference Computational Sparsity

```
+----------------------------------------------------------------------------------------------------+
|                               PFUNIFIEDSTATE COMPUTATIONAL AUDIT                                   |
+------------------------------------+---------------------------------------------------------------+
| Training Mode (forwardSequence)    | Inference Mode (step)                                         |
| - Soft Mixture-of-Experts Routing  | - Hard / Conditional Dynamic Routing                          |
| - stackedExperts * expandedProbs   | - Active Expert: Top-1 Executed                               |
| - ALL 4 Experts Evaluated on Metal | - 3 Idle Experts Completely Skipped                           |
| - Actual Computational Sparsity: 0%| - Actual Computational Sparsity: 75.0%                        |
+------------------------------------+---------------------------------------------------------------+
```

### 2.1 The Training Regime: Soft MoE Parallel Execution
In `PFUnifiedState.forwardSequence(tokens:)`, the forward pass computes outputs across all $N_{experts} = 4$ through parallel matrix multiplications:
```swift
let stackedExperts = stack(expertOutputs, axis: 1) // [B, 4, T, H]
let expandedProbs = expandedDimensions(expertProbs, axis: -1) // [B, 4, T, 1]
let combinedH = sum(stackedExperts * expandedProbs, axis: 1) // [B, T, H]
```
- **Gradient Backpropagation**: Backpropagating gradients to the router requires non-zero gradients across all expert paths.
- **Hardware Dispatch on Apple Silicon**: In Metal GPU execution, dispatching 4 uniform parallel scan kernels is substantially more efficient than executing ragged irregular tensor operations.
- **Scientific Truth**: In sequence training, **all 4 experts are fully executed**. The actual training FLOP reduction is **0.0%**.

### 2.2 The Inference Regime: Genuine Single-Step Conditional Sparsity
In `PFUnifiedState.step(token:state:)`, real-time byte ingestion processes tokens individually ($T = 1$):
```swift
let topExpertIdx = argMax(routerLogits, axis: -1).item(Int.self)
let (nextH, nextS) = experts[topExpertIdx].step(x: h, state: state.expertStates[topExpertIdx])
```
- **Conditional Execution**: Only the selected expert executes matrix multiplications and recurrent state transitions.
- **Memory & FLOP Reduction**: 3 of the 4 expert sub-networks remain completely dormant.
- **Scientific Truth**: In single-step continuous inference, **75.0% of expert parameters are skipped**, yielding genuine physical latency savings on Apple Silicon.

---

## 3. Systematic Ablation Benchmark (Phase 12 Verification)

To isolate the contribution of each architectural subsystem, five unified state variants were instantiated and evaluated under identical conditions:

| Ablation Profile | Description | Total Trainable Parameters | Inference Active Parameters | Inference Sparsity | Training Sparsity |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ablation 1 (Full Unified)** | Top-1 Routing + Adaptive Rep + Memory | 871,688 | 448,520 | **48.55%** | **0.0%** |
| **Ablation 2 (No Routing)** | 4 Uniform Weighted Experts (Soft Ensemble) | 871,688 | 871,688 | 0.00% | 0.0% |
| **Ablation 3 (No Representation)** | Identity Boundary / Static Scaling | 871,208 | 448,040 | 48.57% | 0.0% |
| **Ablation 4 (No Selective Memory)**| Standard Recurrent Linear Scan | 794,888 | 371,720 | 53.24% | 0.0% |
| **Ablation 5 (Pure Baseline)** | Single-layer Dense Parallel State | 358,408 | 358,408 | 0.00% | 0.0% |

---

## 4. Summary of Architectural Recommendations

1. **Retain Soft MoE for Training**: Soft routing provides the dense gradient feedback necessary for stable representation acquisition and avoids router mode collapse.
2. **Enforce Conditional Dispatch for Streaming Inference**: Single-step execution must exploit Top-1 hard gating to maintain sub-millisecond per-byte responsiveness on Apple Silicon.
3. **Transparent Reporting**: Documentation must always state inference computational sparsity separately from training computational cost.
