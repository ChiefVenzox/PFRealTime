# Phase 28A-R1 numerical mechanism and amplification

## Controlled precision experiment

The checked-in MLX source defines `enable_tf32()` in `.build/checkouts/mlx-swift/Source/Cmlx/mlx/mlx/utils.h` with `get_var("MLX_ENABLE_TF32", 1)`. Its Metal `matmul.cpp` selects the NAX path for float32 when that setting is enabled and falls back to the ordinary steel GEMM when disabled. The experiment toggled only this process setting on identical stored Phase 26 inputs and weights. Tensor storage remained float32. The exact internal NAX product and accumulation implementation was not separately instrumented; the claim is that the **backend-selected numerical path**, not a changed recurrence equation, caused the observed difference.

The trained `r_ultra` input projection at plain-probe position 26 had maximum error against a native Swift serial Double dot product of **0.00564431** with TF32 enabled, **0.00000421830** with it disabled, and **0.00000092406** for a separate single-token matmul. Input and weight dtypes were float32; their maximum magnitudes were 0.70877 and 2.41318. At position 0 the corresponding fused errors were 0.00410556 versus 0.00000211815. The parameter-matched random model had position-26 fused errors 0.00008504 versus 0.00000007159. Shape and stride metadata, all sampled projection errors, relative errors, p95, RMS, and magnitudes are in `projection_reference_tf32_on.json` and `projection_reference.json`.

Isolating the projection operation while leaving TF32 on reduced the four-probe maximum raw full-sequence versus incremental logit difference from **2.186218** to **1.592087** with separate sequence projections. Separate per-token projections also yielded **1.592087**. Both still failed 0.02. Disabling TF32 while keeping the original fused projection yielded **0.00097656**. Thus neither splitting the projection nor changing tensor storage was needed for the effective numerical correction; consistent precise FP32 backend selection was. The original fused operation remains the accelerated default. `pfphase28ar1` sets `MLX_ENABLE_TF32=0` before its first model matmul by default, and `--tf32-on-control` explicitly restores the historical control in a new process.

## Error propagation under the same trained weights

At plain-probe position 8, the largest logit-difference position, the following maximum absolute differences were measured. The stage trace evaluates identical single-token stage equations once with full-sequence memory output and once with incremental memory output. It additionally reports the residual between that single-token stage calculation and the true full-sequence output, so its figures are local sensitivity measurements rather than an additive attribution of the final discrepancy.

| Component | TF32 on | TF32 off |
| --- | ---: | ---: |
| Fused versus separate `r_ultra` projection | 0.00956535 | 0.00000762939 |
| Five-band and matrix memory output | 0.02135849 | 0.00001907349 |
| Context stage 1 | 0.00649673 | 0.00000442564 |
| Hierarchical stage 1 | 0.00018108 | 0.00000011921 |
| Context stage 2 | 0.21778679 | 0.00012302 |
| Hierarchical stage 2 | 0.21785831 | 0.00012350 |
| Context stage 3 | 0.00943565 | 0.00000715256 |
| Hierarchical stage 3 | 0.22092819 | 0.00012541 |
| Final normalization | 0.13800856 | 0.00007771 |
| Single-token stage output logits | 2.26110840 | 0.00134277 |
| Actual optimized full versus step logits | 2.18621826 | 0.00097656 |

The context-2 perturbation is about **10.2 times** the memory-output perturbation at this position. The actual final logit discrepancy is about **229 times** the selected `r_ultra` projection discrepancy, although many projections and nonlinearities differ simultaneously, so this is a descriptive ratio, not a causal Jacobian estimate. The single-token calculation using the full memory output differs from the actual full-sequence logit by 0.07489 with TF32 on; final-stage GEMM shape also contributes. With TF32 off that residual is 0.00036621. Per-position five recurrent bands, matrix memory, retrieval, context stages, normalization, logit metrics, JSD, and top-two gaps are retained in `trace_fused_tf32_on.json` and `trace_fused.json`.

At position 1, the initial `r_ultra` projection difference of 0.00639725 corresponded to phrase-band state difference 0.00285864, memory-output difference 0.00643134, and final logit difference 0.142334. With TF32 off the same position's projection difference was 0.00000572205, phrase-band difference 0.00000160933, memory-output difference 0.00000286102, and final logit difference 0.00018311. No changed symbolic recurrence was necessary to produce this reduction.

## Independent recurrence and objective checks

The recurrence references remain native Swift Double: four-step 256-dimensional RMS-band maximum error **4.61370e-7** and three-step 128×256 matrix memory with a middle reset maximum final-state error **2.92025e-10**; retrieval maximum error **2.76658e-9**. The optimized objective's manually shifted NLL error was **3.10245e-7**, answer-mask error **3.12676e-7**, future-token leakage **0**, and final-output-weight finite-difference gradient relative error **1.12151e-5** under TF32-off execution. The 9 decoder and 2 mathematical regression tests passed. This evidence verifies the measured path and test cases; it does not prove bit-identical behavior for every possible prompt or future MLX version.
