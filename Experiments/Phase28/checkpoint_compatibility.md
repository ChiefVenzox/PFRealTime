# Phase 26 checkpoint compatibility after the Phase 28A corrections

- **Parameter layout:** unchanged V2-10M; 10,130,329 parameters and 67 checkpoint tensors. No new trainable state.
- **Accelerated training function:** unchanged. `forwardSequenceFused` still uses the original Metal recurrence and original input/coupling projections. Its loss, target shift, and optimizer inputs were not edited. The independent full-Metal sample BPB re-evaluated at **2.06108665**, matching the historical **2.06108663** to calculation-rounding precision.
- **Incremental inference function:** its rank-one outer-product implementation changed from MLX `matmul` to broadcast elementwise multiplication. These are algebraically identical; float32 rounding differs. On the same 23,934 test targets, the corrected step path yielded **2.06127261 BPB**, versus full Metal **2.06108665**. The corrected step path still fails the strict full/step logit-equivalence criterion.
- **Sequential reference fallback:** the same rank-one implementation changed for mathematical consistency with the Metal kernel. This fallback is not the accelerated production training path.
- **Streaming decoder:** only boundary handling for incomplete UTF-8 before reset/EOS changed. Model weights and token IDs are unchanged.
- **Optimizer migration:** not attempted. The original FP32 optimizer state was neither overwritten nor reused for Phase 28 training. Even though the symbolic recurrence is unchanged, Gate 28A fails numerically, so training from the checkpoint would violate the frozen protocol.
- **Integrity:** weight, optimizer, source checkpoint, and all 2,018 backup hashes passed pre-audit verification. Final verification is recorded separately in `integrity_after.json`.

Compatibility conclusion: the checkpoint still loads and has unchanged parameter semantics for the accelerated training path, but **training/inference numerical equivalence has not been established**. This is insufficient to authorize semantic adaptation under the Phase 28 protocol.
