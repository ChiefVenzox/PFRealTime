# Phase 29A-R2 mathematical comparison

## Existing V3 associative rule

For learned byte embedding `x_t` and recurrent summary `c_t`, the V3 code computes

```
k_t = normalize(x_t W_key + c_t W_ctxKey + b_key)
q_t = normalize(x_t W_query + c_t W_ctxQuery + b_query)
v_t = tanh(x_t W_val)
beta_t = beta_max * sigmoid(x_t W_beta + b_beta)
e_t = v_t - M_(t-1) k_t
M_t = M_(t-1) + beta_t e_t k_t^T
r_t = M_t q_t
```

The native Metal kernel and incremental Swift path implement this same residual update. The R2 candidate in the brief is algebraically identical when its `alpha=1`; V3 already bounds the write coefficient and normalizes key/query. An `alpha<1` factor would add global forgetting. R1 found that V3 matrix separation survives to the answer boundary, so a new forgetting factor is **not** selected from current evidence. The V2 memory differs; this derivation does not imply V2 has the same rule.

For `||k||=1`, a write changes the prediction at the written key by

```
M_t k = M_(t-1) k + beta_t (v_t - M_(t-1) k).
```

Thus the local residual contracts by `(1-beta_t)` if later writes do not interfere. For another key `k_j`, the cross-effect is `beta_t e_t (k_t^T k_j)`; near-collinear keys collide. The actual diagnostic quantities are pairwise key cosine, query-to-relevant-key cosine, matrix norm, residual norm, beta, and readout-to-logit sensitivity. No symbolic entity ID or answer lookup is permitted.

## Existing state-conditioned output path

V3 multiplies retrieval by a learned `deltaPathwayGate` and a scalar diagnostic interpolation before concatenating it with temporal states. This combined state also reaches stage 3 through `wMemCtxBottleneck` and `wCtxToStage3`, then a fused layer normalization and `wFinalOut`. Consequently, `W_out` already sees the memory readout, and some state-conditioned nonlinear routing exists. A separate `z_memory = W_out P(r)` bypass would be a different computation because it skips layer normalization and hierarchy, but it is not justified solely by nonzero matrix separation. It would require localized causal evidence, parameter accounting, independent Swift/Metal implementations, gradient and full/step checks, and a controlled ablation before promotion.

The current R2 decision is therefore to preserve both architectures and first measure train-only binding capacity. `architecture_ablation.json` will distinguish existing-path diagnostic sweeps from a new mechanism. No mathematical novelty is claimed for the delta rule.
