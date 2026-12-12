# Existing memory mathematics compared with the R4 hypothesis

| Component | Existing operation | Address geometry | R4 implication |
| --- | --- | --- | --- |
| `PFAdaptiveMemoryV5` | Gated outer-product write with elementwise erasure; read by projected query. | Separate `wKey` and `wQuery` on the current input. | Not a residual-corrective Delta update. Existing associative memory already supplies a continuous matrix and learned gates. |
| V2 `PFAdaptiveMemoryV6` inside `PFUnifiedNeuralArchitectureV2_10M` | The same broad gated write/erase pattern, with five temporal bands and matrix read integrated into output stages. | Separate byte-embedding key/query projections. | R3 trained the full model, so language and binding responsibilities were not isolated. |
| `PFDeltaRuleRelationalMemory` and V3 | `M' = M + beta(v−Mk)kᵀ` with normalized keys/queries and learned beta; native Metal forward and custom VJP. | Separate `wKey/wCtxKey` and `wQuery/wCtxQuery`. | The corrective mathematics, learned key/query, normalized reads, write gate, reset and Metal gradients already exist. R4 reuses this operator. |
| R4 research `PFRelationalBindingEngineV1` | Calls existing `PFDeltaRuleMetalEngine` on a small independently trainable byte encoder and gate; no backbone updates in a later integrated experiment. | One shared projection for write/read candidate. | New research hypothesis is address sharing, event eligibility and isolation, not a novel Delta formula. Requires learned transfer and causal proof. |

V3's numerical reference and Metal engine already test long-sequence gradients. R4's operator unit test uses smaller keys/values to test selective overwrite and unrelated preservation. A successful oracle-key test does not establish that the byte encoder discovers appropriate addresses. R4 does not replace production V2 or V3 and keeps V3 checkpoint lineage separate.
