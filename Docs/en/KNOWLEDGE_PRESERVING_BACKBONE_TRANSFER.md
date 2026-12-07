# Knowledge-Preserving Backbone Transfer (`V2 Step 176,382 -> V3-10M-Delta`)

**Source Checkpoint:** `Checkpoints/phase26_production_10m/latest/` (`Step 176,382`, `264,045,372` supervised bytes, SHA-256 `4a2bbaa70ecb72827fd63eb6077fcf787326c9d84a911325a38b4a0a5e199e4e`)  
**Implementation:** `transferBackboneFromV2` in `PFUnifiedNeuralArchitectureV3_10M_Delta.swift` & `PFPhase28TrainingAndCurriculumEngine.swift`

---

## 1. Forensic Discovery During Backbone Migration

During Diagnostic Run #1, setting `ctxBottleneckDim = 128` in `V3` instead of `96` (`V2-10M`'s actual bottleneck dimension) skipped transferring `wMemCtxBottleneck [1280, 96]` and `wCtxToStage3 [96, 1536]` (`270,336` learned Stage-3 modulation parameters), inflating `t=0` validation NLL to `2.1518`. Aligning `ctxBottleneckDim = 96`, `mem_` key prefixes, and ReLU stage activations enabled exact transfer of **`10,064,665 / 10,130,713` (`99.35%`)** scalar parameters from `Step 176,382`, leaving only **`66,048` (`0.65%`)** newly initialized parameters (`wCtxKey [256, 128]`, `wCtxQuery [256, 128]`, `bKey [128]`, `bQuery [128]`, `deltaPathwayGate [256]`).

---

## 2. Pathway Interpolation & Zero-Step Variance Calibration

Because `V2-10M` normalized queries by $1/\sqrt{128}$ whereas `V3-10M-Delta` uses unit-norm queries $\|q_t\|_2 = 1$, uncalibrated unit scale (`alpha = 1.00`) increases initial Delta readout magnitude into downstream stages:

| Pathway Interpolation Scale ($\alpha$) | `0.00` (5-Band Only) | `0.08` | `0.22` | `0.50` | `1.00` (Uncalibrated) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Step General Validation NLL (nats) | `1.8481` | `1.8440` | **`1.8387`** | `1.8394` | `1.8951` |

Notice an important scientific finding: even at $\alpha = 0.00$ (where only the 5 recurrent bands are active), validation NLL is `1.8481` vs `1.6610` in full `V2-10M`. This proves that in `Step 176,382`, `V2`'s `[128 x 256]` selective-erasure matrix slot (`memOut[1024..<1280]`) actively contributed **`0.1871` nats** of predictive language-modeling signal! Consequently, changing the relational memory dynamics cannot preserve `100.0%` identical `t = 0` logits—confirming Section 7's warning against claiming exact zero-step preservation when memory dynamics change.

---

## 3. Four-Condition Migration Comparison

| Condition | Params Transferred | Adaptation Steps | General Val NLL | EN Val NLL | TR Val NLL | Mean JSD vs V2 (nats) | Rel. Logit L2 Error | Contextual Probe Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. Original V2 Production (Step 176,382)` | `10,130,329` (`100%`) | `0` | **`1.6610`** | `1.6588` | `1.6688` | `0.0000` | `0.0000` | `50.0%` |
| `2. Fresh V3 Random Init` | `0` (`0%`) | `0` | `5.6597` | `5.6633` | `5.6414` | `0.6185` | `1.0005` | `66.7%` (random tie) |
| `3. V3 Transferred Backbone (t = 0)` | **`10,064,665` (`99.35%`)** | `0` | **`1.8440`** | **`1.7871`** | **`1.8718`** | **`0.0535`** | **`0.0762`** | `50.0%` |
| `4. V3 + Stage A Memory Warmup` | `10,064,665` | `120` (`7.01s`) | `2.1824` | `1.8373` | `2.2681` | `0.1195` | `0.1157` | `50.0%` |
| `5. V3 After Stages B–D Joint Adaptation` | `10,064,665` | `500` (`35.73s`) | **`1.7712`** | **`1.7109`** | **`1.7475`** | — | — | **`50.0%`** (+`1.4605` DlgVal) |

Transferring the `Step 176,382` backbone immediately recovers **`3.8157` nats** (`5.6597 -> 1.8440`, `91.4%` JSD reduction) over random initialization at `t = 0`, and subsequent joint backbone + memory adaptation (`Stages B–D` at `3.0e-5..4.5e-5` LR) lowers general validation NLL further to **`1.7712`** (`1.6364` on independent held-out P26 test). Note that freezing the backbone while adapting only Delta parameters (`Stage A` steps `0..74` at `1.2e-4` LR) temporarily increased Turkish NLL (`2.2681`) before joint unfreezing (`Stages B–D`) smoothly aligned the stages with the new Delta readout (`2.521` BPB).
