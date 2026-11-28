# Critical Prompt Conditioning Investigation

## 1. Root Causes of Weak Prompt Conditioning in Phase 24

Forensic execution via [`PFPromptConditioningInvestigator.swift`](../../Sources/PFTraining/PFPromptConditioningInvestigator.swift) identified four distinct root causes:

1. **Double-Last-Byte Ingestion Bug (Code Defect)**: Legacy generation loops ran `forwardStep` over all prompt bytes $x_1 \dots x_T$, discarded `logits_T`, and then called `forwardStep(x_T, state: S_T)` a second time on generation step 0. This converted `"Hello, how are you?"` into `"Hello, how are you??"` and duplicated trailing UTF-8 continuation bytes (`0x80..0xBF`) on Turkish prompts ending in `ı, ü, ş, ğ, ö, ç`. Fixing this bug removed a mean distribution distortion of **`0.0891` nats JSD** (reaching `0.2762` nats on technical/math prompts and `0.1365` nats on `"Hello, how are you?"`).
2. **Corpus Domain Monoculture**: 99.89% English and >96% POSIX/Perl `roff` manual pages caused attractors in `PFAdaptiveMemoryV5` to collapse toward `pod2man` syntax regardless of prompt prefix.
3. **Context-Blind Hierarchical Stages in V1**: Stages 1–3 (`384` of `704` final features) mapped only the single current byte $x_t$, limiting nonlinear context-token interaction to the `320`-dim memory slice.
4. **Untrained Early-Exit Default**: `forwardStep` defaulted to `allowEarlyExit = true` even though `forwardSequence` never trained `wExitStage1/2`. Phase 25 defaults `allowEarlyExit = false` unless auxiliary exit supervision is enabled.

## 2. Incremental vs. Full-Sequence Equivalence & 8-Class Prompt Sensitivity

| Metric | Phase 24 Production | Phase 25 Improved 874K |
| :--- | :---: | :---: |
| **Incremental vs. Full-Seq Probability Equivalence (`JSD < 1e-3`)** | **YES** (`MaxLogitDiff = 0.132` over 35 steps from Metal GEMV vs tiled GEMM FP32 rounding) | **YES** (`MaxLogitDiff = 0.0925`) |
| **Mean Pairwise Prompt JSD Across 8 Prompt Classes** | `0.4373` nats | `0.4337` nats |
| **JSD From Empty Prompt (`"Hello, how are you?"`)** | `0.6222` nats (`L2 State = 19.49`) | `0.6464` nats (`L2 State = 19.20`) |
| **Conditional Info Gain (`"Hello, how are you?"`)** | `+0.8312` nats | **`+1.4044` nats** |
| **Turkish Prompt Self-NLL (`"Türkiye'nin başkenti"`)** | `8.8456` nats | **`2.6115` nats** |

The neural state and next-byte probability distributions measurably depend on prompt content (`JSD > 0.63` nats against empty state), and balanced Phase 25 training reduced Turkish prompt self-NLL by **6.23 nats**.
