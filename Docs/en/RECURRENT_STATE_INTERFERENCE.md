# Persistent Recurrent State Interference Investigation

## 1. Cross-Turn Contamination Measurement

In [`PFPromptConditioningInvestigator.swift`](../../Sources/PFTraining/PFPromptConditioningInvestigator.swift), Turn 1 ingested `"Secret keyword: Ankara. Explain POSIX shell options."` and generated 96 bytes, followed by an unrelated Turn 2 Turkish prompt `"Merhaba, bugün hava çok güzel çünkü"`.

| State Progression Mode | Phase 24 JSD vs. Clean Reset | Phase 24 Roff Artifacts | Phase 25 JSD vs. Clean Reset | Phase 25 Roff Artifacts |
| :--- | :---: | :---: | :---: | :---: |
| **`completion` (Reset Before Prompt)** | `0.0000` nats | `1` | `0.0000` nats | **`0`** |
| **`persistent` (Full Prompt + Response State)** | `0.0346` nats | `4` (4x worse!) | `0.0002` nats | **`0`** |
| **`user_input_only` (Rollback Generated State)** | `0.0055` nats | **`0`** | `0.0003` nats | **`0`** |
| **`dialogue` (`<USER_TURN>` / `<ASSISTANT_TURN>`)** | — | — | `0.4658` nats | **`0`** |

## 2. Key Findings & Implemented Inference Modes

- In Phase 24, carrying generated responses forward (`persistent`) multiplied `roff` formatting contamination **4x** (`1 -> 4` artifacts) because the model's own man-page output reinforced its ultra-slow memory band ($t_{1/2} = 2,980$ B).
- Rolling back generated response states (`user_input_only`) cut cross-turn distribution drift by **84%** (`0.0346 -> 0.0055` nats) while preserving user-input state progression.
- `pfcli chat` now defaults to clean `completion` mode and explicitly supports `:mode completion`, `:mode persistent`, `:mode user_input_only`, and `:mode dialogue`, while `:reset` zeroes recurrent tensors without ever modifying model weights.
