# Native Dialogue Learning Preparation

## 1. Consistent 264-Symbol Control Semantics

Implemented in [`PFDialogueLearningPipeline.swift`](../../Sources/PFTraining/PFDialogueLearningPipeline.swift), structured multi-turn English and Turkish conversations are encoded directly in PFRealTime's native 264-symbol vocabulary without external tokenizers or scripted greeting tables:

- `256`: `<PAD>`
- `257`: `<EOS>` — End-of-turn stop token emitted and detected in `:mode dialogue`
- `258`: `<DOC_RESET>` — Conversation boundary state reset
- `260`: `<GENERATE>` — Prompt-to-assistant transition marker
- `261`: `<USER_TURN>` — Speaker conditioning marker for user statements
- `262`: `<ASSISTANT_TURN>` — Speaker conditioning marker for assistant replies
- `263`: `<SYSTEM_CONTEXT>` — Optional context prefix

## 2. Response-Target Loss Masking & Scientific Status

- `encodeConversation` constructs aligned `responseLossMask` tensors (`weight = 1.0` on assistant tokens + `<EOS>`, configurable `0.15` on user prompt tokens), supported natively by `lossOpaque(tokens:lossMask:...)` in both V1 and V2-10M.
- `verifyControlSymbolConsistency()` confirms exact prefix equivalence between training turn encoding and live `pfcli chat --mode dialogue` prompt framing (`Phase25ComprehensiveTests.testDialogueControlTokenConsistency` PASSED).
- **Honest Status**: Dialogue infrastructure and bilingual multi-turn curriculum packs are **Validated**, while genuine conversational understanding remains **Experimental / Premature** at ~5.5 MB total exposure (zero hardcoded responses were injected).
