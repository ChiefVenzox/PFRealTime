# Phase 26 — Genuine Dialogue Corpus Acquisition & Response-Masked Supervision

## 1. Overcoming Phase 25's Dialogue Bottleneck (`8,177 B -> 9,509,712 B`)
In Phase 25, physical unique dialogue totaled only `8,177` bytes (`0.26%` of corpus). Phase 26 expanded genuine deduplicated conversational data by **`1,162.98x`** to **`9,509,712` unique cleaned bytes (`9.07 MB` / `9,286.8 KB`)**, surpassing both the `500 KB` Initial Milestone and the `2 MB` Intermediate Milestone (approaching the `10 MB` preferred target).

### Explicit Provenance Separation
Per Section 9, `Phase26DialogueOrigin` strictly separates naturally occurring human conversations from manually constructed experimental seeds:
- **`natural_human_crowdsourced_apache2` (`OpenAssistant/oasst1`, Apache-2.0)**: **`9,499,556` unique bytes** across `5,354` multi-turn human conversation threads (strictly filtered to `synthetic == false` and `deleted == false`, zero LLM-generated turns).
- **`manual_experimental_seed` (`PFRealTime` bilingual seeds, Apache-2.0 / CC0)**: **`10,156` unique bytes** (`1,979 B` new Phase 26 seeds + `8,177 B` inherited Phase 25 seeds).

## 2. Control Symbols & Response-Only Loss Masking
`PFPhase26CorpusScheduler.encodeDocTokens` maps multi-turn conversations into PFRealTime's native 264-symbol vocabulary with consistent training and `pfcli chat --mode dialogue` inference semantics:
- `<DOC_RESET> = 258` (`lossMask = 0.0`): Resets recurrent bands and matrix memory at thread start.
- `<SYSTEM_CONTEXT> = 263` + `"LANG=EN\n"` / `"LANG=TR\n"` (`lossMask = 0.0`): Conditions language state.
- `<USER_TURN> = 261` + UTF-8 user prompt (`lossMask = 0.0`): Updates recurrent state without penalizing user prompt bytes.
- `<ASSISTANT_TURN> = 262` (`lossMask = 0.0`) followed by UTF-8 assistant response + `<EOS> = 257` (`lossMask = 1.0`): Concentrates 100% of dialogue gradient updates onto assistant responses and turn termination.

## 3. Experimental Findings & Remaining Limitations
- Stage D response-masked conversational consolidation (`+720` steps, `+1,410,121` supervised bytes) improved combined validation NLL from `2.0522` to **`1.9878`** (`2.868` BPB).
- However, on the 24 mandatory prompts (`maxBytes = 140`), `<EOS>` (`257`) termination occurred in `0/24` open-ended completions within the 140-byte window because most `oasst1` assistant answers exceed 140 bytes (`400–1,200` bytes), and coherent conversational answers have **not** yet emerged after `12.65` minutes of total automated GPU training.

Classification: **Validated** for genuine Apache-2.0 dialogue acquisition (`9.07 MB`) and response-masked supervision; **Partially validated / Experimental** for conversational response quality.
