# Concise Bilingual Dialogue Consolidation & 220-Question Evaluation (`Sections 12, 19, 22`)

**Dataset Directory:** `Datasets/dialogue_phase28/conversations_phase28.json`  
**Evaluation Engine:** `PFPhase28BenchmarksAndReasoningEngine` (`Sources/PFTraining/PFPhase28BenchmarksAndReasoning.swift`)

---

## 1. Concise Human-Authored Dialogue Corpus Audit (`Section 12`)

`Datasets/dialogue_phase28/` curates strictly complete, non-truncated human-authored turns (`synthetic = false`) using native 264-symbol control tokens (`256 <PAD>`, `257 <EOS>`, `258 <DOC_RESET>`, `260 <GENERATE>`, `261 <USER_TURN>`, `262 <ASSISTANT_TURN>`, `263 <SYSTEM_CONTEXT>`):
- **Total Verified Human Trees**: **`2,350`** (`2,200` English / `150` Turkish; note that OpenAssistant `oasst1 + oasst2` contains very few concise Turkish human trees, which is precisely why `Datasets/knowledge_phase28/` expanded Turkish factual Q&A to `5.57 MiB`!).
- **Separate Byte Accounting**: **`421,244 B` supervised assistant response bytes** vs **`204,859 B` user-context bytes** (`626,103 B` total unique UTF-8 bytes).
- **Concise Response-Length Distribution**: Min `10 B`, Median (`P50`) **`143 B`**, `P90` **`268 B`**, Max **`358 B`** (`100.0% <= 360 B`).
- **Complete Turn & Shifted Loss-Mask Verification**: **`100.0%` `<EOS=257>`-terminated turns** (`0.0%` mid-turn truncation), `shiftedLossMaskVerified = true`.

---

## 2. 220-Question Held-Out Bilingual Evaluation Suite (`110 EN + 110 TR`, `Section 19`)

Includes `104` held-out conversational/factual/explanation questions, `96` unseen paraphrase/combination/context-entity items, and `20` unsupported/imaginary entity probes (`ZETA-901..910` on Pluto) to measure unsupported factual fabrication:

| Model | EN / TR Questions | Response NLL (Overall / EN / TR) | Length-Controlled Rank-1 | Accepted Equivalent Acc | Exact Match Acc | Language Consistency | `<EOS>` Termination | 4-Gram Repetition | Unsupported Claim Rate on Unknowns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phase 26 V2 (Step 176,382)` | `110 / 110` | `1.8086` (`1.8011 / 1.8161`) | **`67.73%`** | `0.00%` | `0.00%` | `98.64%` | `0.00%` | `38.92%` | `100.0%` |
| **`Phase 28 V3-10M-Delta`** | `110 / 110` | **`1.6905` (`1.6761 / 1.7050`)** | `63.18%` | **`1.36%`** | `0.00%` | **`99.09%`** | **`17.73%`** | `42.25%` | `100.0%` |

---

## 3. Mandatory Unedited Real Generation Samples (`Section 22`)

All raw byte arrays (`greedyRawBytes` and `temp065RawBytes`) are preserved unedited in `Evidence/phase28/PHASE_28_MASTER_EVIDENCE.json` (`state reset = nil` before every independent prompt, `seed = 2822`):

### Selected English Outputs (`Phase28_V3_10M_Delta_Candidate` vs `Phase26_V2`)
- **Prompt**: `"Hello, how are you?"`
  - `V2 (T=0.65)`: `"Here are some looking to form of the designated with a robot consisting of the interstellible structure and evolved for my of the term with a benefit as member. This has been discovered to be "` (`EOS=false`)
  - `V3-Delta (T=0.0)`: `"The concentration of the construction of the construction of the construction of the construction of the contest of the content of the content of the content of the content of the content of t"` (`EOS=false`)
  - `V3-Delta (T=0.65)`: `"Construction of the constant is a full family of the lows of a the assingly of models of something the story as the interferst to the should be used for describe to evolutionary places of mark"` (`EOS=false`)
- **Prompt**: `"Context: Vault_12 stores quartz, while Vault_42 stores garnet. What does Vault_12 store?"` (Frozen Unseen)
  - `V3-Delta (T=0.65)`: `"While the princity of the decitive and everything mathematical relatives to a class in the relation of the concention of persination of the predecal body."` (`EOS=true`)

### Selected Turkish Outputs (`Phase28_V3_10M_Delta_Candidate` vs `Phase26_V2`)
- **Prompt**: `"Merhaba, nasılsın?"`
  - `V2 (T=0.0)`: `"Derin veya kaybolma ve yardımcı olabilir. Bu alanlarda bir yapı veya bir alanın arasında bir yapı olarak bilinen bir değişikliği göstermektedir..."` (`EOS=false`)
  - `V3-Delta (T=0.0)`: `"Taşıyan bir yaşarı bulunmamaktadır."` (`EOS=true`)
- **Prompt**: `"Yapay zeka nedir?"`
  - `V3-Delta (T=0.65)`: `"Örneğin sadeceyle bir tanıma gerekirdir."` (`EOS=true`)
- **Prompt**: `"Türkiye'nin başkenti neresidir?"`
  - `V3-Delta (T=0.0)`: `"Taşıyan bir yaşarı olan bir kadar bulunmamaktadır."` (`EOS=true`)
  - `V3-Delta (T=0.65)`: `"Astronomi olarak güzelir."` (`EOS=true`)
- **Prompt**: `"İnsanlar nasıl öğrenir?"`
  - `V3-Delta (T=0.0)`: `"Temel önerilmez. Ayrıca bir kısmı yazılır."` (`EOS=true`)

**Honest Negative Assessment**: `V3-10M-Delta` acquires clean `<EOS=257>` sentence-boundary stopping on concise Turkish responses (`5 / 10` prompts at `T=0.65` and `3 / 10` at `T=0.0` vs `0 / 10` in `Phase 26 V2`) and maintains `99.09%` language consistency, but after only `0.56 MB` of Phase 28 training exposure it still produces semantically incorrect open-domain answers (`"Astronomi olarak güzelir."` for Turkey's capital), exhibits greedy English phrase loops, and fabricates answers on unknown entities (`100.0%`).
