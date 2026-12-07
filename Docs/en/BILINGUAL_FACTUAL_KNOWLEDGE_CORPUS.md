# Large-Scale Bilingual Factual Knowledge Corpus (`Datasets/knowledge_phase28/`)

**Manifest Path:** `Datasets/knowledge_phase28/manifest_knowledge_phase28.json`  
**Manifest SHA-256:** `4a2a7058a09b66995bcabb0dbc458b4a6939bb2515bf0fd14e3ca40e3f969823`  
**Implementation:** `PFPhase28FactualKnowledgeCorpusEngine` (`Sources/PFTraining/PFPhase28FactualKnowledgeCorpusEngine.swift`)

---

## 1. Achieved Corpus Volumes vs Section 10 Targets

All factual Q&A pairs were verified, sanitized, deduplicated (`SHA-256` exact + `2x32-bit` 14-byte shingle MinHash near-duplicate filtering), contradiction-checked, and written into `O(1)`-streaming `4 MiB` binary shards (`qa_shard_0000.bin`..`qa_shard_0002.bin`):

| Metric | Research Target (`Section 10`) | Actual Verified Volume | Status |
| :--- | :---: | :---: | :---: |
| Unique English Factual Q&A | `>= 5.0 MB` (`5,242,880 B` MiB) | **`5,831,256 B` (`5.56 MiB` / `5.83 MB`)** | **Validated (`true`)** |
| Unique Turkish Factual Q&A | `>= 5.0 MB` (`5,242,880 B` MiB) | **`5,835,848 B` (`5.57 MiB` / `5.84 MB`)** | **Validated (`true`)** |
| Combined Unique Factual Q&A | `>= 10.0 MB` (`10,485,760 B` MiB) | **`11,667,104 B` (`11.13 MiB` / `11.67 MB`)** | **Validated (`true`)** |
| Total Accepted Unique Q&A Pairs | — | **`56,077` pairs** | Validated |
| Curated Concise Human Dialogue (`dialogue_phase28`) | Legally available concise EN + TR | **`2,350` trees (`626,103 B`: `585,811 B` EN / `40,292 B` TR)** | Validated |

---

## 2. Explicit 5-Category Data Separation (`Section 9`)

Deterministically derived Q&A pairs are strictly tagged `isDerivedData = true` (`Category 3`) and are **never** conflated with natural human-authored dialogue (`Category 2`):

| Data Category | Unique UTF-8 Bytes | Description |
| :--- | :---: | :--- |
| `1_natural_prose` | `46,969,882 B` (`44.79 MiB`) | Retained verified bilingual Wikipedia / Wikibooks / Wikisource prose (`Datasets/corpus_phase26/`) |
| `2_natural_human_dialogue` | `626,103 B` (`0.60 MiB`) | Concise human-authored `oasst1 + oasst2` multi-turn trees (`synthetic=false`, `Datasets/dialogue_phase28/`) |
| `3_deterministically_derived_factual_qa` | `11,598,469 B` (`11.06 MiB`) | Deterministic Q&A derived from Wikidata `CC0-1.0`, SQuAD v2.0 + Wikipedia sentence spans, and EN/TR Wikipedia prose (`isDerivedData = true`) |
| `4_manual_experimental_example` | `4,319 B` (`52` items) | Controlled Partition-1/2 anchor reference triples (`forced .train`, disjoint wording from frozen eval) |
| `5_controlled_mathematical_relational` | `64,316 B` (`1,069` items) | Deterministic arithmetic (`+`, `*`) and metric unit conversions (`CC0-1.0`, disjoint from Partition-3 eval) |

---

## 3. Domain Distribution & Native Quality-Control Rejections

### Domain Byte Breakdown (`knowledge_phase28`)
- **Definitions & Conceptual Explanations**: `6,142,316 B` (`52.65%`)
- **Biology**: `2,116,949 B` (`18.14%`)
- **Geography**: `1,212,256 B` (`10.39%`)
- **History**: `927,233 B` (`7.95%`)
- **Science (Physics/Chemistry)**: `414,487 B` (`3.55%`)
- **Programming**: `313,479 B` (`2.69%`)
- **Mathematics**: `308,054 B` (`2.64%`)
- **Technology**: `232,330 B` (`1.99%`)

### Native Swift Quality & Leakage Filtering Audit
- **Exact SHA-256 Duplicates Rejected**: `193`
- **14-Byte Shingle 2x32-Bit MinHash Near-Duplicates Rejected**: `4,024`
- **Single-Valued Entity-Relation Contradictions Rejected**: `57`
- **Time-Volatile Statements Rejected**: `2`
- **PII-Containing Entries Rejected/Redacted**: `12`
- **Evaluation Leakage-Guarded Rejections**: `681`
- **Post-Hoc Train-to-Eval Prompt Overlap (`zeroEvalPromptLeakageVerified`)**: **`0` (`true`)**
- **Post-Hoc Withheld Closed-Book Entity Overlap (`zeroWithheldFactLeakageVerified`)**: **`0` (`true`)**
