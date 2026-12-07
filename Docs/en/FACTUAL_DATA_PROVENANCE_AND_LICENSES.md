# Factual Data Provenance & Licensing Audit

**Registry Source:** `Datasets/knowledge_phase28/manifest_knowledge_phase28.json` (`sourceAudits` & `bytesByLicense`)  
**Policy Compliance:** Zero external LLM-generated answers (`synthetic=false` enforced); zero unlicensed scraping; full attribution preserved per record.

---

## 1. Source-by-Source Provenance & License Table

| Source ID | Source Name & Origin | Category | License | Attribution Requirement | Accepted Items | EN Bytes | TR Bytes | Total Unique Bytes |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `wikidata_cc0_structured` | Wikidata Structured Knowledge Graph (`query.wikidata.org`) | `3_derived_qa` | `CC0-1.0` | Public Domain Dedication (Wikidata Contributors) | `4,235` | `302,910` | `179,819` | `482,729` |
| `stanford_squad_v2_cc_by_sa` | Stanford SQuAD v2.0 (`rajpurkar.github.io`, answerable human Qs + verified Wikipedia sentence spans) | `3_derived_qa` | `CC-BY-SA-4.0` | Rajpurkar et al. & Wikipedia Contributors (`CC-BY-SA-4.0`) | `24,873` | `5,000,899` | `0` | `5,000,899` |
| `turkish_wikipedia_cc_by_sa_derived_qa` | Turkish Wikipedia Deterministic Definitional & Subsection QA (`tr.wikipedia.org`) | `3_derived_qa` | `CC-BY-SA-4.0` | Wikipedia Contributors (`tr.wikipedia.org`, `CC-BY-SA-4.0`) | `21,360` | `0` | `5,100,690` | `5,100,690` |
| `phase25_cleaned_foundation_derived_qa` | Verified Phase 25 Bilingual Encyclopedic & Technical Foundation (`corpus_phase25`) | `3_derived_qa` | `CC-BY-SA-4.0` | Wikimedia & BSD/POSIX Documentation Contributors | `4,487` | `494,873` | `519,131` | `1,014,004` |
| `pfrealtime_disjoint_contextual_curriculum_derived_qa` | Disjoint Contextual Reference Doc | `3_derived_qa` | `CC-BY-SA-4.0` | PFRealTime Project | `1` | `0` | `147` | `147` |
| `pf28_verified_reference_anchors` | Controlled Reference Anchor Triples (`Partition 1/2` train seeds) | `4_manual_exp` | `CC0-1.0` | Wikidata / PFRealTime Project (`CC0-1.0`) | `52` | `2,156` | `2,163` | `4,319` |
| `pf28_controlled_math_rel` | Deterministic Arithmetic & Metric Unit Conversions | `5_math_rel` | `CC0-1.0` | PFRealTime Project (`Apache-2.0 / CC0-1.0`) | `1,069` | `30,418` | `33,898` | `64,316` |
| `openassistant_oasst1_oasst2_concise_dialogue28` | OpenAssistant Human Multi-Turn Trees (`oasst1 + oasst2`, `synthetic=false`) | `2_human_dialogue` | `Apache-2.0` | Köpf et al. (2023), LAION / OpenAssistant (`Apache-2.0`) | `2,350` | `585,811` | `40,292` | `626,103` |

---

## 2. Aggregate License Byte Accounting

- **`CC-BY-SA-4.0`**: **`11,115,740 B`** (`90.42%` of newly curated Q&A + dialogue bytes; stored locally under `Datasets/knowledge_phase28/` with per-record URL and attribution metadata, separated from Apache-2.0 Swift source code).
- **`Apache-2.0`**: **`626,103 B`** (`5.09%`, human-authored OpenAssistant `oasst1 + oasst2` trees in `Datasets/dialogue_phase28/`).
- **`CC0-1.0`**: **`551,364 B`** (`4.49%`, Wikidata structured triples, reference anchors, and deterministic math/unit curricula).
