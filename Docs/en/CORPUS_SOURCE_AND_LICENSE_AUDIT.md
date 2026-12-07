# Phase 26 — Corpus Source and License Audit

## 1. Legal Verification Policy
Every source in `Datasets/corpus_phase26/` (`source_registry_phase26.json` and `license_registry_phase26.json`) was audited individually for license compatibility, attribution obligations, robot rate-limiting policies, and redistribution boundaries. Zero LLM-generated datasets, private conversations, or unlicensed scrapes were ingested.

## 2. Source-Level Provenance Table

| Source ID | Source Name | License | Status | Docs | Clean Unique Bytes | Notes & Restrictions |
|---|---|---|---|---:|---:|---|
| `turkish_wikipedia_cc_by_sa` | Turkish Wikipedia (`20231101.tr` & MediaWiki) | `CC-BY-SA-4.0` | Acquired | `3,850` | `24,728,001 B` | ShareAlike if redistributed; kept local outside Apache-2.0 Git tree |
| `english_wikipedia_cc_by_sa` | English Wikipedia (`20231101.en` & MediaWiki) | `CC-BY-SA-4.0` | Acquired | `791` | `19,100,357 B` | ShareAlike if redistributed; kept local outside Apache-2.0 Git tree |
| `openassistant_oasst1` | OpenAssistant Conversations (`oasst1`) | `Apache-2.0` | Acquired | `5,354` | `9,499,556 B` | Strictly filtered to `synthetic == false` and `deleted == false` human threads |
| `phase25_cleaned_foundation` | Phase 25 Cleaned Bilingual Foundation | `CC-BY-SA-4.0 / CC0 / BSD` | Acquired | `269` | `3,105,896 B` | Strict partition inheritance (`train`/`val`/`test`) enforced |
| `wikisource_wikibooks_open` | EN/TR Wikisource & Wikibooks | `Public Domain / CC-BY-SA-4.0` | Acquired | `9` | `42,800 B` | Public-domain Turkish literature (`Nutuk`, `Yunus Emre`, etc.) & math textbooks |
| `pfrealtime_manual_dialogue_seeds` | PFRealTime Manual Experimental Dialogues | `Apache-2.0 / CC0-1.0` | Acquired | `4` | `1,979 B` | Tagged `dialogueOrigin = manual_experimental_seed` |
| `pfrealtime_disjoint_contextual_curriculum` | Disjoint Contextual Curriculum | `Apache-2.0 / CC0-1.0` | Acquired | `3` | `1,005 B` | Zero key/value/digit overlap with held-out 10-task test suite |
| `project_gutenberg_pd` | Project Gutenberg Ebooks | `Public Domain` | Skipped (`HTTP 503`) | `0` | `0 B` | Automated probe returned `HTTP 503 Retry-After`; skipped respectfully per Section 6 |

## 3. License Byte Distribution (`56,479,594` Total Unique Bytes)
- **`CC-BY-SA-4.0` (Wikimedia / Wikipedia)**: `45,982,583 B` (`81.41%`)
- **`Apache-2.0` (OpenAssistant `oasst1` + PFRealTime)**: `9,502,540 B` (`16.82%`)
- **`BSD / POSIX / Public Domain / CC0-1.0`**: `994,471 B` (`1.76%`)

All document records retain `rawSHA256`, `cleanedSHA256`, `sourceURL`, `originalDocIdentifier`, `license`, and `attribution`. Outcome classification: **Validated**.
