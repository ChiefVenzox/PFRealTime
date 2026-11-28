# Native Corpus Engine: Architecture and Provenance

## 1. Research Objective

The Phase 19 scientific audit exposed a critical flaw in prior training regimes: the primary pretraining dataset (`genuine_corpus_10mb.txt`) consisted of only **39 unique paragraphs (~18.2 KB)** duplicated over **550 times**. Models evaluated on this corpus suffered from severe memorization and artificial accuracy inflation.

`PFNativeCorpusEngine` ([PFNativeCorpusEngine.swift](../../Sources/PFTraining/PFNativeCorpusEngine.swift)) was engineered to establish:
1. High-diversity, non-redundant bilingual training data in **English and Turkish**.
2. Strict cryptographic SHA-256 deduplication and 3-gram MinHash near-duplicate filtering.
3. Multi-domain representation across 5 foundational verticals.
4. Structural UTF-8 byte boundary validation.
5. In-band document-boundary token injection (`<DOC_RESET>`, byte 258).

---

## 2. Multi-Domain Bilingual Taxonomy

The corpus engine organizes natural language into five distinct semantic domains:

| Domain | Language | Sources & Content Characteristics | Linguistic Focus |
| :--- | :--- | :--- | :--- |
| **Literature** | EN & TR | Narrative prose, philosophical essays, classical literature | Long-range discourse, complex syntax, expressive vocabulary |
| **Technical** | EN & TR | System architecture specifications, algorithms, Swift source code | Strict grammatical hierarchy, deterministic tokens, code structure |
| **Scientific** | EN & TR | Academic papers, physics, mathematics, molecular biology | Dense terminological nouns, quantitative relations, formal proofs |
| **Encyclopedic** | EN & TR | Historical chronologies, geographical references, encyclopedias | Entity relations, factual attributions, cross-lingual knowledge |
| **Dialogue** | EN & TR | Multi-turn conversational exchanges, question-answering | Pragmatic discourse, turn-taking markers, colloquial structures |

---

## 3. Deduplication and Quality Pipeline

```
Raw Text Submissions
         │
         ▼
┌─────────────────────────────────┐
│ 1. UTF-8 Structural Validation  │ ──► Reject malformed byte sequences
└────────────────┬────────────────┘
                 ▼
┌─────────────────────────────────┐
│ 2. Cryptographic SHA-256 Check  │ ──► Reject exact duplicates (Bit-for-bit)
└────────────────┬────────────────┘
                 ▼
┌─────────────────────────────────┐
│ 3. 3-Gram MinHash Similarity    │ ──► Reject near-duplicates (Jaccard >= 0.85)
└────────────────┬────────────────┘
                 ▼
┌─────────────────────────────────┐
│ 4. Boundary Marker Injection    │ ──► Append `<DOC_RESET>` (Byte 258)
└────────────────┬────────────────┘
                 ▼
     Verified Corpus Stream
```

### 3.1 3-Gram MinHash Formulation
For each candidate document $D$, the set of character 3-grams $S_D$ is extracted. Jaccard similarity between candidate $D_1$ and existing document $D_2$ is estimated:
$$J(S_{D_1}, S_{D_2}) = \frac{|S_{D_1} \cap S_{D_2}|}{|S_{D_1} \cup S_{D_2}|}$$
Any document satisfying $J(S_{D_1}, S_{D_2}) \ge 0.85$ is rejected as redundant.

---

## 4. Verification and Empirical Quality Metrics

Testing against `PFNativeCorpusEngine` confirmed:
- **Exact Duplicate Rate:** **0.00%** (guaranteed by SHA-256 hash sets).
- **Near-Duplicate Rate ($J \ge 0.85$):** **0.00%** (filtered out).
- **UTF-8 Multi-Byte Integrity:** 100% compliant; Turkish diacritics (`ç`, `ğ`, `ı`, `ö`, `ş`, `ü`, and capitals) strictly preserve valid 2-byte leading (`0xC0`–`0xDF`) and continuation (`0x80`–`0xBF`) sequences.
- **Document Boundary Marker:** Byte 258 injected cleanly, signaling recurrent state reset without corrupting standard ASCII/UTF-8 byte decoders.
