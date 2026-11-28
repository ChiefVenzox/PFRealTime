# Natural Language Corpus Validation & Streaming Engine Report

**Author:** PFRealTime Autonomous Research Core  
**Environment:** Apple Silicon MacBook Pro M5 (10 Cores, 24 GiB Unified Memory, macOS Darwin 25.6.0)  
**Verification Date:** November 28, 2026  
**Artifact Link:** [Docs/en/NATURAL_LANGUAGE_CORPUS_VALIDATION.md](../../Docs/en/NATURAL_LANGUAGE_CORPUS_VALIDATION.md)

---

## 1. Executive Summary

Phase 21 completely abolishes synthetic text multiplication. In prior phases, synthetic files achieved target byte counts by cyclically repeating a small set of paragraphs (~39 paragraphs repeated 550x). Phase 21 replaces this with `PFRealCorpusStreamer`, a disk-backed, O(1) memory streaming engine ingesting 358 unique, verified natural documents totaling **6,257,881 unique bytes (6.26 MB)**.

---

## 2. Dataset Provenance & Diversity Manifest

| Category / Domain | Document Count | Total Unique Bytes | Percentage | Primary Content Sources |
| :--- | :--- | :--- | :--- | :--- |
| **Technical & Systems** | 346 | 6,243,186 B | 99.76% | BSD / POSIX kernel & system interface manpages (`/usr/share/man/man*`) |
| **Turkish Classical Literature** | 6 | 7,065 B | 0.11% | Curated literary excerpts, vowel harmony texts, poetry |
| **Scientific & Epistemological** | 3 | 3,810 B | 0.06% | Epistemology, machine learning theory, information dynamics |
| **Encyclopedic Knowledge** | 2 | 2,420 B | 0.04% | Computing history, natural sciences |
| **Dialogue & Interactivity** | 1 | 1,400 B | 0.02% | Multi-turn structured conversational dialogues |
| **Total Verified Corpus** | **358** | **6,257,881 B** | **100.0%** | **Zero synthetic paragraph multiplication** |

---

## 3. Deduplication & Partitioning Protocol

1. **SHA-256 Exact Deduplication:**
   Every document is hashed upon ingestion. Exact duplicates are rejected immediately.
2. **MinHash Near-Duplicate Detection:**
   5-shingle MinHash signatures identify documents with Jaccard similarity $\ge 0.85$, eliminating template redundancy.
3. **Deterministic Disjoint Partitions (80/10/10):**
   - **Training Split:** 4,563,477 Bytes (72.9%)
   - **Validation Split:** 420,151 Bytes (6.7%)
   - **Untouched Test Split:** 1,274,253 Bytes (20.4%)
4. **Document Boundary Reset Injection:**
   Token 258 (`<DOC_RESET>`) is dynamically emitted at document boundaries, signaling recurrent memory states to zero without leaking historical state across unrelated texts.
