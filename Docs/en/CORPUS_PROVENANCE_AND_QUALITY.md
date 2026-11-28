# Natural Corpus Provenance, Quality Filtration, and Split Integrity

## Executive Summary

Neural foundation models derive their generalization and representational capability directly from the quality and provenance of their pretraining corpora. In Phase 16, PFRealTime deployed a dedicated Swift-native corpus pipeline (`Sources/PFTraining/CorpusPipeline.swift`) capable of document provenance tracking, multi-stage deduplication, clean target separation, and deterministic cryptographic splitting. This report details the provenance manifest (`Datasets/manifest_phase16.json`) and data hygiene standards governing Phase 16 pretraining.

---

## 1. Provenance Schema and Ingestion Protocol

Every text segment incorporated into the foundation corpus is represented as a `ProvenanceCorpusDocument` containing full provenance metadata:

```swift
public struct ProvenanceCorpusDocument: Codable {
    public let id: UUID
    public let sourceTitle: String
    public let sourceURL: String
    public let language: String     // e.g. "tr" or "en"
    public let domain: String       // e.g. "science", "physics", "mathematics"
    public let contentText: String
    public let sha256Fingerprint: String
}
```

By binding every byte sequence to an immutable origin URL and domain category, the training process avoids synthetic hallucinations and maintains full legal and scientific traceability.

---

## 2. Multi-Stage Quality Filtration Pipeline

Raw text streams pass through three automated validation stages before being admitted into the pretraining corpus:

```
[Raw Document Stream]
         |
         v
+-----------------------------------------------------------+
| Stage 1: Structural & Encoding Verification               |
|   - Strict UTF-8 validation                               |
|   - Byte length bounds (32 <= Length <= 10,000,000 bytes) |
|   - ASCII / UTF-8 control character stripping            |
+-----------------------------------------------------------+
         |
         v
+-----------------------------------------------------------+
| Stage 2: Cryptographic Exact Deduplication                |
|   - SHA-256 hash calculation on body content              |
|   - Exact duplicates rejected via hash set lookup         |
+-----------------------------------------------------------+
         |
         v
+-----------------------------------------------------------+
| Stage 3: Shingle-Based Near-Duplicate Detection           |
|   - 5-gram token shingling                                |
|   - Jaccard similarity evaluation: J(A, B) >= 0.85        |
|   - High-overlap documents filtered out                   |
+-----------------------------------------------------------+
         |
         v
[Clean Verified Foundation Corpus]
```

---

## 3. Clean Target Separation

A persistent flaw in legacy language modeling workflows is the accidental inclusion of metadata (such as `<doc id="123">`, `Source: Wikipedia`, or markdown formatting tags) into cross-entropy prediction targets. 

In `CorpusPipeline`, metadata strings are used exclusively for auditing and sharding. The exported pure training bytes consist strictly of natural language sentences. As verified by `Phase16PretrainingTests.swift`, **zero metadata tokens contaminate the training targets**.

---

## 4. Cryptographic Splitting and Manifest Audit

The curated corpus is deterministically partitioned by byte indices into three strictly non-overlapping subsets:
- **Training Split (90%)**: Used exclusively for stochastic gradient descent and TBPTT optimization.
- **Validation Split (5%)**: Evaluated during training for learning rate adjustment and early stopping.
- **Test Split (5%)**: Sealed and evaluated only at benchmark milestones.

### Manifest Specifications (`Datasets/manifest_phase16.json`):
- **Manifest ID**: `FB8C2E19-577F-4FE6-AD11-0055727ED93C`
- **Total Corpus Size**: 1,048,732 bytes (~1.00 MB)
- **Dataset SHA-256**: `2f8c47d912613ba2287fd1722eb496c1ad03a5c3339757af1c209e0a4bc16bee`
- **Unique Byte Tokens**: 91 / 256 vocabulary elements
- **Train Range**: `0 ..< 943858` bytes (943,858 bytes)
- **Validation Range**: `943858 ..< 996295` bytes (52,437 bytes)
- **Test Range**: `996295 ..< 1048732` bytes (52,437 bytes)
- **Verified Link**: [Datasets/manifest_phase16.json](../../Datasets/manifest_phase16.json)
