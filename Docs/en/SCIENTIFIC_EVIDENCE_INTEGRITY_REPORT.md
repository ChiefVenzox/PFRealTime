# Scientific Evidence and Experimental Integrity Report

## Executive Summary

Scientific integrity is the core foundational principle of the PFRealTime research project. In Phase 16, a comprehensive audit of historical experimental claims was conducted. This report formally documents the permanent invalidation of historical claims from Phase 14 (specifically samples EN-10 through EN-20), establishes the architectural separation of evaluation data from runtime inference, and details the production deployment of the **Structured Scientific Evidence Framework** located at `Evidence/phase16/`.

---

## 1. Formal Invalidation of Historical Claims (Phase 14: EN-10 to EN-20)

### 1.1 Root Cause & Invalidation Rationale
During historical Phase 14 testing, an architectural anomaly occurred where target reference answers or contextual completion strings were inadvertently accessible within the evaluation loop context. Although intended as comparison baselines, this design compromised the scientific validity of reported generation authenticity for samples EN-10 through EN-20.

### 1.2 Invalidation Verdict
- **Status**: **PERMANENTLY INVALIDATED & REVOKED**
- **Affected Identifiers**: `EN-10`, `EN-11`, `EN-12`, `EN-13`, `EN-14`, `EN-15`, `EN-16`, `EN-17`, `EN-18`, `EN-19`, `EN-20`
- **Corrective Measure**: Complete isolation of the model generation runtime from evaluation metrics, reference targets, and scoring routines.

```
+---------------------------------------------------------------------------------------+
|                              ISOLATED SCIENTIFIC RUNTIME                               |
+------------------------------------+--------------------------------------------------+
|           Inference Loop           |                 Evaluation Engine                 |
|   - Pure Prompt Bytes              |   - Ground Truth Reference Strings (Read-Only)    |
|   - Model State / Weights Only     |   - Levenshtein & Exact-Match Comparators         |
|   - Zero Reference Ingestion       |   - Leakage & Hardcoding Verifiers                |
+------------------------------------+--------------------------------------------------+
                                     |
                                     v
                  [Structured Evidence Record: Evidence/phase16/]
```

---

## 2. Structured Evidence Framework Architecture

To ensure strict empirical reproducibility, Phase 16 implements `EvidenceLogger` and `ExperimentalEvidenceRecord` in `Sources/PFCore/ExperimentalEvidence.swift`.

### 2.1 Mandated Record Fields
Every experimental execution automatically serializes a comprehensive JSON manifest with the following verified attributes:
1. `recordID`: Globally unique UUID.
2. `architectureID`: Canonical identifier from `ArchitectureRegistry.swift`.
3. `verifiedParameterCount`: Introspected count of trainable tensors.
4. `checkpointFingerprint`: SHA-256 hash of parameter weights on disk.
5. `datasetFingerprint`: SHA-256 hash of training/evaluation corpus.
6. `randomSeed`: Explicit PRNG seed for MLX random generators.
7. `supervisedTargetBytes`: Exact count of target bytes computed in cross-entropy loss.
8. `top1ByteAccuracy` & `validationBPC`: Evaluated strictly on untouched test splits.
9. `generationSamples`: Array of `GenerationEvidenceSample` recording exact input prompt bytes, raw generated output bytes, decoding latency, logit entropy, and probability mass.

### 2.2 Automated Scientific Guards
Three independent guard mechanisms are active in the test suite (`GenerationIntegrityTests.swift`):
- **Reference Answer Leakage Detector**: Verifies that generated text strings do not match static reference completions through pre-programmed shortcuts.
- **Hardcoded Output Detector**: Ensures that outputs vary across distinct random seeds and prompts rather than returning cached static responses.
- **Random Fallback Prevention**: Asserts that loss and byte accuracy exceed uniform random baseline expectations ($-\ln(1/256) \approx 5.545$ nats, $\approx 0.39\%$ accuracy).

---

## 3. Phase 16 Empirical Evidence Registry

The primary benchmark record for Phase 16 is permanently recorded on disk:
- **Record UUID**: `2659A47B-CA7B-43C1-8B00-4546403D5659`
- **File**: [Evidence/phase16/2659A47B-CA7B-43C1-8B00-4546403D5659.json](../../Evidence/phase16/2659A47B-CA7B-43C1-8B00-4546403D5659.json)
- **Cumulative Evidence Stream**: [Evidence/phase16/experiments_evidence.jsonl](../../Evidence/phase16/experiments_evidence.jsonl)
- **Dataset Hash**: `2f8c47d912613ba2287fd1722eb496c1ad03a5c3339757af1c209e0a4bc16bee`
- **Zero Leakage Status**: `isReferenceAnswerLeakageDetected: false`
- **Zero Hardcoding Status**: `isHardcodedOutputDetected: false`

---

## 4. Policy for Future Phases

1. Any benchmark claim lacking a corresponding JSON record in `Evidence/` is considered invalid.
2. Training loss curves must report exact processed byte counts rather than abstract iteration indices.
3. Language generation outputs must be presented as raw decoded UTF-8 bytes without human post-editing or curation.
