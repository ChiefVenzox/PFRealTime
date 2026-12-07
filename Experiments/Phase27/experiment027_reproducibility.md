# Phase 27 reproducibility

## Immutable reference and environment

- Checkpoint: `Checkpoints/phase26_fp32_completion_20261207/latest` (step 294,860; V2-10M; 10,130,329 parameters).
- Source comparison: `Checkpoints/phase26_production_10m/latest` (step 176,382).
- Corpus: `Datasets/corpus_phase26`; manifest SHA-256 `46179f769002b2a995305c1af710934409d58b556f3b59e8b8d86e64caab996b`, record-list SHA-256 `552d1f5628fae0cf40c73105a0af1315379483430fa568b3e8f08ae1bff099e2`.
- Final weight SHA-256 `2b952911f9f0f11890875f4bebc89452ef66d7b4737596b265cd3f863af26ade`; optimizer SHA-256 `3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518`.
- Backup location: `/Users/hakankaba/Desktop/Diğer Projeler/PFRealTime_Backups/2026-12-07_pre_fp32_adamw` (2,018 verified files).
- Apple M5, 10 CPU cores, 24 GB unified memory; Swift 6, MLX-Swift and native Metal scan where applicable.
- Seeds: audit/random 270027; decoding 270029; micro-overfit 270031. The frozen thresholds are in [the protocol](experiment027_protocol.md).

## Commands

Run from the repository root. The commands use Swift and MLX; no Python or external weights are required.

```sh
swift build -c release --product pfphase27audit
./.build/release/pfphase27audit
```

The runner writes JSON/CSV under `Experiments/Phase27/`. It loads checkpoints and corpus read only. It evaluates integrity, baseline, tokenizer, objective, inference, localization, semantics, conditional information, context capacity, activations, parameter allocation, BPB decomposition, and bounded micro-overfit in the order shown by `Experiments/Phase27/Sources/main.swift`. The micro-trained model exists only in memory. Re-running will replace Phase 27 diagnostic outputs, not original checkpoints or backups.

To independently reproduce the four Phase 26 evaluator results, run the existing Phase 26 CLI with the exact byte budgets and paths below. The Phase 27 runner checks these four JSON evaluations against the reported Phase 26 numbers and independently recomputes validation NLL.

```sh
swift build -c release --product pfcli
./.build/release/pfcli eval-phase26-completion --checkpoint-dir Checkpoints/phase26_production_10m/latest --max-test-bytes 24576 --output-file Experiments/Phase27/baseline_source_sample.json
./.build/release/pfcli eval-phase26-completion --checkpoint-dir Checkpoints/phase26_fp32_completion_20261207/latest --max-test-bytes 24576 --output-file Experiments/Phase27/baseline_final_sample.json
./.build/release/pfcli eval-phase26-completion --checkpoint-dir Checkpoints/phase26_production_10m/latest --max-test-bytes 83000000 --output-file Experiments/Phase27/baseline_source_complete.json
./.build/release/pfcli eval-phase26-completion --checkpoint-dir Checkpoints/phase26_fp32_completion_20261207/latest --max-test-bytes 83000000 --output-file Experiments/Phase27/baseline_final_complete.json
```

```sh
swift Experiments/Phase27/ReportPDF.swift \
  Docs/tr/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT.md \
  output/pdf/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT_TR.pdf
swift Experiments/Phase27/ReportPDF.swift \
  Docs/en/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT.md \
  output/pdf/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT_EN.pdf
```

This PDF source formats the Markdown reports with Swift/AppKit/CoreText. The raw JSON/CSV and benchmark prompt/answer pairs are the quantitative source of truth; PDF is a readable copy.

## Interpretation checks

- `experiment027_baseline_reproduction.json` separates the 24,576-byte sample from the complete test-document evaluation. Both source and final checkpoints are recomputed. Per-language diagnostics are small subsets and should not be treated as full-language aggregates.
- `experiment027_semantic_cases.json` freezes all 60 prompts, expected answers, and distractors. `experiment027_semantic_benchmark.json` contains raw generations, scores, source and random controls, context-free/shuffled/contradictory controls, and overlap flags.
- `experiment027_context_capacity.json` contains all 64 counterbalanced conditions, including each prompt, answer ranking, entropy, JSD, and context-free control. CSV has eight distance summaries.
- `experiment027_parameter_efficiency.json` stores per-tensor counts and one-batch gradients, component summaries, and selected matrix participation-ratio proxies with source/random controls. The proxy is not algebraic rank.
- `experiment027_bpb_decomposition.json` and CSV preserve category counts, source/final NLL/BPB, and deltas. The `all` row describes the independent sample, not full test documents.
- `experiment027_inference_localization.json` includes per-position full Metal/sequential/step differences and JSD. A large absolute logit difference with a small JSD must be reported with both scales.
- `experiment027_integrity_manifest.json` records all source/backup hash checks and finite/shape counts. A final re-run is the post-audit integrity check.

The audit does not infer global semantic capability or a causal architectural defect from a single synthetic prompt. It does not implement Phase 28.
