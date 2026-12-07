# Phase 26 — Corpus Intelligence and Quality Control

## 1. Deterministic Cleaning & Mathematical Filtering
`PFCorpusQualityController` (`Sources/PFTraining/PFLargeScaleCorpusAcquisitionEngine.swift`) executes deterministic preprocessing and multi-metric statistical quality scoring while preserving raw documents separately in `Datasets/corpus_phase26/raw/`.

### Artifacts Stripped Deterministically
- `roff` / `troff` / `pod2man` font and macro escapes (`\fB`, `\fP`, `\*(`, `\(bu`, `.TH`, `.IX`).
- HTML/XML tags, `<script>`/`<style>` blocks, MediaWiki `{{...}}` templates, `[[Category:...]]` / `[[Kategori:...]]` links, and trailing reference/external-link sections.
- Project Gutenberg header/footer legal boilerplate markers and repeated Markdown separator runs (`[-=_#*]{4,}`).
- Consecutive duplicate lines (`>= 3` identical lines collapsed) while preserving mathematical notation (`det(M - xI) = 0`), valid source code, and multi-byte Turkish characters (`ğ, ü, ş, ı, ö, ç, İ`).

## 2. Mathematical Quality Metrics & Thresholds
1. **Byte & Character Shannon Entropy**: $H_{\text{byte}} = -\sum_{b=0}^{255} p(b)\log_2 p(b) \in [3.10, 6.40]$ bits/byte.
2. **Word 4-Gram & 8-Gram Repetition Ratios**: Rejects degenerative repetition (`rep8 > 0.55` or `rep4 > 0.72`).
3. **Native `COMPRESSION_ZLIB` Ratio**: Evaluates compressibility on up to `16 KB` per document (`[0.10, 0.92]`).
4. **Word-Boundary & Control-Byte Hygiene**: Rejects UTF-8 replacement corruption (`\u{FFFD}`), null bytes, non-linguistic control ratios `> 2%`, and broken spacing (`< 5%` or `> 36%`).
5. **Deduplication**: Exact `SHA-256` hash rejection plus an **8-function banded 64-bit MinHash LSH** signature (`k = 8` independent 64-bit hash seeds over 8-byte shingles, eliminating single-shingle false collisions).

## 3. Measured Quality-Control & Deduplication Audit (`quality_report_phase26.json`)

| Metric | Measured Value |
|---|---:|
| Total candidate documents inspected | `10,411` |
| Accepted unique clean documents | `10,280` |
| Total `roff` / HTML / Wiki / Markdown macros stripped | `3,275` |
| Rejected: too short (`< 160` UTF-8 bytes) | `64` |
| Rejected: MinHash LSH near-duplicates | `56` |
| Rejected: formatting / broken boundaries | `7` |
| Rejected: invalid UTF-8 or corrupt bytes | `2` |
| Rejected: abnormal entropy / `zlib` ratio | `2` |
| Mean cleaned byte Shannon entropy | `4.6708 bits/byte` |
| Mean cleaned character Shannon entropy | `4.6147 bits/char` |
| Mean `zlib` compression ratio | `0.4870` |
| Mean composite quality score | `0.9635` |

Across all `24` mandatory evaluation prompts (`144` generated sequences), `roff`/HTML formatting contamination remained **`0` (`0.0%`)**. Classification: **Validated**.
