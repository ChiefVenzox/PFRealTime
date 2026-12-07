# Phase 26 — Bilingual Corpus Expansion & Balanced Scheduling

## 1. Physical Corpus Expansion (`3.11 MB -> 53.86 MB`)
Phase 26 expanded PFRealTime's unique cleaned bilingual corpus by **`18.13x`** (`3,114,547` bytes -> `56,479,594` bytes across `10,280` unique documents) while preserving a near-50/50 bilingual balance:
- **English Unique Cleaned Bytes**: `30,032,206 B` (`28.64 MB`, **`53.17%`**)
- **Turkish Unique Cleaned Bytes**: `26,447,388 B` (`25.22 MB`, **`46.83%`**)

## 2. Physical vs. Effective Supervised Domain Distribution
`PFPhase26CorpusScheduler` (`Sources/PFTraining/PFLanguageConditionedLearning.swift`) separates physical disk availability from effective training exposure and enforces an explicit anti-oversampling cap (`maxOversamplingMultiplier = 6.0`):

$$\tilde{w}_b = \min\!\left(w_{\text{lang}}(b)\cdot w_{\text{dom}}(b),\; \gamma_{\max}\cdot \frac{B_{\text{phys}}(b)}{\sum_{k} B_{\text{phys}}(k)}\right)$$

This prevents small physical buckets (such as mathematics at `0.56%` physical share) from repeating thousands of times.

| Knowledge Domain | Target Mixture | Physical Unique Bytes | Physical Share | Measured Supervised Share |
|---|---:|---:|---:|---:|
| General Natural Language | `25.0%` | `33,112,744 B` | `58.63%` | `31.80%` |
| Scientific & Encyclopedic | `20.0%` | `1,754,810 B` | `3.11%` | `21.95%` |
| Everyday Dialogue | `15.0%` | `9,509,712 B` | `16.84%` | `14.18%` |
| Literature & Narrative | `15.0%` | `1,776,468 B` | `3.15%` | `12.31%` |
| Technical & Programming | `10.0%` | `1,316,973 B` | `2.33%` | `7.64%` |
| Historical & Cultural | `5.0%` | `8,692,875 B` | `15.39%` | `7.54%` |
| Mathematics & Logic | `10.0%` | `316,012 B` | `0.56%` | `4.59%` *(capped at `6x`)* |

## 3. Bilingual Generalization Impact on `PFUnifiedNeuralArchitectureV2-10M`
- **English Held-Out Validation NLL**: Improved from `2.1467` (Phase 25 10M) to **`1.9650`** (`-0.1817` nats) on `corpus_phase26_test` evaluation, and **`1.9365`** at step `49,579`.
- **Turkish Held-Out Validation NLL**: Improved from `2.5725` (Phase 25 10M) to **`2.0794`** (`-0.4931` nats) on `corpus_phase26_test` evaluation, and **`2.0391`** at step `49,579`.

Outcome classification: **Validated**.
