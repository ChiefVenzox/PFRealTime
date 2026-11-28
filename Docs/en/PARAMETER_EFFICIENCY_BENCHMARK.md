# Parameter Efficiency & Intelligence Benchmark

## 1. Comparative Evaluation on Held-Out Bilingual Split

All models and baselines were evaluated on the identical disjoint Phase 25 bilingual test partition (`49.5%` EN / `50.5%` TR):

| Model / Baseline | Parameters | Val NLL | Test NLL | Test BPB | Test PPL | Top-1 / Top-5 Acc | $\Delta$NLL / 1M Params | Train B/s | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 25 Expanded `V2-10M`** | `10,130,329` | **`2.2009`** | **`2.0864`** | **`3.010`** | **`8.06`** | **`31.64%` / `77.34%`** | `0.344` | `1,934.6` | `1.02 ms` |
| **Phase 25 Improved `V1-874K`** | `874,425` | `2.2199` | `2.1363` | `3.082` | `8.47` | `28.91%` / `76.17%` | **`3.934`** | **`10,045.8`** | **`0.52 ms`** |
| **Phase 25 Random `V2-10M` (Smoke)** | `10,130,329` | `2.4760` | `2.2110` | `3.190` | `9.13` | `25.39%` / `65.63%` | `0.332` | `2,529.1` | `1.06 ms` |
| **Smoothed Bigram ($N=2$)** | `65,536` | `3.6858` | `3.6858` | `5.318` | `39.88` | `20.32%` / — | — | — | `0.05 ms` |
| **Vanilla RNN (`PFRT-1M`)** | `1,032,904` | `4.3577` | `4.3577` | `6.287` | `78.08` | `16.00%` / `41.00%` | `1.179` | `645.2` | `2.10 ms` |
| **Smoothed Trigram ($N=3$)** | `16,777,216` | `4.3732` | `4.3732` | `6.309` | `79.29` | `14.39%` / — | — | — | `0.08 ms` |
| **Smoothed Unigram ($N=1$)** | `256` | `4.5323` | `4.5323` | `6.539` | `92.98` | `11.33%` / — | — | — | `0.05 ms` |
| **Phase 24 Prod `V1-874K` (Unbal.)** | `874,425` | `6.8459` | `10.2582` | `14.799` | `>22000` | `8.98%` / `31.25%` | `0.000` (TR fail) | `625.0` | `1.45 ms` |

## 2. Contextual Reasoning Honesty Audit

Across all 5 contextual reasoning tasks ([`PFPhase25ProbingAndReasoning.swift`](../../Sources/PFTraining/PFPhase25ProbingAndReasoning.swift)), **exact-match accuracy is `0.0%` (`0/32` total trials)**, though probabilistic target cross-entropy dropped significantly below untrained (`5.57` nats) and reset-state baselines on Symbolic/Morphological Rules (`2.8717` vs. `3.6932` reset) and Multi-KV Binding (`3.1967` vs. `3.4982` reset). Reasoning is therefore classified honestly as **Experimental / Unsuccessful for exact match**.
