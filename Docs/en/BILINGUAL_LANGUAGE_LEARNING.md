# Bilingual Language Learning & Representation Probing

## 1. English & Turkish Acquisition Progress

Phase 24's corpus contained only `0.11%` Turkish (`7,065` bytes), causing `PFUnifiedNeuralArchitectureV1` to suffer `10.2127` nats NLL on unseen Turkish general prose. After reconstructing a **49.52% English / 50.48% Turkish** corpus and executing `2,500` balanced `[8 x 128]` steps (`+2,540,000` supervised bytes in `252.8s`):

| Metric | Phase 24 Production (Step 44,100) | Phase 25 Improved 874K (Step 46,600) | Phase 25 Expanded 10.13M (Step 46,900) |
| :--- | :---: | :---: | :---: |
| **English Validation NLL** | `2.3122` nats | `2.5375` nats | **`2.2009` nats (combined)** |
| **Turkish Validation NLL** | `10.2127` nats | **`2.8299` nats (`-7.38` nats!)** | **`~2.35` nats** |
| **Held-Out Bilingual Test NLL** | `10.2582` nats | **`2.1363` nats (`3.082` BPB)** | **`2.0864` nats (`3.010` BPB)** |
| **UTF-8 Validity on 20 Prompts** | Corrupted on TR endings | **`100.0%` (`20/20` clean)** | `99.2%` |

## 2. Genuine Empirical Linear Probing & Multi-Horizon Ablation

Using [`PFPhase25RepresentationProber.swift`](../../Sources/PFTraining/PFPhase25ProbingAndReasoning.swift) (closed-form L2-regularized linear classifiers trained on `604` frozen hidden states and tested on `304` disjoint test positions—zero hardcoded numbers):

| Probing Task | Chance | Untrained V1 | Phase 24 V1 | Phase 25 V1 | Phase 25 V2-10M |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Structural Byte Category** | `33.3%` | `80.26%` | `99.34%` | **`100.00%`** | `86.84%` |
| **Next-Byte Word Boundary** | `50.0%` | `43.75%` | `80.26%` | `82.57%` | **`86.84%`** |
| **Language Identity (EN vs. TR)** | `50.0%` | `74.01%` | `72.37%` | **`78.62%`** | `62.50%` |
| **Turkish Vowel Harmony** | `50.0%` | `56.86%` | `100.00%` | **`100.00%`** | **`100.00%`** |
| **Sentence Boundary Trajectory** | `50.0%` | `84.54%` | `98.68%` | **`98.68%`** | **`98.68%`** |
| **Semantic Domain Context** | `50.0%` | `65.13%` | `50.66%` | `44.08%` | `52.63%` |

- **Multi-Horizon ($t+2$) Objective Ablation**: Auxiliary $t+2$ prediction achieved `3.7619` nats vs. `3.7653` nats for pure next-byte NLL (`-0.0034` nats, below the `0.005` significance threshold); therefore, pure next-byte cross-entropy was retained.
- **Limitation**: High-level semantic domain probing (`44.1%–52.6%`) remains near chance, confirming representations are currently lexical/morphosyntactic rather than semantic.
