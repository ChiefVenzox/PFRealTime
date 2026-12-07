# Frozen 5-Partition Factual Generalization & Semantic Probing Benchmark

**Frozen Benchmark File:** `Datasets/knowledge_phase28/frozen_eval_5partitions.json` (`150` items: `30` per partition, `50% EN / 50% TR`)  
**Implementation:** `PFPhase28FrozenFactualBenchmark` & `PFPhase28BenchmarksAndReasoningEngine`

---

## 1. Strict Epistemic Separation Across Five Evaluation Partitions (`Section 11`)

All `150` items were frozen **before** corpus acquisition and optimization, with strict automated filtering ensuring zero evaluation prompt leakage (`0` overlaps) and zero closed-book withheld-entity leakage (`0` overlaps):

| Frozen Partition (`N = 30` each, `15 EN + 15 TR`) | `V2` Exact/Keyword Gen | `V3-Delta` Exact/Keyword Gen | `V2` Length-Matched Rank-1 (`3`-Way, `33.3%` Chance) | `V3-Delta` Length-Matched Rank-1 | `V2` Target NLL | `V3-Delta` Target NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_seen_fact_unseen_wording` | `0.00%` | `0.00%` | `43.33%` | **`53.33%` (`+10.0%`)** | `1.5134` | **`1.4646`** |
| `2_seen_entity_unseen_relation` | `0.00%` | `0.00%` | `33.33%` | `33.33%` | `1.6298` | **`1.5142`** |
| `3_unseen_combination_learned_relations` | `0.00%` | **`6.67%`** | `30.00%` | `23.33%` | `2.3217` | **`2.0165`** |
| `4_completely_withheld_closed_book` | `3.33%` | `3.33%` | `16.67%` | `33.33%` (chance) | `2.0765` | **`1.8895`** |
| `5_in_context_supplied_fact` | `0.00%` | `0.00%` | `10.00%` | `10.00%` | `2.6301` | **`2.2267`** |

### Scientific Interpretation
1. **Unseen Paraphrase Generalization (`Partition 1`)**: On facts present in `train` under canonical wording (`"What is the capital city of France?"`) and tested under unseen wording (`"Which city serves as the national capital of France?"`), `V3-10M-Delta` improved 3-way length-matched Rank-1 accuracy from **`43.33% -> 53.33%` (`+10.0%`, `20.0%` above `33.33%` chance)** and reduced target NLL (`1.5134 -> 1.4646`), though open-ended greedy generation (`0.00%`) has not yet converged after only `500` curriculum steps (`~0.56 MB` exposure).
2. **Closed-Book Epistemic Boundary (`Partition 4`)**: On entities completely withheld from training (e.g., `Bhutan/Thimphu`, `Surinam/Paramaribo`), `V3-10M-Delta` sits right at `33.33%` random 3-way ranking chance and `3.33%` surface coincidence—confirming zero data leakage and confirming that a closed-book neural model cannot magically recall unseen world facts.
3. **Unseen Combinations (`Partition 3`)**: `V3-10M-Delta` achieved `6.67%` (`2/30`) exact/keyword generation vs `0.00%` for `V2` and lowered target NLL by **`-0.3052` nats** (`2.3217 -> 2.0165`).

---

## 2. Nine-Dimension Semantic Representation Study + Generation Coupling (`Section 16`)

| Semantic Dimension | Chance | 2-Byte Surface Ctrl | 3-Gram Byte Ctrl | Untrained 10M | `V2` Probe Acc | `V3-Delta` Probe Acc | `V2` Actual Gen Acc | `V3-Delta` Actual Gen Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_question_category` | `33.3%` | `33.3%` | `83.3%` | `66.7%` | `66.7%` | `66.7%` | `0.0%` | `0.0%` |
| `2_answer_type` | `33.3%` | `33.3%` | `50.0%` | `33.3%` | `33.3%` | `16.7%` | `0.0%` | `0.0%` |
| `3_topic_identity` | `33.3%` | `33.3%` | `16.7%` | `50.0%` | `33.3%` | `33.3%` | `0.0%` | `0.0%` |
| `4_entity_relationships` | `33.3%` | `33.3%` | `83.3%` | `66.7%` | `66.7%` | `66.7%` | `0.0%` | `0.0%` |
| `5_sentence_level_context` | `50.0%` | `50.0%` | `75.0%` | `50.0%` | `25.0%` | **`50.0%`** | `0.0%` | `0.0%` |
| `6_contradictory_statements` | `50.0%` | `50.0%` | `50.0%` | `100.0%` | `75.0%` | `75.0%` | `0.0%` | `0.0%` |
| `7_compositional_role_order` | `50.0%` | `50.0%` | `75.0%` | `50.0%` | `75.0%` | `75.0%` | `0.0%` | `0.0%` |
| `8_paraphrase_invariance_nn` | `12.5%` | `12.5%` | `50.0%` | `37.5%` | **`62.5%`** | **`62.5%`** | `0.0%` | `0.0%` |
| `9_cross_language_concept_alignment_en_tr` | `12.5%` | `12.5%` | `25.0%` | `12.5%` | `12.5%` | `12.5%` | `0.0%` | `0.0%` |

Consistent with Section 16, linear probe separability (`e.g. 62.5% paraphrase nearest-neighbor vs 12.5% chance and 50.0% 3-gram`) is **not** classified as semantic understanding because paired open-domain generated answer accuracy (`0.0%` on the 8 concept prompts) remains unsolved prior to full multi-hour factual Q&A exposure.
