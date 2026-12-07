# Forensic Resolution of the Phase 27 Conversational Answer-Ranking Paradox (`Section 18`)

**Implementation:** `evaluateHistoricalAndCorrectedRanking` in `Sources/PFTraining/PFPhase28BenchmarksAndReasoning.swift`  
**Preservation Policy:** Historical Phase 27 benchmark results are preserved **unmodified** alongside revised length-controlled and `<EOS>`-separated metrics.

---

## 1. Why Phase 27 Dialogue Consolidation Improved Response NLL Yet Lowered Historical Rank-1

In Phase 27, dialogue consolidation improved target response NLL (`1.8118 -> 1.6065`) and `<EOS>` termination (`0.0% -> 24.04%`), yet reduced historical 104-question Rank-1 accuracy from `68.27%` to `29.81%`. Forensic decomposition across all `104` questions revealed two coupled metric biases in the historical formulation:
1. **Distractor Length Imbalance + `<EOS=257>` Per-Token Dilution**: In the historical benchmark, several distractors differed substantially in byte length from the reference answer. Before dialogue SFT (`Phase 26`, `0.0%` EOS rate), `<EOS=257>` carried a large surprise penalty (`~7–9` nats) concentrated on shorter distractors, inflating distractor mean NLL and artificially boosting historical Rank-1 (`68.27%`). After dialogue SFT taught `<EOS=257>` (`~1–2` nats), short generic distractors suddenly benefited from a low-NLL final `<EOS=257>` token averaged over fewer bytes!
2. **Unnormalized Sum Log-Likelihood Bias**: Conversely, raw unnormalized sum NLL (`12.50%–16.35%`) systematically favors whichever candidate has the fewest UTF-8 bytes.

---

## 2. Side-by-Side Historical vs Corrected Length-Controlled Results (`104` Questions)

| Model Checkpoint | Historical Phase 27 Normalized Rank-1 (Preserved) | Corrected Length-Controlled Normalized Rank-1 (`3`-Way, `33.3%` Chance) | Corrected Content-Only (`Pre-EOS`) Rank-1 | Raw Unnormalized Log-Lik Rank-1 | Mean Reference Response NLL | `<EOS>` Termination Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phase 26 V2 Latest (Step 176,382)` | `68.27%` | `47.12%` | `43.27%` | `16.35%` | `1.8118` | `0.00%` |
| `Phase 27 V2 Dialogue Consolidated` | `29.81%` | `45.19%` | **`44.23%`** | `12.50%` | **`1.6065`** | **`24.04%`** |
| `Phase 28 V3-10M-Delta Candidate` | `37.50%` | `44.23%` | `43.27%` (`47.12%` in Diag #1) | `13.46%` | `1.7134` | `20.19%` |

### Key Takeaway
Once distractors are length-controlled and `<EOS=257>` scoring is separated (`Pre-EOS` content-only Rank-1), the apparent `-38.46%` collapse completely disappears (`43.27%` vs `44.23%` vs `43.27%`, all `+10%..+11%` above `33.33%` 3-way chance), proving that Phase 27 dialogue consolidation did **not** destroy semantic answer preference—it changed `<EOS>` calibration on length-mismatched distractors. Future PFRealTime conversational benchmarks must always report **both** length-controlled normalized NLL and `Pre-EOS` content-only NLL alongside exact generated factual accuracy.
