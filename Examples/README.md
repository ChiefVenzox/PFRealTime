# PFRealTime — Reproducible Examples

These examples run on Apple Silicon macOS 14+ with Swift 6 and Metal GPU **without** requiring private datasets or unpublished checkpoints.

---

## Example 1: Single-Batch Overfitting Sanity Check (`PFRT-Micro`)

Verifies end-to-end byte encoding, stateful forward pass, backpropagation, and gradient descent on the bundled `Datasets/controlled_10kb.txt` sample:

```bash
swift run -c release pfcli overfit --profile micro --epochs 150
```

---

## Example 2: Offline Phase 25 Unified Training + Streaming Chat

Builds a clean local offline corpus, trains `PFUnifiedNeuralArchitectureV1` (`874,425` parameters) with 8-bit `PFMetalOptimizerV2`, saves a full-state atomic checkpoint, and opens the streaming UTF-8 interactive CLI:

```bash
swift build -c release

.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --max-steps 30 \
  --duration-seconds 30 \
  --corpus-dir Datasets/local_quickstart_corpus \
  --checkpoint-dir Checkpoints/local_quickstart \
  --offline

.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/local_quickstart/latest \
  --mode user_input_only \
  --temperature 0.75 \
  --max-bytes 128
```

---

## Example 3: Programmatic Swift Usage (`PFNeural` & `PFGrowth`)

```swift
import MLX
import PFNeural
import PFGrowth

// 1. Instantiate the 874,425-parameter Unified V1 model
let v1 = PFUnifiedNeuralArchitectureV1()
let (logitsV1, stateV1, _, _) = v1.forwardStep(tokenID: 72, state: nil) // 'H'
eval(logitsV1)

// 2. Expand losslessly at t=0 to PFUnifiedNeuralArchitectureV2-10M (10,130,329 parameters)
let v2 = UnifiedKnowledgeExpansion.expandKnowledgePreserving(source: v1)
let (logitsV2, _, _, _, _) = v2.forwardStep(tokenID: 72, state: nil)
eval(logitsV2)

print("V1 params: \(v1.parameterCount) -> V2 params: \(v2.parameterCount)")
```
