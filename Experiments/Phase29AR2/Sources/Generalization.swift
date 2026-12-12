import Foundation
import Dispatch
import Darwin
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

private final class GeneralizationStop: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func request() { lock.lock(); value = true; lock.unlock() }
    var requested: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

private func changed(_ original: SemanticRecord, id: String, context: String,
                     question: String? = nil, answer: String? = nil,
                     alternative: String? = nil, pairID: String) -> SemanticRecord {
    SemanticRecord(id: id, split: "generalization", language: original.language,
                   category: "isolated_probe", pairID: pairID, context: context,
                   question: question ?? original.question, answer: answer ?? original.answer,
                   alternative: alternative ?? original.alternative)
}

private func diagnosticPairs(_ base: [BindingPair]) -> [(String, [BindingPair])] {
    let en = base[0], tr = base[1]
    let unseen = [
        BindingPair(left: changed(en.left, id: "unseen-en-a", context: "Entity30's box is blue.",
                                  question: "What color is Entity30's box?", pairID: "unseen-en"),
                    right: changed(en.right, id: "unseen-en-b", context: "Entity30's box is green.",
                                   question: "What color is Entity30's box?", pairID: "unseen-en")),
        BindingPair(left: changed(tr.left, id: "unseen-tr-a", context: "Kisi31 kutusu mavi renktedir.",
                                  question: "Kisi31 kutusunun rengi nedir?", pairID: "unseen-tr"),
                    right: changed(tr.right, id: "unseen-tr-b", context: "Kisi31 kutusu yeşil renktedir.",
                                   question: "Kisi31 kutusunun rengi nedir?", pairID: "unseen-tr")),
    ]
    let replacement = [
        BindingPair(left: changed(en.left, id: "replace-en-a", context: "Entity0's box is red.",
                                  answer: "red", alternative: "rose", pairID: "replace-en"),
                    right: changed(en.right, id: "replace-en-b", context: "Entity0's box is rose.",
                                   answer: "rose", alternative: "red", pairID: "replace-en")),
        BindingPair(left: changed(tr.left, id: "replace-tr-a", context: "Kisi1 kutusu sarı renktedir.",
                                  answer: "sarı", alternative: "siyah", pairID: "replace-tr"),
                    right: changed(tr.right, id: "replace-tr-b", context: "Kisi1 kutusu siyah renktedir.",
                                   answer: "siyah", alternative: "sarı", pairID: "replace-tr")),
    ]
    let reversal = [
        BindingPair(left: changed(en.left, id: "reverse-en-a", context: "The blue box belongs to Entity0.",
                                  pairID: "reverse-en"),
                    right: changed(en.right, id: "reverse-en-b", context: "The green box belongs to Entity0.",
                                   pairID: "reverse-en")),
        BindingPair(left: changed(tr.left, id: "reverse-tr-a", context: "Mavi kutu Kisi1'e aittir.",
                                  pairID: "reverse-tr"),
                    right: changed(tr.right, id: "reverse-tr-b", context: "Yeşil kutu Kisi1'e aittir.",
                                   pairID: "reverse-tr")),
    ]
    let multi = [
        BindingPair(left: changed(en.left, id: "multi-en-a",
                                  context: "Entity0's box is blue. Entity9's box is green.", pairID: "multi-en"),
                    right: changed(en.right, id: "multi-en-b",
                                   context: "Entity0's box is green. Entity9's box is blue.", pairID: "multi-en")),
        BindingPair(left: changed(tr.left, id: "multi-tr-a",
                                  context: "Kisi1 kutusu mavi renktedir. Kisi9 kutusu yeşil renktedir.", pairID: "multi-tr"),
                    right: changed(tr.right, id: "multi-tr-b",
                                   context: "Kisi1 kutusu yeşil renktedir. Kisi9 kutusu mavi renktedir.", pairID: "multi-tr")),
    ]
    let contradiction = [
        BindingPair(left: changed(en.left, id: "contradict-en-a",
                                  context: "Entity0's box is green. Correction: Entity0's box is blue.",
                                  question: "What color is Entity0's box now?", pairID: "contradict-en"),
                    right: changed(en.right, id: "contradict-en-b",
                                   context: "Entity0's box is blue. Correction: Entity0's box is green.",
                                   question: "What color is Entity0's box now?", pairID: "contradict-en")),
        BindingPair(left: changed(tr.left, id: "contradict-tr-a",
                                  context: "Kisi1 kutusu yeşil renktedir. Düzeltme: Kisi1 kutusu mavi renktedir.",
                                  question: "Kisi1 kutusu şimdi ne renk?", pairID: "contradict-tr"),
                    right: changed(tr.right, id: "contradict-tr-b",
                                   context: "Kisi1 kutusu mavi renktedir. Düzeltme: Kisi1 kutusu yeşil renktedir.",
                                   question: "Kisi1 kutusu şimdi ne renk?", pairID: "contradict-tr")),
    ]
    var cases: [(String, [BindingPair])] = [
        ("training_memorization", base), ("unseen_entities", unseen),
        ("attribute_replacement", replacement), ("relation_reversal", reversal),
        ("multi_entity_interference", multi), ("contradictory_correction", contradiction)
    ]
    for distance in [16, 64, 128, 256, 512, 1024] {
        let filler = String(String(repeating: " Quiet fields and low clouds.", count: distance / 29 + 2).prefix(distance))
        let delayed = base.enumerated().map { index, pair in
            BindingPair(left: changed(pair.left, id: "delay-\(distance)-\(index)-a",
                                      context: pair.left.context + filler,
                                      pairID: "delay-\(distance)-\(index)"),
                        right: changed(pair.right, id: "delay-\(distance)-\(index)-b",
                                       context: pair.right.context + filler,
                                       pairID: "delay-\(distance)-\(index)"))
        }
        cases.append(("delay_\(distance)", delayed))
    }
    return cases
}

private func scrubbed(_ state: [String: MLXArray]?, condition: String) -> [String: MLXArray]? {
    guard var value = state else { return nil }
    let names: [String]
    switch condition {
    case "zero_matrix": names = ["matrixMem", "deltaMem"]
    case "zero_temporal": names = ["sFast", "sMid", "sPhrase", "sSlow", "sUltra"]
    case "zero_all_state": names = Array(value.keys)
    default: names = []
    }
    for name in names {
        if let tensor = value[name] { value[name] = MLXArray.zeros(tensor.shape) }
    }
    return value
}

private func generatedWithAblation(_ model: any PFUnifiedArchitectureModeling,
                                   example: SemanticRecord, condition: String) -> String {
    var state: [String: MLXArray]? = nil
    var step: ProbeStep? = nil
    for token in example.prefix {
        step = probeStep(model, token: token, state: scrubbed(state, condition: condition))
        state = step!.state
    }
    var bytes: [UInt8] = []
    for _ in 0..<32 {
        let choice = Int32(step!.logits.indices.max { step!.logits[$0] < step!.logits[$1] } ?? 0)
        if choice == 10 || choice >= 256 { break }
        bytes.append(UInt8(choice))
        step = probeStep(model, token: choice, state: scrubbed(step!.state, condition: condition))
    }
    return String(decoding: bytes, as: UTF8.self)
}

private func trainV3Tiny(_ pairSet: [BindingPair], stop: GeneralizationStop) throws ->
    (PFUnifiedNeuralArchitectureV3_10M_Delta, [[String: Any]], Int) {
    MLXRandom.seed(291201)
    let model = PFUnifiedNeuralArchitectureV3_10M_Delta()
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    var losses: [[String: Any]] = []
    for step in 1...400 {
        if stop.requested { break }
        let pair = pairSet[((step - 1) / 2) % pairSet.count]
        let example = step % 2 == 1 ? pair.left : pair.right
        let current = model.parameters
        let keys = current.keys.sorted(), values = keys.map { current[$0]! }
        let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
            var mapped: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { mapped[key] = parameters[index] }
            model.parameters = mapped
            let tokens = MLXArray(example.tokens).reshaped([1, example.tokens.count])
            let mask = MLXArray(example.mask).reshaped([1, example.mask.count])
            return [model.loss(tokens: tokens, lossMask: mask, isDocumentStart: true).loss]
        }, argumentNumbers: Array(values.indices))
        let (loss, gradients) = vg(values)
        var mapped: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { mapped[key] = gradients[index] }
        let (clipped, norm) = GradientEngine.clipGradientsGPU(mapped, maxNorm: 1)
        eval(loss[0], norm)
        var updated = current
        optimizer.update(parameters: &updated, gradients: clipped)
        model.parameters = updated
        if step == 100 || step == 400 {
            losses.append(["step": step, "loss": Double(loss[0].item(Float.self))])
        }
    }
    return (model, losses, optimizer.stepCount)
}

private func ablationRows(_ model: any PFUnifiedArchitectureModeling,
                          pairs: [BindingPair]) -> [[String: Any]] {
    var ablations: [[String: Any]] = []
    for condition in ["baseline", "zero_matrix", "zero_temporal", "zero_all_state"] {
        var rows: [[String: Any]] = []
        for pair in pairs {
            let ga = generatedWithAblation(model, example: pair.left, condition: condition)
            let gb = generatedWithAblation(model, example: pair.right, condition: condition)
            let okA = normalized(ga, language: pair.left.language) == normalized(pair.left.answer, language: pair.left.language)
            let okB = normalized(gb, language: pair.right.language) == normalized(pair.right.answer, language: pair.right.language)
            rows.append(["pairID": pair.left.pairID!, "generatedA": ga, "generatedB": gb,
                         "bothCorrect": okA && okB])
        }
        ablations.append(["condition": condition, "rows": rows,
                          "bothCorrectPairs": rows.filter { $0["bothCorrect"] as? Bool == true }.count])
    }
    return ablations
}

private func tracedBoundaries(_ model: any PFUnifiedArchitectureModeling,
                              example: SemanticRecord, distance: Int) -> [String: ProbeStep] {
    let tr = example.language == "tr"
    let filler = String(String(repeating: " Quiet fields and low clouds.", count: distance / 29 + 2).prefix(distance))
    let segments: [(String, [Int32])] = [
        ("afterContext", [Int32(ByteEncoder.resetTokenId)] +
            (tr ? "Bağlam: " : "Context: ").utf8.map(Int32.init) + example.context.utf8.map(Int32.init)),
        ("afterDistractor", filler.utf8.map(Int32.init)),
        ("afterQuestion", (tr ? "\nSoru: \(example.question)\n" :
            "\nQuestion: \(example.question)\n").utf8.map(Int32.init)),
        ("answerBoundary", (tr ? "Yanıt: " : "Answer: ").utf8.map(Int32.init)),
    ]
    var state: [String: MLXArray]? = nil
    var current: ProbeStep? = nil
    var result: [String: ProbeStep] = [:]
    for (name, bytes) in segments {
        for token in bytes {
            current = probeStep(model, token: token, state: state)
            state = current!.state
        }
        if let current { result[name] = current }
    }
    return result
}

private func relativeDistance(_ left: MLXArray, _ right: MLXArray) -> Double {
    normOf(left - right) / max(normOf(left) + normOf(right), 1e-12)
}

private func trainedStateRows(_ model: any PFUnifiedArchitectureModeling,
                              lineage: String, pairs: [BindingPair]) -> [[String: Any]] {
    var rows: [[String: Any]] = []
    for distance in [0, 16, 64, 128, 256, 512, 1024] {
        for pair in pairs {
            let a = tracedBoundaries(model, example: pair.left, distance: distance)
            let b = tracedBoundaries(model, example: pair.right, distance: distance)
            for boundary in ["afterContext", "afterDistractor", "afterQuestion", "answerBoundary"] {
                let aa = a[boundary]!, bb = b[boundary]!
                var components: [String: Double] = [:]
                for name in ["sFast", "sMid", "sPhrase", "sSlow", "sUltra",
                             lineage == "V2" ? "matrixMem" : "deltaMem"] {
                    components[name] = relativeDistance(aa.state[name]!, bb.state[name]!)
                }
                let logitA = MLXArray(aa.logits), logitB = MLXArray(bb.logits)
                components["logits"] = relativeDistance(logitA, logitB)
                let first = firstDifferentBytes(pair.left.answer, pair.right.answer)
                rows.append(["lineage": lineage, "pairID": pair.left.pairID!,
                             "language": pair.left.language, "distance": distance,
                             "boundary": boundary, "relativeDistances": components,
                             "firstByteMarginA": Double(aa.logits[Int(first.a)] - aa.logits[Int(first.b)]),
                             "firstByteMarginB": Double(bb.logits[Int(first.b)] - bb.logits[Int(first.a)])])
            }
        }
    }
    return rows
}

func runGeneralization() throws {
    let stop = GeneralizationStop()
    let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .utility))
    let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .utility))
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN)
    intSource.setEventHandler { stop.request() }; termSource.setEventHandler { stop.request() }
    intSource.resume(); termSource.resume()
    defer { intSource.cancel(); termSource.cancel(); signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL) }
    let model = try loadV2(seed: 291201, pretrained: false)
    let pairSet = pairs(2)
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    var losses: [[String: Any]] = []
    for step in 1...400 {
        if stop.requested { break }
        let pair = pairSet[((step - 1) / 2) % pairSet.count]
        let example = step % 2 == 1 ? pair.left : pair.right
        let current = model.parameters
        let keys = current.keys.sorted(), values = keys.map { current[$0]! }
        let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
            var mapped: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { mapped[key] = parameters[index] }
            model.parameters = mapped
            let tokens = MLXArray(example.tokens).reshaped([1, example.tokens.count])
            let mask = MLXArray(example.mask).reshaped([1, example.mask.count])
            return [model.loss(tokens: tokens, lossMask: mask, isDocumentStart: true).loss]
        }, argumentNumbers: Array(values.indices))
        let (loss, gradients) = vg(values)
        var mapped: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { mapped[key] = gradients[index] }
        let (clipped, norm) = GradientEngine.clipGradientsGPU(mapped, maxNorm: 1)
        eval(loss[0], norm)
        var updated = current
        optimizer.update(parameters: &updated, gradients: clipped)
        model.parameters = updated
        if step == 100 || step == 400 {
            losses.append(["step": step, "loss": Double(loss[0].item(Float.self))])
        }
    }
    guard !stop.requested && optimizer.stepCount == 400 else {
        try writeJSON(["completedSteps": optimizer.stepCount, "interrupted": true,
                       "lossMilestones": losses, "complete": false], "generalization_results.json")
        return
    }
    var results: [[String: Any]] = []
    for (category, examples) in diagnosticPairs(pairSet) {
        let outcome = evaluate(model, pairs: examples)
        results.append(["category": category, "evaluation": outcome])
        print("generalization \(category): \(outcome["bothCorrectPairs"]!)/\(examples.count)")
        fflush(stdout)
    }
    let v2Ablations = ablationRows(model, pairs: pairSet)
    let (v3, v3Losses, v3Steps) = try trainV3Tiny(pairSet, stop: stop)
    guard !stop.requested && v3Steps == 400 else {
        try writeJSON(["completedV2Steps": optimizer.stepCount, "completedV3Steps": v3Steps,
                       "interrupted": true, "complete": false], "generalization_results.json")
        return
    }
    var v3Results: [[String: Any]] = []
    for (category, examples) in diagnosticPairs(pairSet) {
        let outcome = evaluate(v3, pairs: examples)
        v3Results.append(["category": category, "evaluation": outcome])
        print("generalization V3 \(category): \(outcome["bothCorrectPairs"]!)/\(examples.count)")
        fflush(stdout)
    }
    let v3Ablations = ablationRows(v3, pairs: pairSet)
    let retentionRows = trainedStateRows(model, lineage: "V2", pairs: pairSet) +
        trainedStateRows(v3, lineage: "V3", pairs: pairSet)
    try writeJSON(["rows": retentionRows,
                   "modelSources": ["random V2 seed 291201 step 400", "random V3 seed 291201 step 400"],
                   "metric": "norm(A-B)/max(norm(A)+norm(B), epsilon); no oracle answer prefix",
                   "scope": "Two train-only pairs; diagnostic causal boundaries, not semantic gate evidence"],
                  "trained_state_retention.json")
    try writeJSON(["trainedSources": ["random V2, seed 291201, 2 pairs, 400 steps",
                                      "random V3, seed 291201, 2 pairs, 400 steps"],
                   "ablationDefinition": "Zero selected persistent state components before every inference token; weights fixed and free generation unconstrained",
                   "v2Random400": v2Ablations,
                   "v3Random400": v3Ablations,
                   "r1V3ReadoutSweepReference": "Experiments/Phase29AR1/readout_gain_sweep.json",
                   "newArchitecturalMechanism": false], "architecture_ablation.json")
    try writeJSON(["source": "fresh random V2", "seed": 291201, "trainingPairCount": 2,
                   "complete": true, "interrupted": false,
                   "completedSteps": optimizer.stepCount, "lossMilestones": losses,
                   "results": results,
                   "v3Random400": ["completedSteps": 400, "lossMilestones": v3Losses, "results": v3Results],
                   "generalizationScope": "train-only 2-pair overfit evaluated on independently constructed context transformations; no official semantic gate"],
                  "generalization_results.json")
}
