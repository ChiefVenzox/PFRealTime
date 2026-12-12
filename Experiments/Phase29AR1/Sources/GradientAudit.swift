import Foundation
import MLX
import PFNeural
import PFTraining

private func gradients(_ model: PFUnifiedNeuralArchitectureV2_10M,
                       arm: String, basic: SemanticRecord, pair: [SemanticRecord]) -> (Double, [String: MLXArray]) {
    let original = model.parameters
    let keys = original.keys.sorted()
    let values = keys.map { original[$0]! }
    let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
        var mapped: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { mapped[key] = parameters[index] }
        model.parameters = mapped
        return [objectiveAR1(model, arm: arm, basic: basic, pair: pair)]
    }, argumentNumbers: Array(values.indices))
    let (loss, grads) = vg(values)
    eval([loss[0]] + grads)
    model.parameters = original
    return (Double(loss[0].item(Float.self)), Dictionary(uniqueKeysWithValues: zip(keys, grads)))
}

private func componentGroups() -> [(String, (String) -> Bool)] { [
    ("byte_embeddings", { $0 == "embedding" }),
    ("temporal_retention", { $0.hasPrefix("mem_wR_") || $0.hasPrefix("mem_bR_") }),
    ("relational_write", { ["mem_wKey", "mem_wVal", "mem_wWriteGate", "mem_wEraseGate"].contains($0) }),
    ("relational_read", { $0 == "mem_wQuery" }),
    ("context_modulation", { ["wMemCtxBottleneck", "wCtxToStage3", "gateStage3"].contains($0) }),
    ("hierarchical_stages", { ["wStage1", "wStage1To2", "wStage2To3"].contains($0) }),
    ("final_output", { ["wFinalOut", "bFinalOut"].contains($0) })
] }

private func groupStats(_ keys: [String], answer: [String: MLXArray], discrimination: [String: MLXArray],
                        before: [String: MLXArray], after: [String: MLXArray]) -> [String: Any] {
    var answerSquared = 0.0, auxiliarySquared = 0.0, combinedSquared = 0.0, cosineNumerator = 0.0
    var beforeSquared = 0.0, updateSquared = 0.0
    var elements = 0
    for key in keys {
        let a = answer[key]!.asArray(Float.self), d = discrimination[key]!.asArray(Float.self)
        let old = before[key]!.asArray(Float.self), new = after[key]!.asArray(Float.self)
        elements += a.count
        for index in a.indices {
            let aa = Double(a[index]), combined = Double(d[index]), dd = combined - aa, oo = Double(old[index])
            answerSquared += aa * aa
            auxiliarySquared += dd * dd
            combinedSquared += combined * combined
            cosineNumerator += aa * dd
            beforeSquared += oo * oo
            let delta = Double(new[index] - old[index])
            updateSquared += delta * delta
        }
    }
    return ["parameterKeys": keys, "parameterElements": elements,
            "answerGradientNorm": sqrt(answerSquared),
            "auxiliaryGradientNorm": sqrt(auxiliarySquared),
            "combinedGradientNorm": sqrt(combinedSquared),
            "answerVsAuxiliaryGradientCosine": cosineNumerator / max(sqrt(answerSquared * auxiliarySquared), 1e-30),
            "relativeParameterUpdate": sqrt(updateSquared) / max(sqrt(beforeSquared), 1e-30)]
}

private func finiteDifference(_ model: PFUnifiedNeuralArchitectureV2_10M,
                              key: String, gradient: MLXArray,
                              basic: SemanticRecord, pair: [SemanticRecord]) -> [String: Any] {
    let params = model.parameters
    let original = params[key]!
    let values = original.asArray(Float.self)
    let grad = gradient.asArray(Float.self)
    let index = grad.indices.max { abs(grad[$0]) < abs(grad[$1]) } ?? 0
    let epsilon: Float = 0.01
    var plus = values, minus = values
    plus[index] += epsilon; minus[index] -= epsilon
    var changed = params
    changed[key] = MLXArray(plus).reshaped(original.shape)
    model.parameters = changed
    let positive = objectiveAR1(model, arm: "D", basic: basic, pair: pair)
    eval(positive)
    changed[key] = MLXArray(minus).reshaped(original.shape)
    model.parameters = changed
    let negative = objectiveAR1(model, arm: "D", basic: basic, pair: pair)
    eval(negative)
    model.parameters = params
    let numeric = Double(positive.item(Float.self) - negative.item(Float.self)) / (2 * Double(epsilon))
    let automatic = Double(grad[index])
    let relative = abs(numeric - automatic) / max(abs(numeric), abs(automatic), 1e-5)
    return ["parameter": key, "flatIndex": index, "originalValue": values[index],
            "automaticGradient": automatic, "finiteDifferenceGradient": numeric,
            "relativeError": relative, "epsilon": epsilon,
            "pass": numeric.isFinite && automatic.isFinite && relative <= 0.05]
}

func runGradientAudit() throws {
    let data = try records().filter { $0.split == "train" && $0.language == "en" }
    let basic = data.first { $0.pairID == nil }!
    let pair = Dictionary(grouping: data.filter { $0.pairID != nil }, by: { $0.pairID! })
        .sorted { $0.key < $1.key }.first!.value.sorted { $0.id < $1.id }
    let model = try loadV2()
    let before = model.parameters
    let (answerLoss, answerGradient) = gradients(model, arm: "A", basic: basic, pair: pair)
    let (combinedLoss, combinedGradient) = gradients(model, arm: "D", basic: basic, pair: pair)
    let (clipped, clippedNorm) = GradientEngine.clipGradientsGPU(combinedGradient, maxNorm: 1)
    eval(clippedNorm)
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    var after = before
    optimizer.update(parameters: &after, gradients: clipped)
    eval(Array(after.values))
    var groups: [[String: Any]] = []
    for (name, predicate) in componentGroups() {
        let keys = before.keys.filter(predicate).sorted()
        groups.append(["group": name, "statistics": groupStats(keys, answer: answerGradient,
                                                                  discrimination: combinedGradient,
                                                                  before: before, after: after)])
    }
    let representatives = ["embedding", "mem_wR_slow", "mem_wWriteGate", "mem_wQuery",
                           "wMemCtxBottleneck", "wStage2To3", "wFinalOut"]
    let checks = representatives.map { finiteDifference(model, key: $0, gradient: combinedGradient[$0]!,
                                                         basic: basic, pair: pair) }
    try writeJSON(["sourceStep": 294860, "answerObjectiveLoss": answerLoss,
                   "combinedObjectiveLoss": combinedLoss,
                   "clippedGlobalGradientNorm": Double(clippedNorm.item(Float.self)),
                   "componentGroups": groups, "finiteDifferences": checks,
                   "allFiniteDifferencesPass": checks.allSatisfy { $0["pass"] as? Bool == true },
                   "note": "V2 has token-only matrix key/query projections; wMemCtxBottleneck is the separate state-conditioned stage-3 context path. Relative updates come from one fresh AdamW step and do not alter the source checkpoint."],
                  "gradient_flow.json")
}
