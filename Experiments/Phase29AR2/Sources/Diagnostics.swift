import Foundation
import MLX
import PFByteEngine
import PFNeural

private func objectiveV3(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                         _ example: SemanticRecord) -> MLXArray {
    let tokens = MLXArray(example.tokens).reshaped([1, example.tokens.count])
    let mask = MLXArray(example.mask).reshaped([1, example.mask.count])
    return model.loss(tokens: tokens, lossMask: mask, isDocumentStart: true).loss
}

private func maximumDifference(_ a: MLXArray, _ b: MLXArray) -> Double {
    eval(a, b)
    let left = a.asArray(Float.self), right = b.asArray(Float.self)
    return zip(left, right).map { abs(Double($0) - Double($1)) }.max() ?? 0
}

private func finiteDifferenceV3(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                                original: [String: MLXArray], gradients: [String: MLXArray],
                                key: String, example: SemanticRecord) -> [String: Any] {
    let parameter = original[key]!, values = parameter.asArray(Float.self)
    let gradient = gradients[key]!.asArray(Float.self)
    let index = gradient.indices.max { abs(gradient[$0]) < abs(gradient[$1]) } ?? 0
    let epsilon: Float = 0.01
    var plus = values, minus = values
    plus[index] += epsilon; minus[index] -= epsilon
    var changed = original
    changed[key] = MLXArray(plus).reshaped(parameter.shape)
    model.parameters = changed
    let positive = objectiveV3(model, example)
    eval(positive)
    changed[key] = MLXArray(minus).reshaped(parameter.shape)
    model.parameters = changed
    let negative = objectiveV3(model, example)
    eval(negative)
    model.parameters = original
    let numeric = Double(positive.item(Float.self) - negative.item(Float.self)) / (2 * Double(epsilon))
    let automatic = Double(gradient[index])
    let relative = abs(numeric - automatic) / max(abs(numeric), abs(automatic), 1e-5)
    return ["parameter": key, "flatIndex": index, "automaticGradient": automatic,
            "finiteDifferenceGradient": numeric, "epsilon": epsilon,
            "relativeError": relative, "pass": numeric.isFinite && automatic.isFinite && relative <= 0.05]
}

func runDiagnostics() throws {
    let model = try loadV3()
    let example = pairs(2)[0].left
    let original = model.parameters
    let keys = original.keys.sorted(), values = keys.map { original[$0]! }
    let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
        var mapped: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { mapped[key] = parameters[index] }
        model.parameters = mapped
        return [objectiveV3(model, example)]
    }, argumentNumbers: Array(values.indices))
    let (loss, rawGradients) = vg(values)
    eval([loss[0]] + rawGradients)
    model.parameters = original
    let gradientMap = Dictionary(uniqueKeysWithValues: zip(keys, rawGradients))
    let representatives = ["embedding", "mem_wKey", "mem_wQuery", "mem_wVal",
                           "mem_deltaPathwayGate", "wMemCtxBottleneck", "wFinalOut"]
    let checked = representatives.filter { original[$0] != nil && gradientMap[$0] != nil }
        .map { finiteDifferenceV3(model, original: original, gradients: gradientMap,
                                  key: $0, example: example) }
    try writeJSON(["lineage": "V3 preferred, step 179082", "objective": "response-masked answer NLL",
                   "loss": Double(loss[0].item(Float.self)), "checks": checked,
                   "allChecksPass": !checked.isEmpty && checked.allSatisfy { $0["pass"] as? Bool == true },
                   "threshold": 0.05,
                   "r1V2GradientReference": "Experiments/Phase29AR1/gradient_flow.json",
                   "newComputationalPath": false], "gradient_validation.json")

    let prefix = Array(example.prefix.prefix(64))
    let batch = MLXArray(prefix).reshaped([1, prefix.count])
    model.memoryV3.useAcceleratedMetalKernels = false
    let reference = model.forwardSequence(tokens: batch, isDocumentStart: true).logits
    eval(reference)
    model.memoryV3.useAcceleratedMetalKernels = true
    let metal = model.forwardSequence(tokens: batch, isDocumentStart: true).logits
    eval(metal)
    var state: [String: MLXArray]? = nil
    var steps: [[Float]] = []
    for token in prefix {
        let result = probeStep(model, token: token, state: state)
        steps.append(result.logits)
        state = result.state
    }
    let incremental = MLXArray(steps.flatMap { $0 }).reshaped([1, prefix.count, model.vocabSize])
    let suffixA = Array(" blue".utf8).map(Int32.init)
    let suffixB = Array(" green".utf8).map(Int32.init)
    let seqA = model.forwardSequence(tokens: MLXArray(prefix + suffixA).reshaped([1, prefix.count + suffixA.count]), isDocumentStart: true).logits
    let seqB = model.forwardSequence(tokens: MLXArray(prefix + suffixB).reshaped([1, prefix.count + suffixB.count]), isDocumentStart: true).logits
    let future = maximumDifference(seqA[0..., 0..<prefix.count, 0...], seqB[0..., 0..<prefix.count, 0...])
    let reset = Int32(ByteEncoder.resetTokenId)
    let document = Array("Context: Entity0's box is blue.".utf8).map(Int32.init)
    let second = Array("Context: Entity9's box is green.".utf8).map(Int32.init)
    let joined = [reset] + document + [reset] + second
    let independent = [reset] + second
    let joinedOut = model.forwardSequence(tokens: MLXArray(joined).reshaped([1, joined.count]), isDocumentStart: true).logits
    let independentOut = model.forwardSequence(tokens: MLXArray(independent).reshaped([1, independent.count]), isDocumentStart: true).logits
    let isolate = maximumDifference(joinedOut[0..., (joined.count - independent.count)..<joined.count, 0...], independentOut)
    model.memoryV3.useAcceleratedMetalKernels = false
    let joinedReference = model.forwardSequence(tokens: MLXArray(joined).reshaped([1, joined.count]), isDocumentStart: true).logits
    let independentReference = model.forwardSequence(tokens: MLXArray(independent).reshaped([1, independent.count]), isDocumentStart: true).logits
    let referenceIsolate = maximumDifference(joinedReference[0..., (joined.count - independent.count)..<joined.count, 0...], independentReference)
    model.memoryV3.useAcceleratedMetalKernels = true
    let stepJoined = probePrefix(model, tokens: joined)
    let stepIndependent = probePrefix(model, tokens: independent)
    let incrementalIsolate = zip(stepJoined.logits, stepIndependent.logits)
        .map { abs(Double($0) - Double($1)) }.max() ?? 0
    let metalDifference = maximumDifference(reference, metal)
    let stepDifference = maximumDifference(metal, incremental)
    try writeJSON(["lineage": "V3 preferred", "prefixTokens": prefix.count,
                   "metalVsSwiftReferenceMaxRawLogitDifference": metalDifference,
                   "fullVsIncrementalMaxRawLogitDifference": stepDifference,
                   "futurePrefixMaxRawLogitDifference": future,
                   "resetIsolationMaxRawLogitDifference": isolate,
                   "resetIsolationSwiftReferenceMaxRawLogitDifference": referenceIsolate,
                   "resetIsolationIncrementalFinalLogitDifference": incrementalIsolate,
                   "resetMeetsRawLogitTolerance": isolate <= 0.02,
                   "resetMeetsStrictFutureLeakageTolerance": isolate <= 0.0001,
                   "historicalThresholds": ["rawLogit": 0.02, "futureLeakage": 0.0001],
                   "newComputationalPath": false,
                   "checkpointRoundTrip": "No R2 architecture change or new checkpoint format; historical source bundle loaded and all 294 source weight digests are audited separately"],
                  "numerical_validation.json")
}
