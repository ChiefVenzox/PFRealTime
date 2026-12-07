import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

private func raw(_ a: MLXArray) -> [Float] { eval(a); return a.asArray(Float.self) }
private func maxDiff(_ a: [Float], _ b: [Float]) -> Double {
    zip(a, b).map { abs(Double($0) - Double($1)) }.max() ?? 0
}
private func nll(_ logits: [Float], _ target: Int) -> Double {
    let top = Double(logits.max() ?? 0)
    return top + log(logits.reduce(0.0) { $0 + exp(Double($1) - top) }) - Double(logits[target])
}

func canonicalAudit(_ model: PFUnifiedNeuralArchitectureV2_10M) -> [String: Any] {
    let plain = Array("Hello, dünya! Testing 123.".utf8).map(Int32.init)
    let leading = [Int32(ByteEncoder.resetTokenId)] + PFLanguageConditioningEngine.prefixTokens(for: "en") + Array("Hello, world!".utf8).map(Int32.init)
    let middle = Array("hello".utf8).map(Int32.init) + [Int32(ByteEncoder.resetTokenId)] + Array("world".utf8).map(Int32.init)
    let dialogue = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: "What is two plus two?", language: "en", isFreshConversation: true)
    let suites = [("plain", plain), ("leading_reset", leading), ("middle_reset", middle), ("dialogue", dialogue)]
    let started = Date()
    var reports: [[String: Any]] = []
    for (label, ids) in suites {
        let fullInput = MLXArray(ids).reshaped([1, ids.count])
        let (whole, _) = model.forwardSequenceCanonical(tokens: fullInput, isDocumentStart: true)
        let all = raw(whole)
        var prefixErrors: [Double] = []
        for t in ids.indices {
            let p = Array(ids[0...t])
            let (z, _) = model.forwardSequenceCanonical(tokens: MLXArray(p).reshaped([1, p.count]), isDocumentStart: true)
            let prefix = raw(z)
            let start = t * model.vocabSize
            prefixErrors.append(maxDiff(Array(all[start..<(start + model.vocabSize)]),
                                        Array(prefix[start..<(start + model.vocabSize)])))
        }
        let cut = ids.count / 2
        let left = Array(ids[..<cut]), right = Array(ids[cut...])
        let (zLeft, stateLeft) = model.forwardSequenceCanonical(
            tokens: MLXArray(left).reshaped([1, left.count]), isDocumentStart: true)
        let (zRight, _) = model.forwardSequenceCanonical(
            tokens: MLXArray(right).reshaped([1, right.count]), initialState: stateLeft)
        let segmented = raw(concatenated([zLeft, zRight], axis: 1))
        var mutated = ids
        mutated[mutated.count - 1] = mutated.last == 90 ? 89 : 90
        let (mutatedLogits, _) = model.forwardSequenceCanonical(
            tokens: MLXArray(mutated).reshaped([1, mutated.count]), isDocumentStart: true)
        let prior = Array(raw(mutatedLogits).prefix((ids.count - 1) * model.vocabSize))
        reports.append([
            "label": label, "tokens": ids.map(Int.init), "positionErrors": prefixErrors,
            "maxRawLogitPrefixDifference": prefixErrors.max() ?? 0,
            "maxSegmentedDifference": maxDiff(all, segmented),
            "futureTokenLeakage": maxDiff(Array(all.prefix(prior.count)), prior),
            "wholeOutputShape": whole.shape, "wholeOutputDType": String(describing: whole.dtype),
        ])
    }

    // Independent shifted-target and answer-mask arithmetic using the same logits.
    let ids = [Int32(ByteEncoder.resetTokenId)] + Array("ABABABACAB".utf8).map(Int32.init)
    let input = MLXArray(ids).reshaped([1, ids.count])
    let (z, _) = model.forwardSequenceCanonical(
        tokens: MLXArray(Array(ids.dropLast())).reshaped([1, ids.count - 1]), isDocumentStart: true)
    let logits = raw(z)
    let per = (0..<(ids.count - 1)).map { t -> Double in
        let row = Array(logits[(t * model.vocabSize)..<((t + 1) * model.vocabSize)])
        return nll(row, Int(ids[t + 1]))
    }
    let manual = per.reduce(0, +) / Double(per.count)
    let auto = Double(raw(model.canonicalLoss(tokens: input, isDocumentStart: true))[0])
    var mask = [Float](repeating: 0, count: ids.count)
    for t in 1..<ids.count where t % 2 == 1 { mask[t] = 1 }
    let maskArray = MLXArray(mask).reshaped([1, ids.count])
    let masked = Double(raw(model.canonicalLoss(tokens: input, lossMask: maskArray, isDocumentStart: true))[0])
    let manualMasked = (1..<ids.count).filter { mask[$0] > 0 }.map { per[$0 - 1] }.reduce(0, +) /
        Double(mask.filter { $0 > 0 }.count)
    let original = model.wFinalOut
    let vg = valueAndGrad({ (weights: [MLXArray]) -> [MLXArray] in
        model.wFinalOut = weights[0]
        return [model.canonicalLoss(tokens: input, lossMask: maskArray, isDocumentStart: true)]
    }, argumentNumbers: [0])
    let (_, gradients) = vg([original])
    let gradRaw = raw(gradients[0])
    let index = gradRaw.indices.max(by: { abs(gradRaw[$0]) < abs(gradRaw[$1]) }) ?? 0
    let automatic = Double(gradRaw[index])
    let values = original.asArray(Float.self)
    let epsilon: Float = 0.01
    var plus = values, minus = values
    plus[index] += epsilon; minus[index] -= epsilon
    model.wFinalOut = MLXArray(plus).reshaped(original.shape)
    let plusLoss = Double(raw(model.canonicalLoss(tokens: input, lossMask: maskArray, isDocumentStart: true))[0])
    model.wFinalOut = MLXArray(minus).reshaped(original.shape)
    let minusLoss = Double(raw(model.canonicalLoss(tokens: input, lossMask: maskArray, isDocumentStart: true))[0])
    model.wFinalOut = original
    let finiteDifference = (plusLoss - minusLoss) / (2 * Double(epsilon))
    let gradientError = abs(automatic - finiteDifference) / max(1e-5, abs(finiteDifference))
    let reference = doubleReference()
    let matrixReference = doubleMatrixReference()
    let prefixMax = reports.map { $0["maxRawLogitPrefixDifference"] as! Double }.max() ?? 0
    let segmentedMax = reports.map { $0["maxSegmentedDifference"] as! Double }.max() ?? 0
    let futureMax = reports.map { $0["futureTokenLeakage"] as! Double }.max() ?? 0
    let rmsRef = reference["maxAbs"] as? Double ?? .infinity
    let matrixRef = matrixReference["finalMatrixMaxAbs"] as? Double ?? .infinity
    let retrievalRef = matrixReference["retrievalMaxAbs"] as? Double ?? .infinity
    return [
        "suites": reports, "maximumRawPrefixDifference": prefixMax,
        "maximumSegmentationDifference": segmentedMax, "maximumFutureLeakage": futureMax,
        "manualShiftedNLL": manual, "canonicalLossNLL": auto,
        "shiftedNLLError": abs(manual - auto),
        "manualMaskedNLL": manualMasked, "canonicalMaskedNLL": masked,
        "maskedNLLError": abs(manualMasked - masked),
        "gradientWeightFlatIndex": index, "autodiffGradient": automatic,
        "finiteDifferenceGradient": finiteDifference, "gradientRelativeError": gradientError,
        "doubleRMSReference": reference, "doubleMatrixReference": matrixReference,
        "elapsedSeconds": Date().timeIntervalSince(started),
        "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
        "gateA2MathChecksPass": prefixMax <= 0.02 && segmentedMax <= 0.02 && futureMax <= 1e-4 &&
            abs(manual - auto) <= 1e-4 && abs(manualMasked - masked) <= 1e-4 && gradientError <= 0.05 &&
            rmsRef <= 1e-5 && matrixRef <= 1e-6 && retrievalRef <= 1e-5,
    ]
}

func canonicalSpeed(_ model: PFUnifiedNeuralArchitectureV2_10M) -> [String: Any] {
    let prompt = [Int32(ByteEncoder.resetTokenId)] + Array("Ali'nin kedisi mavidir.\nSoru: Ali'nin kedisi ne renktir?\nYanıt: ".utf8).map(Int32.init)
    var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
    var current: [Float] = []
    let start = Date()
    for id in prompt {
        let (z, next, _, _, _) = model.forwardStep(tokenID: id, state: state, computeEntropy: false)
        current = raw(z)
        state = next
    }
    var generated: [Int32] = []
    for _ in 0..<64 {
        let nextID = Int32(current.indices.max(by: { current[$0] < current[$1] }) ?? 0)
        generated.append(nextID)
        let (z, next, _, _, _) = model.forwardStep(tokenID: nextID, state: state, computeEntropy: false)
        current = raw(z)
        state = next
    }
    let elapsed = Date().timeIntervalSince(start)
    return ["promptTokens": prompt.count, "generatedTokenIds": generated.map(Int.init),
            "generatedUTF8": String(decoding: generated.compactMap { $0 < 256 ? UInt8($0) : nil }, as: UTF8.self),
            "generatedBytes": 64, "totalSeconds": elapsed, "generatedBytesPerSecond": 64 / elapsed,
            "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
            "timeGatePass": elapsed <= 30, "memoryGatePass": MemoryTracker.peakResidentMemoryBytes() < 22_000_000_000]
}
