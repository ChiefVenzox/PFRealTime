import Foundation
import MLX
import PFByteEngine
import PFNeural

private func relativeState(_ a: MLXArray, _ b: MLXArray) -> Double {
    normOf(a - b) / max(normOf(a) + normOf(b), 1e-12)
}

private func stateDistance(_ a: ProbeStep, _ b: ProbeStep) -> [String: Double] {
    var result: [String: Double] = [:]
    for key in a.state.keys.sorted() {
        if let x = a.state[key], let y = b.state[key] { result[key] = relativeState(x, y) }
    }
    let raw = zip(a.logits, b.logits).map { abs(Double($0) - Double($1)) }.max() ?? 0
    result["maxRawLogitDifference"] = raw
    return result
}

private func endByte(_ text: String, range: Range<String.Index>) -> Int {
    text[..<range.upperBound].utf8.count
}

private func capturePositions(_ example: SemanticRecord,
                              pair: DynamicEpisodePair) -> [String: Int] {
    let label = example.language == "tr" ? "Bağlam: " : "Context: "
    let base = 1 + label.utf8.count
    let context = example.context
    var positions: [String: Int] = ["afterContext": base + context.utf8.count,
                                    "answerBoundary": example.prefix.count]
    if let range = context.range(of: pair.targetEntity) {
        positions["afterEntity"] = base + endByte(context, range: range)
    }
    if let range = context.range(of: pair.otherEntity) {
        positions["afterOtherEntity"] = base + endByte(context, range: range)
    }
    let colorRanges = pair.colors.flatMap { color -> [Range<String.Index>] in
        var found: [Range<String.Index>] = []
        var search = context.startIndex..<context.endIndex
        while let next = context.range(of: color, range: search) {
            found.append(next)
            search = next.upperBound..<context.endIndex
        }
        return found
    }
    let colorEnds = colorRanges.map { base + endByte(context, range: $0) }.sorted()
    if let first = colorEnds.first { positions["afterAttribute"] = first }
    if let last = colorEnds.last, last != colorEnds.first { positions["afterLastAttributeOrUpdate"] = last }
    return positions
}

private func capture(_ model: PFUnifiedNeuralArchitectureV2_10M,
                     example: SemanticRecord, pair: DynamicEpisodePair) -> [String: ProbeStep] {
    let positions = capturePositions(example, pair: pair)
    var result: [String: ProbeStep] = [:]
    var state: [String: MLXArray]? = nil
    for (index, token) in example.prefix.enumerated() {
        let next = probeStep(model, token: token, state: state)
        state = next.state
        for (name, position) in positions where position == index + 1 { result[name] = next }
    }
    return result
}

private func masked(_ state: [String: MLXArray]?, condition: String) -> [String: MLXArray]? {
    guard var value = state else { return nil }
    let names: [String]
    switch condition {
    case "zeroTemporal": names = ["sFast", "sMid", "sPhrase", "sSlow", "sUltra"]
    case "zeroMatrix": names = ["matrixMem"]
    case "zeroState": names = Array(value.keys)
    default: names = []
    }
    for name in names {
        if let tensor = value[name] { value[name] = MLXArray.zeros(tensor.shape) }
    }
    return value
}

private func generateMasked(_ model: PFUnifiedNeuralArchitectureV2_10M,
                            _ example: SemanticRecord, condition: String) -> String {
    var state: [String: MLXArray]? = nil
    var step: ProbeStep? = nil
    for token in example.prefix {
        step = probeStep(model, token: token, state: masked(state, condition: condition))
        state = step!.state
    }
    var bytes: [UInt8] = []
    for _ in 0..<24 {
        let choice = Int32(step!.logits.indices.max { step!.logits[$0] < step!.logits[$1] } ?? 0)
        if choice == 10 || choice >= 256 { break }
        bytes.append(UInt8(choice))
        step = probeStep(model, token: choice, state: masked(step!.state, condition: condition))
    }
    return String(decoding: bytes, as: UTF8.self)
}

func runR3StateAudit(arm: String, seed: UInt64, steps: Int) throws {
    let model = try loadR3Candidate(arm: arm, seed: seed, steps: steps)
    let pairs = [EpisodeFamily.basic, .replacement, .selectiveUpdate, .correction]
        .flatMap { family in
            ["en", "tr"].flatMap { language in
                PFDynamicRelationalEpisodeEngine.developmentPairs(
                    partition: .iidDevelopment, language: language, family: family, count: 2)
            }
        }
    var states: [[String: Any]] = []
    var interventions: [[String: Any]] = []
    for pair in pairs {
        let a = capture(model, example: pair.left, pair: pair)
        let b = capture(model, example: pair.right, pair: pair)
        for name in ["afterEntity", "afterAttribute", "afterOtherEntity",
                     "afterLastAttributeOrUpdate", "afterContext", "answerBoundary"] {
            if let left = a[name], let right = b[name] {
                states.append(["pairID": pair.pairID, "family": pair.family.rawValue,
                               "language": pair.left.language, "boundary": name,
                               "relativeDistances": stateDistance(left, right)])
            }
        }
        for (side, captured) in [("A", a), ("B", b)] {
            if let before = captured["afterAttribute"],
               let afterOther = captured["afterOtherEntity"] {
                states.append(["pairID": pair.pairID, "family": pair.family.rawValue,
                               "language": pair.left.language, "boundary": "within\(side)AfterOtherEntity",
                               "relativeDistances": stateDistance(before, afterOther)])
            }
            if [.replacement, .selectiveUpdate, .correction].contains(pair.family),
               let before = captured["afterAttribute"],
               let updated = captured["afterLastAttributeOrUpdate"] {
                states.append(["pairID": pair.pairID, "family": pair.family.rawValue,
                               "language": pair.left.language, "boundary": "within\(side)AfterUpdate",
                               "relativeDistances": stateDistance(before, updated)])
            }
        }
        guard let contextA = a["afterContext"], let contextB = b["afterContext"] else { continue }
        let cutA = capturePositions(pair.left, pair: pair)["afterContext"]!
        let cutB = capturePositions(pair.right, pair: pair)["afterContext"]!
        let suffixA = Array(pair.left.prefix.dropFirst(cutA))
        let suffixB = Array(pair.right.prefix.dropFirst(cutB))
        let swappedA = probePrefix(model, tokens: suffixA, start: contextB.state)
        let swappedB = probePrefix(model, tokens: suffixB, start: contextA.state)
        let zeroA = probePrefix(model, tokens: suffixA, start: model.resetOpaqueState(batchSize: 1))
        let zeroB = probePrefix(model, tokens: suffixB, start: model.resetOpaqueState(batchSize: 1))
        for (condition, left, right) in [
            ("matchedStateExchange", swappedA, swappedB),
            ("zeroStateAtQuestion", zeroA, zeroB)] {
            interventions.append(["pairID": pair.pairID, "family": pair.family.rawValue,
                                  "language": pair.left.language, "condition": condition,
                                  "generatedA": greedy(model, boundary: left, terminator: 10, maxBytes: 24),
                                  "generatedB": greedy(model, boundary: right, terminator: 10, maxBytes: 24),
                                  "expectedA": pair.left.answer, "expectedB": pair.right.answer,
                                  "firstByteLogitDifference": stateDistance(left, right)["maxRawLogitDifference"]!])
        }
        for condition in ["normal", "zeroTemporal", "zeroMatrix", "zeroState"] {
            let ga = generateMasked(model, pair.left, condition: condition)
            let gb = generateMasked(model, pair.right, condition: condition)
            interventions.append(["pairID": pair.pairID, "family": pair.family.rawValue,
                                  "language": pair.left.language, "condition": condition,
                                  "generatedA": ga, "generatedB": gb,
                                  "expectedA": pair.left.answer, "expectedB": pair.right.answer,
                                  "bothCorrect": normalized(ga, language: pair.left.language) == normalized(pair.left.answer, language: pair.left.language) &&
                                      normalized(gb, language: pair.right.language) == normalized(pair.right.answer, language: pair.right.language)])
        }
    }
    try writeJSON(["arm": arm, "seed": seed, "steps": steps,
                   "samplePairCount": pairs.count, "stateBoundaries": states,
                   "interventions": interventions,
                   "deltaReadAblation": "not applicable: selected lineage is V2 matrix memory, not V3 Delta",
                   "deltaWriteAblation": "not applicable: selected lineage is V2 matrix memory, not V3 Delta",
                   "caveat": "State distance alone is not semantic understanding; causal generations and shortcut controls are separate"],
                  "state_audit_\(arm)_seed\(seed)_steps\(steps).json")
}
