import Foundation
import MLX
import PFByteEngine
import PFNeural
import PFTraining

private struct FactPair {
    let id: String
    let language: String
    let subject: String
    let left: String
    let right: String
    let question: String
}

private let factPairs: [FactPair] = [
    .init(id: "en-blue-green", language: "en", subject: "Ali's cat is ", left: "blue", right: "green",
          question: "What color is Ali's cat? Answer with one color."),
    .init(id: "tr-mavi-yesil", language: "tr", subject: "Ali'nin kedisi ", left: "mavi", right: "yeşil",
          question: "Ali'nin kedisi ne renk? Tek renk yaz."),
    .init(id: "en-red-rose-shared-prefix", language: "en", subject: "Mira's cup is ", left: "red", right: "rose",
          question: "What color is Mira's cup? Answer with one color.")
]

private let stateNames = ["sFast", "sMid", "sPhrase", "sSlow", "sUltra"]
private let distanceSchedule = [0, 16, 64, 128, 256, 512, 1024]
private let boundaryNames = ["beforeFact", "afterAttribute", "afterContext", "afterDistractors", "afterQuestion", "answerBoundary"]

private func filler(_ count: Int) -> String {
    let phrase = " Quiet fields and low clouds."
    return String(String(repeating: phrase, count: count / phrase.utf8.count + 1).prefix(count))
}

private func bytes(_ value: String) -> [Int32] { value.utf8.map(Int32.init) }

private func segments(_ pair: FactPair, _ answer: String, distance: Int, lineage: String) -> [(String, [Int32])] {
    let tr = pair.language == "tr"
    let contextStart = tr ? "Bağlam: " : "Context: "
    let question = tr ? "\nSoru: \(pair.question)\n" : "\nQuestion: \(pair.question)\n"
    let prefix: [Int32]
    let ending: [Int32]
    if lineage == "V3" {
        prefix = [PFDialogueControlTokens.docResetToken] +
            PFLanguageConditioningEngine.prefixTokens(for: pair.language) +
            [PFDialogueControlTokens.userTurnToken] + bytes(contextStart)
        ending = [PFDialogueControlTokens.assistantTurnToken]
    } else {
        prefix = [Int32(ByteEncoder.resetTokenId)] + bytes(contextStart)
        ending = bytes(tr ? "Yanıt: " : "Answer: ")
    }
    return [("beforeFact", prefix), ("subject", bytes(pair.subject)),
            ("afterAttribute", bytes(answer)), ("afterContext", bytes(tr ? " renktedir." : "."))]
        + [("afterDistractors", bytes(filler(distance))), ("afterQuestion", bytes(question)),
           ("answerBoundary", ending)]
}

private struct Captured {
    let step: ProbeStep
    let features: [String: [Float]]
    let gates: [String: Double]
    let reconstructionError: Double
}

private struct Trace {
    let stages: [(String, [Int32])]
    let captured: [String: Captured]
    func suffix(after name: String) -> [Int32] {
        guard let index = stages.firstIndex(where: { $0.0 == name }) else { return [] }
        return stages.dropFirst(index + 1).flatMap(\.1)
    }
}

private func mean(_ array: MLXArray) -> Double {
    eval(array)
    let values = array.asArray(Float.self)
    return values.reduce(0.0) { $0 + Double($1) } / Double(max(values.count, 1))
}

private func vector(_ array: MLXArray) -> [Float] { eval(array); return array.asArray(Float.self) }
private func l2(_ array: MLXArray) -> MLXArray {
    array / maximum(sqrt((array * array).sum(axis: -1, keepDims: true) + 1e-6), MLXArray(Float(1e-3)))
}

private func featureCapture(_ model: any PFUnifiedArchitectureModeling,
                            token: Int32, prior: [String: MLXArray]?, step: ProbeStep) -> Captured {
    let x: MLXArray
    let memOut: MLXArray
    let h1: MLXArray, h2: MLXArray, h3: MLXArray
    let key: MLXArray, query: MLXArray, retrieved: MLXArray
    var gates: [String: Double] = [:]
    if let m = model as? PFUnifiedNeuralArchitectureV2_10M {
        x = m.embedding[Int(token)].reshaped([1, m.embeddingDim])
        let state = token == Int32(ByteEncoder.resetTokenId) ? m.memoryV6.initialMemoryState() : m.unpackState(prior)
        memOut = m.memoryV6.step(x: x, state: state).output
        let next = m.unpackState(step.state)
        key = tanh(matmul(x, m.memoryV6.wKey))
        query = tanh(matmul(x, m.memoryV6.wQuery)) / sqrt(Float(m.memoryV6.keyDim))
        retrieved = matmul(query.reshaped([1, 1, m.memoryV6.keyDim]), next.matrixMem).reshaped([1, m.memoryV6.valDim])
        let ctx1 = tanh(matmul(memOut, m.wMemToStage1)) * m.gateStage1
        h1 = maximum(matmul(x, m.wStage1) + m.bStage1 + ctx1, MLXArray(Float(0)))
        let ctx2 = tanh(matmul(memOut, m.wMemToStage2)) * m.gateStage2
        h2 = maximum(matmul(h1, m.wStage1To2) + m.bStage1To2 + ctx2, MLXArray(Float(0)))
        let ctx3 = matmul(tanh(matmul(memOut, m.wMemCtxBottleneck)), m.wCtxToStage3) * m.gateStage3
        h3 = maximum(matmul(h2, m.wStage2To3) + m.bStage2To3 + ctx3, MLXArray(Float(0)))
        gates["writeMean"] = mean(sigmoid(matmul(x, m.memoryV6.wWriteGate) + m.memoryV6.bWriteGate))
        gates["eraseMean"] = mean(sigmoid(matmul(x, m.memoryV6.wEraseGate) + m.memoryV6.bEraseGate))
        gates["readQueryNorm"] = normOf(query)
        gates["readGate"] = Double.nan // V2 has no separate learned read gate.
        gates["fastRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV6.wR_fast) + m.memoryV6.bR_fast)))
        gates["midRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV6.wR_mid) + m.memoryV6.bR_mid + matmul(next.sFast, m.memoryV6.wFastToMid))))
        gates["phraseRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV6.wR_phrase) + m.memoryV6.bR_phrase + matmul(next.sMid, m.memoryV6.wMidToPhrase))))
        gates["slowRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV6.wR_slow) + m.memoryV6.bR_slow + matmul(next.sMid, m.memoryV6.wMidToSlow) + matmul(next.sPhrase, m.memoryV6.wPhraseToSlow))))
        gates["ultraRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV6.wR_ultra) + m.memoryV6.bR_ultra + matmul(next.sSlow, m.memoryV6.wSlowToUltra))))
    } else {
        let m = model as! PFUnifiedNeuralArchitectureV3_10M_Delta
        x = m.embedding[Int(token)].reshaped([1, m.embeddingDim])
        let state = token == Int32(ByteEncoder.resetTokenId) ? m.memoryV3.initialMemoryState() : m.unpackState(prior, batchSize: 1)
        memOut = m.memoryV3.step(x: x, state: state).output
        let next = m.unpackState(step.state, batchSize: 1)
        let summary = (next.sFast + next.sMid + next.sPhrase) / Float(3)
        key = l2(matmul(x, m.memoryV3.wKey) + matmul(summary, m.memoryV3.wCtxKey) + m.memoryV3.bKey)
        query = l2(matmul(x, m.memoryV3.wQuery) + matmul(summary, m.memoryV3.wCtxQuery) + m.memoryV3.bQuery)
        retrieved = matmul(next.deltaMem, query.reshaped([1, m.memoryV3.keyDim, 1])).reshaped([1, m.memoryV3.valDim])
        h1 = maximum(matmul(x, m.wStage1) + m.bStage1 + m.gateStage1 * tanh(matmul(memOut, m.wMemToStage1)), MLXArray(Float(0)))
        h2 = maximum(matmul(h1, m.wStage1To2) + m.bStage1To2 + m.gateStage2 * tanh(matmul(memOut, m.wMemToStage2)), MLXArray(Float(0)))
        let ctx3 = matmul(tanh(matmul(memOut, m.wMemCtxBottleneck)), m.wCtxToStage3)
        h3 = maximum(matmul(h2, m.wStage2To3) + m.bStage2To3 + m.gateStage3 * ctx3, MLXArray(Float(0)))
        gates["writeMean"] = mean(sigmoid(matmul(x, m.memoryV3.wBetaGate) + m.memoryV3.bBetaGate) * m.memoryV3.betaMax)
        gates["readGateMean"] = mean(m.memoryV3.deltaPathwayGate) * Double(m.memoryV3.pathwayInterpolationAlpha)
        gates["readQueryNorm"] = normOf(query)
        gates["fastRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV3.wR_fast) + m.memoryV3.bR_fast)))
        gates["midRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV3.wR_mid) + m.memoryV3.bR_mid + matmul(next.sFast, m.memoryV3.wFastToMid))))
        gates["phraseRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV3.wR_phrase) + m.memoryV3.bR_phrase + matmul(next.sMid, m.memoryV3.wMidToPhrase))))
        gates["slowRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV3.wR_slow) + m.memoryV3.bR_slow + matmul(next.sMid, m.memoryV3.wMidToSlow) + matmul(next.sPhrase, m.memoryV3.wPhraseToSlow))))
        gates["ultraRetentionMean"] = mean(sigmoid(-(matmul(x, m.memoryV3.wR_ultra) + m.memoryV3.bR_ultra + matmul(next.sSlow, m.memoryV3.wSlowToUltra))))
    }
    let features: [String: [Float]] = ["sFast": vector(step.state["sFast"]!), "sMid": vector(step.state["sMid"]!),
                                      "sPhrase": vector(step.state["sPhrase"]!), "sSlow": vector(step.state["sSlow"]!),
                                      "sUltra": vector(step.state["sUltra"]!),
                                      "matrix": vector(step.state[step.state.keys.contains("matrixMem") ? "matrixMem" : "deltaMem"]!),
                                      "key": vector(key), "query": vector(query), "readout": vector(retrieved),
                                      "h1": vector(h1), "h2": vector(h2), "h3": vector(h3),
                                      "hidden": vector(step.hidden), "logits": step.logits]
    // The independent diagnostic stage reconstruction must agree with the model's returned hidden vector.
    let fused = concatenated([h3, memOut], axis: -1)
    let avg = fused.mean(axis: -1, keepDims: true)
    let variance = ((fused - avg) * (fused - avg)).mean(axis: -1, keepDims: true)
    let gamma: MLXArray, beta: MLXArray
    if let m = model as? PFUnifiedNeuralArchitectureV2_10M { gamma = m.lnGamma; beta = m.lnBeta }
    else { let m = model as! PFUnifiedNeuralArchitectureV3_10M_Delta; gamma = m.lnGamma; beta = m.lnBeta }
    let independent = ((fused - avg) / sqrt(variance + Float(1e-5))) * gamma + beta
    let reconstructed = vector(independent)
    let error = zip(reconstructed, features["hidden"]!).map { abs(Double($0) - Double($1)) }.max() ?? 0
    gates = gates.filter { $0.value.isFinite }
    return Captured(step: step, features: features, gates: gates, reconstructionError: error)
}

private func trace(_ model: any PFUnifiedArchitectureModeling, pair: FactPair,
                   answer: String, distance: Int, lineage: String) -> Trace {
    let stages = segments(pair, answer, distance: distance, lineage: lineage)
    var state: [String: MLXArray]? = nil
    var latest: ProbeStep? = nil
    var latestCapture: Captured? = nil
    var captures: [String: Captured] = [:]
    for (name, tokens) in stages {
        for (index, token) in tokens.enumerated() {
            let prior = state
            latest = probeStep(model, token: token, state: state)
            state = latest!.state
            if index == tokens.count - 1 && boundaryNames.contains(name) {
                latestCapture = featureCapture(model, token: token, prior: prior, step: latest!)
            }
        }
        if let latestCapture, boundaryNames.contains(name) { captures[name] = latestCapture }
    }
    return Trace(stages: stages, captured: captures)
}

private func featureMetrics(_ a: [Float], _ b: [Float]) -> [String: Double] {
    precondition(a.count == b.count)
    var na = 0.0, nb = 0.0, diff = 0.0, dot = 0.0, va = 0.0, vb = 0.0
    let meanA = a.reduce(0.0) { $0 + Double($1) } / Double(max(a.count, 1))
    let meanB = b.reduce(0.0) { $0 + Double($1) } / Double(max(b.count, 1))
    for (x, y) in zip(a, b) {
        let xx = Double(x), yy = Double(y)
        na += xx * xx; nb += yy * yy; diff += (xx - yy) * (xx - yy); dot += xx * yy
        va += (xx - meanA) * (xx - meanA); vb += (yy - meanB) * (yy - meanB)
    }
    let nA = sqrt(na), nB = sqrt(nb)
    return ["relativeDistance": sqrt(diff) / max(nA + nB, 1e-12),
            "cosineDistance": 1 - dot / max(nA * nB, 1e-12),
            "activationVarianceA": va / Double(max(a.count, 1)),
            "activationVarianceB": vb / Double(max(b.count, 1))]
}

private func stableRank(_ samples: [[Float]]) -> Double {
    guard samples.count > 1 else { return 0 }
    let width = samples[0].count
    let mean = (0..<width).map { col in samples.reduce(0.0) { $0 + Double($1[col]) } / Double(samples.count) }
    let centered = samples.map { row in row.enumerated().map { Double($0.element) - mean[$0.offset] } }
    var trace = 0.0, squared = 0.0
    for i in centered.indices {
        for j in centered.indices {
            let dot = zip(centered[i], centered[j]).reduce(0.0) { $0 + $1.0 * $1.1 }
            if i == j { trace += dot }
            squared += dot * dot
        }
    }
    return squared > 0 ? trace * trace / squared : 0
}

private func probeFrom(_ model: any PFUnifiedArchitectureModeling, captured: Captured,
                       state: [String: MLXArray], suffix: [Int32]) -> ProbeStep {
    if suffix.isEmpty { return ProbeStep(logits: captured.step.logits, state: state, hidden: captured.step.hidden) }
    return probePrefix(model, tokens: suffix, start: state)
}

private func interventionRow(_ model: any PFUnifiedArchitectureModeling, pair: FactPair,
                             recipient: Trace, donor: Trace, unrelated: Trace,
                             boundary: String, condition: String, distance: Int,
                             lineage: String, recipientIsLeft: Bool) -> [String: Any] {
    let source = recipient.captured[boundary]!
    let other = donor.captured[boundary]!
    let unrelatedState = unrelated.captured[boundary]!.step.state
    var state = source.step.state
    let matrixName = lineage == "V2" ? "matrixMem" : "deltaMem"
    if condition == "full" { state = other.step.state }
    else if condition == "zero" { state = model.resetOpaqueState(batchSize: 1) }
    else if condition == "unrelated" { state = unrelatedState }
    else if condition == "matrix" { state[matrixName] = other.step.state[matrixName] }
    else if stateNames.contains(condition) { state[condition] = other.step.state[condition] }
    let finish = probeFrom(model, captured: source, state: state, suffix: recipient.suffix(after: boundary))
    let terminator: Int32 = lineage == "V2" ? 10 : Int32(ByteEncoder.eosTokenId)
    let expected = recipientIsLeft ? pair.left : pair.right
    let alternative = recipientIsLeft ? pair.right : pair.left
    let first = firstDifferentBytes(expected, alternative, terminator: terminator)
    let decision = first.common.isEmpty ? finish : probePrefix(model, tokens: first.common, start: finish.state)
    let pa = exp(logProbability(decision.logits, first.a))
    let pb = exp(logProbability(decision.logits, first.b))
    return ["lineage": lineage, "pair": pair.id, "language": pair.language,
            "distance": distance, "boundary": boundary, "condition": condition,
            "direction": recipientIsLeft ? "A_with_B_donor" : "B_with_A_donor",
            "expected": expected, "alternative": alternative,
            "expectedLogScore": teacherScore(model, boundary: finish, answer: expected, terminator: terminator),
            "alternativeLogScore": teacherScore(model, boundary: finish, answer: alternative, terminator: terminator),
            "firstDifferenceByteIndex": first.common.count,
            "expectedByteProbability": pa, "alternativeByteProbability": pb,
            "generated": greedy(model, boundary: finish, terminator: terminator)]
}

func runCausalStateAudit() throws {
    let v2 = try loadV2()
    let v3 = try loadV3()
    var separabilityRows: [[String: Any]] = []
    var interventionRows: [[String: Any]] = []
    var ranks: [[String: Any]] = []
    for (lineage, model) in [("V2", v2 as any PFUnifiedArchitectureModeling),
                             ("V3", v3 as any PFUnifiedArchitectureModeling)] {
        var rankSamples: [String: [[Float]]] = [:]
        for pair in factPairs {
            for distance in distanceSchedule {
                let a = trace(model, pair: pair, answer: pair.left, distance: distance, lineage: lineage)
                let b = trace(model, pair: pair, answer: pair.right, distance: distance, lineage: lineage)
                let term: Int32 = lineage == "V2" ? 10 : Int32(ByteEncoder.eosTokenId)
                let first = firstDifferentBytes(pair.left, pair.right, terminator: term)
                for boundary in boundaryNames {
                    let aa = a.captured[boundary]!, bb = b.captured[boundary]!
                    var metrics: [String: [String: Double]] = [:]
                    for name in aa.features.keys.sorted() {
                        metrics[name] = featureMetrics(aa.features[name]!, bb.features[name]!)
                    }
                    let answerA = a.captured["answerBoundary"]!.step
                    let answerB = b.captured["answerBoundary"]!.step
                    let diff = first.common.isEmpty ? answerA : probePrefix(model, tokens: first.common, start: answerA.state)
                    let diffB = first.common.isEmpty ? answerB : probePrefix(model, tokens: first.common, start: answerB.state)
                    separabilityRows.append(["lineage": lineage, "pair": pair.id, "language": pair.language,
                                             "distance": distance, "boundary": boundary,
                                             "components": metrics, "gatesA": aa.gates, "gatesB": bb.gates,
                                             "independentStageReconstructionError": max(aa.reconstructionError, bb.reconstructionError),
                                             "answerBoundaryLogitSeparationA": Double(diff.logits[Int(first.a)] - diff.logits[Int(first.b)]),
                                             "answerBoundaryLogitSeparationB": Double(diffB.logits[Int(first.b)] - diffB.logits[Int(first.a)])])
                }
                if distance == 0 {
                    for name in ["sFast", "sMid", "sPhrase", "sSlow", "sUltra", "matrix", "key", "query", "h1", "h2", "h3", "logits"] {
                        rankSamples[name, default: []].append(a.captured["answerBoundary"]!.features[name]!)
                        rankSamples[name, default: []].append(b.captured["answerBoundary"]!.features[name]!)
                    }
                }
                if (distance == 0 || distance == 128) && pair.id != "en-red-rose-shared-prefix" {
                    let otherPair = factPairs[2]
                    let unrelated = trace(model, pair: otherPair, answer: otherPair.left, distance: distance, lineage: lineage)
                    for boundary in ["afterAttribute", "afterContext", "afterDistractors", "afterQuestion"] {
                        for direction in [true, false] {
                            for condition in ["baseline", "same", "unrelated", "zero", "sFast", "sMid", "sPhrase", "sSlow", "sUltra", "matrix", "full"] {
                                interventionRows.append(interventionRow(model, pair: pair,
                                                                        recipient: direction ? a : b,
                                                                        donor: direction ? b : a,
                                                                        unrelated: unrelated, boundary: boundary,
                                                                        condition: condition, distance: distance,
                                                                        lineage: lineage, recipientIsLeft: direction))
                            }
                        }
                    }
                }
            }
            print("\(lineage) state pair \(pair.id) complete")
        }
        for (name, samples) in rankSamples {
            ranks.append(["lineage": lineage, "component": name, "sampleCount": samples.count,
                          "centeredStableRank": stableRank(samples)])
        }
    }
    try writeJSON(["referenceV2Step": 294860, "referenceV3Step": 179082, "rows": separabilityRows,
                   "effectiveRank": ranks, "interpretationRule": "State differences alone do not establish semantic learning"],
                  "state_separability.json")
    try writeJSON(["rows": interventionRows,
                   "controlDefinition": "same-state uses recipient state; full-state and component swaps use contradictory donor; unrelated uses a separate entity; zero uses model initial state. All suffixes and weights are unchanged.",
                   "contextKeyQuerySwap": "Not independently applicable: key and query are transient projections of the current input and memory summary, not entries in the persistent recurrent state. Their activations are measured in state_separability.json; full-state swaps test their upstream memory dependence.",
                   "answerBoundaryIntervention": "The afterQuestion swap is propagated through the unchanged answer marker to the answer boundary. A direct swap after the marker has no next causal token at which to recompute its existing output logits.",
                   "generationRule": "Unconstrained greedy generation starts at the answer boundary with no oracle answer prefix"],
                  "causal_state_interventions.json")
}

func runReadoutSweep() throws {
    let model = try loadV3()
    var rows: [[String: Any]] = []
    for alpha in [Float(0), 0.5, 1] {
        model.memoryV3.pathwayInterpolationAlpha = alpha
        for pair in factPairs.prefix(2) {
            for distance in [0, 128, 1024] {
                let a = trace(model, pair: pair, answer: pair.left, distance: distance, lineage: "V3")
                let b = trace(model, pair: pair, answer: pair.right, distance: distance, lineage: "V3")
                let first = firstDifferentBytes(pair.left, pair.right,
                                                terminator: Int32(ByteEncoder.eosTokenId))
                let left = a.captured["answerBoundary"]!.step
                let right = b.captured["answerBoundary"]!.step
                let la = first.common.isEmpty ? left : probePrefix(model, tokens: first.common, start: left.state)
                let rb = first.common.isEmpty ? right : probePrefix(model, tokens: first.common, start: right.state)
                let generatedA = greedy(model, boundary: left, terminator: Int32(ByteEncoder.eosTokenId))
                let generatedB = greedy(model, boundary: right, terminator: Int32(ByteEncoder.eosTokenId))
                rows.append(["alpha": alpha, "pair": pair.id, "language": pair.language,
                             "distractorBytes": distance,
                             "marginA": Double(la.logits[Int(first.a)] - la.logits[Int(first.b)]),
                             "marginB": Double(rb.logits[Int(first.b)] - rb.logits[Int(first.a)]),
                             "generatedA": generatedA, "generatedB": generatedB,
                             "bothCorrect": normalized(generatedA, language: pair.language) == normalized(pair.left, language: pair.language) &&
                                 normalized(generatedB, language: pair.language) == normalized(pair.right, language: pair.language)])
            }
        }
    }
    model.memoryV3.pathwayInterpolationAlpha = 1
    try writeJSON(["rows": rows, "parameterCountUnchanged": true,
                   "interpretation": "Existing read-path interpolation only; changes in logits or likelihood do not count as autonomous semantic success"],
                  "readout_gain_sweep.json")
}
