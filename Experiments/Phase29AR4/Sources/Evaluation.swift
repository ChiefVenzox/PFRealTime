import Foundation
import MLX
import PFByteEngine

func runR4Evaluation(mode: String, seed: UInt64, steps: Int) throws {
    let model = try r4LoadCandidate(mode: mode, seed: seed, steps: steps)
    let categories: [(String, UInt64, Int)] = [
        ("train", seed, 1), ("iid", 291501, 1),
        ("composition", 291502, 1), ("unseen", 291503, 1),
        ("template", 291504, 1), ("selective", 291505, 4),
    ]
    var results: [String: Any] = [:]
    for (partition, episodeSeed, level) in categories {
        let pairs = (0..<200).map { R4EpisodeEngine.pair(seed: episodeSeed, index: $0,
                                                        partition: partition, level: level) }
        let measured = r4PairEval(model, pairs: pairs, raw: true)
        results[partition] = measured
        for lang in ["en", "tr"] {
            let rows = (measured["rows"] as! [[String: Any]]).filter { $0["language"] as? String == lang }
            let hits = rows.filter { $0["bothCorrect"] as? Bool == true }.count
            let individual = rows.reduce(0) { sum, row in
                sum + ((row["generatedLeft"] as? String) == (row["expectedLeft"] as? String) ? 1 : 0) +
                    ((row["generatedRight"] as? String) == (row["expectedRight"] as? String) ? 1 : 0)
            }
            results["\(partition)_\(lang)"] = ["pairCount": rows.count,
                                                   "bothCorrectPairs": hits,
                                                   "individualCorrect": individual,
                                                   "bothCorrectWilson95": r4Wilson(hits, rows.count),
                                                   "identicalOutputPairs": rows.filter {
                                                       ($0["generatedLeft"] as? String) == ($0["generatedRight"] as? String)
                                                   }.count]
        }
        print("R4 evaluation \(mode) \(steps) \(partition) complete")
        fflush(stdout)
    }
    try r4Write(["mode": mode, "seed": seed, "steps": steps,
                 "categories": results, "lockedTestEvaluated": false,
                 "freeGenerationOnlyForSemanticScore": true,
                 "selection": "Frozen 100/400/1000 screen; no locked test"],
                "evaluation_\(mode)_seed\(seed)_steps\(steps).json")
}

func runR4CausalAblation(mode: String, seed: UInt64, steps: Int) throws {
    let model = try r4LoadCandidate(mode: mode, seed: seed, steps: steps)
    let pairs = (0..<200).map { R4EpisodeEngine.pair(seed: 291501, index: $0, partition: "iid") }
    let conditions: [(String, Bool, Bool, Bool)] = [
        ("normal", false, false, false),
        ("readoutDisabled", true, false, false),
        ("writesDisabled", false, true, false),
        ("readsDisabled", false, false, true),
    ]
    var results: [String: Any] = [:]
    for (name, memory, writes, reads) in conditions {
        results[name] = r4PairEval(model, pairs: pairs, raw: false,
                                   disableMemory: memory, disableWrites: writes,
                                   disableReads: reads)
    }
    try r4Write(["stage": "standalone only", "mode": mode, "seed": seed, "steps": steps,
                 "conditions": results,
                 "notRun": ["sharedAddressProjectionDisabled", "additiveWrite", "learnedWriteBoundaryDisabled", "stateExchange", "zeroState"],
                 "limit": "Integrated architecture was not eligible; standalone ablation cannot establish combined-output causality"],
                "causal_ablation_\(mode)_seed\(seed)_steps\(steps).json")
}

private func r4AddressTrace(_ model: PFRelationalBindingEngineV1,
                            prompt: String) -> (addresses: [[Float]], values: [[Float]],
                                               writeGates: [Float], readGates: [Float], memoryNorm: Double) {
    let p = model.parameters
    let ids = [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init)
    var hidden = MLXArray.zeros([1, PFRelationalBindingEngineV1.hiddenDim])
    var addresses: [[Float]] = [], values: [[Float]] = [], gates: [Float] = [], readGates: [Float] = []
    for token in ids {
        if token == Int32(ByteEncoder.resetTokenId) {
            hidden = MLXArray.zeros([1, PFRelationalBindingEngineV1.hiddenDim])
        }
        let x = p["embedding"]![Int(token)].reshaped([1, PFRelationalBindingEngineV1.hiddenDim])
        hidden = tanh(matmul(x, p["wInput"]!) + matmul(hidden, p["wRecurrent"]!) + p["bHidden"]!)
        let raw = matmul(hidden, p["wAddress"]!) + p["bAddress"]!
        let address = raw / maximum(sqrt((raw * raw).sum(axis: -1, keepDims: true)), MLXArray(Float(1e-6)))
        let value = tanh(matmul(hidden, p["wValue"]!) + matmul(address, p["wBridge"]!) + p["bValue"]!)
        let gate = sigmoid(matmul(hidden, p["wWrite"]!) + p["bWrite"]!) * Float(0.98)
        let readGate = sigmoid(matmul(hidden, p["wRead"]!) + p["bRead"]!)
        eval(address, value, gate, readGate)
        addresses.append(address.asArray(Float.self))
        values.append(value.asArray(Float.self))
        gates.append(gate.item(Float.self))
        readGates.append(readGate.item(Float.self))
    }
    let state = model.forward(tokens: ids).state
    return (addresses, values, gates, readGates, r4Norm(state.memory))
}

func runR4AddressAudit(mode: String, seed: UInt64, steps: Int) throws {
    let model = try r4LoadCandidate(mode: mode, seed: seed, steps: steps)
    var same: [Double] = [], unrelated: [Double] = [], differentRelation: [Double] = []
    var gateAtFact: [Double] = [], gateAtQuestion: [Double] = [], readAtQuestion: [Double] = []
    var memoryNorms: [Double] = [], allGates: [Double] = [], residualNorms: [Double] = []
    for i in 0..<100 {
        let pair = R4EpisodeEngine.pair(seed: 291506, index: i, partition: "iid", level: 2)
        let prompt = pair.left.prompt
        let address = "\(pair.target)/\(pair.relation)"
        let unrelatedAddress = "\(pair.other)/\(pair.relation)"
        let trace = r4AddressTrace(model, prompt: prompt)
        func endPosition(_ fragment: String, first: Bool) -> Int? {
            let range = first ? prompt.range(of: fragment) : prompt.range(of: fragment, options: .backwards)
            guard let range else { return nil }
            return 1 + prompt[..<range.upperBound].utf8.count - 1
        }
        guard let writeIndex = endPosition(address, first: true),
              let queryIndex = endPosition(address, first: false) else { continue }
        func dot(_ a: [Float], _ b: [Float]) -> Double { zip(a,b).reduce(0.0) { $0 + Double($1.0) * Double($1.1) } }
        same.append(dot(trace.addresses[writeIndex], trace.addresses[queryIndex]))
        if let otherIndex = endPosition(unrelatedAddress, first: true) {
            unrelated.append(dot(trace.addresses[otherIndex], trace.addresses[queryIndex]))
        }
        let relationPair = R4EpisodeEngine.pair(seed: 291507, index: i, partition: "iid", level: 5)
        let relationPrompt = relationPair.left.prompt
        let relationTrace = r4AddressTrace(model, prompt: relationPrompt)
        let relationQuery = "\(relationPair.target)/\(relationPair.relation)"
        let relationOther = "\(relationPair.target)/\(relationPair.relation == "cat" ? "dog" : "cat")"
        if let qRange = relationPrompt.range(of: relationQuery, options: .backwards),
           let otherRange = relationPrompt.range(of: relationOther) {
            let qIndex = relationPrompt[..<qRange.upperBound].utf8.count
            let otherIndex = relationPrompt[..<otherRange.upperBound].utf8.count
            differentRelation.append(dot(relationTrace.addresses[otherIndex], relationTrace.addresses[qIndex]))
        }
        let before = model.forward(tokens: Array(([Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init)).prefix(writeIndex))).state.memory
        let k = MLXArray(trace.addresses[writeIndex]).reshaped([1, PFRelationalBindingEngineV1.keyDim, 1])
        let v = MLXArray(trace.values[writeIndex]).reshaped([1, PFRelationalBindingEngineV1.valueDim, 1])
        let predicted = (before * k.reshaped([1, 1, PFRelationalBindingEngineV1.keyDim])).sum(axis: -1, keepDims: true)
        residualNorms.append(r4Norm(v - predicted))
        gateAtFact.append(Double(trace.writeGates[writeIndex]))
        gateAtQuestion.append(Double(trace.writeGates[queryIndex]))
        readAtQuestion.append(Double(trace.readGates[queryIndex]))
        memoryNorms.append(trace.memoryNorm)
        allGates.append(contentsOf: trace.writeGates.map(Double.init))
    }
    func mean(_ values: [Double]) -> Double { values.isEmpty ? 0 : values.reduce(0,+) / Double(values.count) }
    let result: [String: Any] = ["mode": mode, "seed": seed, "steps": steps,
                                 "probePairs": same.count,
                                 "sameAddressWriteQueryMeanDot": mean(same),
                                 "unrelatedAddressQueryMeanDot": mean(unrelated),
                                 "differentRelationAddressQueryMeanDot": mean(differentRelation),
                                 "alignmentGap": mean(same) - mean(unrelated),
                                 "writeResidualAtFactMeanL2": mean(residualNorms),
                                 "writeGateAtFactMean": mean(gateAtFact),
                                 "writeGateAtQuestionMean": mean(gateAtQuestion),
                                 "readGateAtQuestionMean": mean(readAtQuestion),
                                 "allByteWriteGateMean": mean(allGates),
                                 "finalMemoryFrobeniusMean": mean(memoryNorms),
                                 "interpretation": "Geometric similarity alone does not prove semantic binding; neural free generation and ablation are separate" ]
    try r4Write(result, "address_audit_\(mode)_seed\(seed)_steps\(steps).json")
}

func runR4NaturalEvaluation(mode: String, seed: UInt64, steps: Int) throws {
    guard try r4Read("natural_template_audit.json")["pass"] as? Bool == true else {
        throw R4Error("Natural template dataset audit failed")
    }
    let model = try r4LoadCandidate(mode: mode, seed: seed, steps: steps)
    let pairs = (0..<200).map { R4EpisodeEngine.pair(seed: 291508, index: $0,
                                                      partition: "naturalTemplate", level: 1) }
    let result = r4PairEval(model, pairs: pairs, raw: true)
    try r4Write(["status": "supplemental_post_training_no_selection",
                 "mode": mode, "seed": seed, "steps": steps,
                 "evaluation": result, "lockedTestEvaluated": false],
                "natural_transfer_\(mode)_seed\(seed)_steps\(steps).json")
}
