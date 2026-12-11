import Foundation
import MLX
import PFByteEngine
import PFNeural
import PFTraining

// MLX reads this before its first Metal matmul. Match Phase 28A-R1 precise FP32.
setenv("MLX_ENABLE_TF32", "0", 1)

typealias V3State = PFDeltaRuleMemoryV3.StateV3

func norm(_ value: MLXArray) -> Double {
    eval(value)
    return sqrt(value.asArray(Float.self).reduce(0.0) { $0 + Double($1) * Double($1) })
}

func stateNorms(_ state: V3State) -> [String: Double] {
    ["fast": norm(state.sFast), "mid": norm(state.sMid), "phrase": norm(state.sPhrase),
     "slow": norm(state.sSlow), "ultra": norm(state.sUltra), "delta": norm(state.deltaMem)]
}

func probabilities(_ logits: [Float]) -> [Double] {
    let top = Double(logits.max() ?? 0)
    let values = logits.map { exp(Double($0) - top) }
    let sum = values.reduce(0, +)
    return values.map { $0 / sum }
}

func runStep(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta, _ id: Int32,
             _ state: V3State?) -> ([Float], V3State) {
    let (logits, next, _, _, _) = model.forwardStep(tokenID: id, state: state, allowEarlyExit: false)
    eval(logits)
    return (logits.asArray(Float.self), next)
}

func gateStats(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta, _ ids: [Int32]) -> [String: Double] {
    let embedding = model.embedding[MLXArray(ids)].reshaped([ids.count, model.embeddingDim])
    let beta = (sigmoid(matmul(embedding, model.memoryV3.wBetaGate) + model.memoryV3.bBetaGate) * model.memoryV3.betaMax)
    eval(beta, model.memoryV3.deltaPathwayGate)
    let values = beta.asArray(Float.self).map(Double.init)
    let read = model.memoryV3.deltaPathwayGate.asArray(Float.self).map(Double.init)
    return ["writeBetaMean": values.reduce(0, +) / Double(values.count),
            "writeBetaMin": values.min() ?? 0, "writeBetaMax": values.max() ?? 0,
            "readPathwayMean": read.reduce(0, +) / Double(max(read.count, 1))]
}

func branchTrajectory(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                      state: V3State, expected: [Int32], position: Int, actual: Int32) -> [[String: Double]] {
    var left = runStep(model, expected[position], state)
    var right = runStep(model, actual, state)
    var rows: [[String: Double]] = []
    for distance in 0...min(8, expected.count - position - 1) {
        let logitDifference = zip(left.0, right.0).map { abs(Double($0) - Double($1)) }.max() ?? 0
        let deltaDifference = norm(left.1.deltaMem - right.1.deltaMem)
        rows.append(["continuationBytes": Double(distance), "maxLogitDifference": logitDifference,
                     "deltaMemoryL2Difference": deltaDifference])
        if position + distance + 1 < expected.count {
            let token = expected[position + distance + 1]
            left = runStep(model, token, left.1)
            right = runStep(model, token, right.1)
        }
    }
    return rows
}

func forensicRow(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                 _ item: Phase28FactualQARecord, mode: String) -> [String: Any] {
    let prompt = PFPhase27DialogueFormatter.encodeInferencePrompt(
        userPrompt: item.question, language: item.language, isFreshConversation: true)
    let supervised = PFPhase27DialogueFormatter.encodeSupervisedConversation(
        turns: [DialogueTurnPair(userText: item.question, assistantText: item.answer)], language: item.language)
    var state: V3State? = nil
    var current: [Float] = []
    for id in prompt {
        (current, state) = runStep(model, id, state)
    }
    if mode == "zero-state" {
        (current, state) = runStep(model, Int32(PFDialogueControlTokens.assistantTurnToken), nil)
    }
    let promptState = state!
    let promptNorms = stateNorms(promptState)
    let gates = gateStats(model, prompt)
    var fullVsStep: Double? = nil
    if mode != "zero-state" {
        let sequenceInput = MLXArray(prompt).reshaped([1, prompt.count])
        let fullLogits = model.forwardSequence(tokens: sequenceInput, isDocumentStart: true).logits
        eval(fullLogits)
        let fullLast = Array(fullLogits.asArray(Float.self).suffix(model.vocabSize))
        fullVsStep = zip(fullLast, current).map { abs(Double($0) - Double($1)) }.max() ?? 0
    }

    let expected = item.answer.utf8.map { Int32($0) } + [Int32(ByteEncoder.eosTokenId)]
    var teacherCurrent = current
    var teacherState = promptState
    var totalNLL = 0.0
    var firstRank = 0, firstEntropy = 0.0, firstEOSProbability = 0.0
    var firstPosition: Int? = nil
    var firstGeneratedID: Int32? = nil
    var trajectory: [[String: Double]] = []

    // Teacher path is scored independently of the generated path.
    var generatedCurrent = current
    var generatedState = promptState
    var generatedIDs: [Int32] = []
    var generatedBytes: [UInt8] = []
    for pos in 0..<160 {
        let choice = Int32(generatedCurrent.indices.max(by: { generatedCurrent[$0] < generatedCurrent[$1] }) ?? 0)
        generatedIDs.append(choice)
        if pos < expected.count && choice != expected[pos] && firstPosition == nil {
            firstPosition = pos
            firstGeneratedID = choice
            let p = probabilities(generatedCurrent)
            firstRank = 1 + generatedCurrent.filter { $0 > generatedCurrent[Int(expected[pos])] }.count
            firstEntropy = -p.reduce(0.0) { $0 + ($1 > 0 ? $1 * log($1) : 0) }
            firstEOSProbability = p[ByteEncoder.eosTokenId]
            trajectory = branchTrajectory(model, state: teacherState, expected: expected, position: pos, actual: choice)
        }
        if pos < expected.count && firstPosition == nil {
            let probability = probabilities(teacherCurrent)[Int(expected[pos])]
            totalNLL -= log(max(probability, 1e-300))
            if pos + 1 < expected.count {
                (teacherCurrent, teacherState) = runStep(model, expected[pos], teacherState)
            }
        }
        if choice == ByteEncoder.eosTokenId || choice >= 256 { break }
        generatedBytes.append(UInt8(choice))
        (generatedCurrent, generatedState) = runStep(model, choice, generatedState)
    }
    // Finish teacher-forced scoring even after the greedy path diverged or terminated.
    let scoredPrefix = firstPosition ?? min(generatedIDs.count, expected.count)
    for pos in scoredPrefix..<expected.count {
        let probability = probabilities(teacherCurrent)[Int(expected[pos])]
        totalNLL -= log(max(probability, 1e-300))
        if pos + 1 < expected.count { (teacherCurrent, teacherState) = runStep(model, expected[pos], teacherState) }
    }
    if firstPosition == nil && generatedIDs.count < expected.count {
        firstPosition = generatedIDs.count
    }
    let generated = String(decoding: generatedBytes, as: UTF8.self)
    let normalized = { (s: String) in s.lowercased().filter { $0.isLetter || $0.isNumber } }
    return [
        "id": item.id, "partition": item.partition.rawValue, "language": item.language, "condition": mode,
        "sourceID": item.sourceID, "prompt": item.question, "promptTokenCount": prompt.count,
        "promptMatchesSupervisedPrefix": Array(supervised.tokens.prefix(prompt.count)) == prompt,
        "expectedUTF8": Array(item.answer.utf8), "generatedUTF8": generatedBytes,
        "expected": item.answer, "generated": generated, "generatedTokenIDs": generatedIDs,
        "firstIncorrectBytePosition": firstPosition as Any? ?? NSNull(),
        "firstGeneratedTokenID": firstGeneratedID as Any? ?? NSNull(),
        "correctByteRankAtFirstError": firstPosition == nil ? NSNull() : firstRank as Any,
        "nextByteEntropyAtFirstError": firstPosition == nil ? NSNull() : firstEntropy as Any,
        "eosProbabilityAtFirstError": firstPosition == nil ? NSNull() : firstEOSProbability as Any,
        "teacherForcedNLLPerAnswerToken": totalNLL / Double(expected.count),
        "rawExactMatch": generatedBytes == Array(item.answer.utf8),
        "normalizedExactMatch": normalized(generated) == normalized(item.answer),
        "hitEOS": generatedIDs.last == Int32(ByteEncoder.eosTokenId),
        "generatedUTF8Valid": String(bytes: generatedBytes, encoding: .utf8) != nil,
        "promptStateL2": promptNorms, "promptGateStatistics": gates,
        "effectiveReadPathwayMean": gates["readPathwayMean"]! * Double(model.memoryV3.pathwayInterpolationAlpha),
        "promptFullVsStepMaxRawLogitDifference": fullVsStep as Any? ?? NSNull(),
        "singleByteDeviationTrajectory": trajectory
    ]
}

func run() throws {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.count == 2 && args[0] == "readiness-v2" {
        try runV2Readiness(arm: args[1])
        return
    }
    if args.count == 1 && args[0] == "gradient-check-v2" {
        try runV2GradientCheck()
        return
    }
    if args.count == 1 && args[0] == "memory-probe-v3" {
        try runContextualMemoryProbe()
        return
    }
    guard (args.count == 4 || args.count == 5), args[0] == "forensics-v3" else {
        throw NSError(domain: "pfphase29", code: 1, userInfo: [NSLocalizedDescriptionKey:
            "Usage: pfphase29 forensics-v3 <checkpoint-directory> <validation-limit> <output-json> [normal|memory-off|zero-state]"])
    }
    let checkpoint = URL(fileURLWithPath: args[1])
    guard let limit = Int(args[2]), (1...25).contains(limit) else {
        throw NSError(domain: "pfphase29", code: 2, userInfo: [NSLocalizedDescriptionKey: "Validation limit must be 1...25"])
    }
    let output = URL(fileURLWithPath: args[3])
    let mode = args.count == 5 ? args[4] : "normal"
    guard ["normal", "memory-off", "zero-state"].contains(mode) else {
        throw NSError(domain: "pfphase29", code: 4, userInfo: [NSLocalizedDescriptionKey: "Unknown diagnostic condition"])
    }
    let records = try JSONDecoder().decode([Phase28FactualQARecord].self,
        from: Data(contentsOf: URL(fileURLWithPath: "Datasets/repository_qa/qa_records_phase28.json")))
    let validation = records.filter { $0.partition == .validation }.sorted { $0.id < $1.id }
    let model = PFUnifiedNeuralArchitectureV3_10M_Delta()
    guard let loaded = model.loadCheckpointBundle(from: checkpoint) else {
        throw NSError(domain: "pfphase29", code: 3, userInfo: [NSLocalizedDescriptionKey: "Checkpoint failed architecture or weight integrity check"])
    }
    if mode == "memory-off" { model.memoryV3.pathwayInterpolationAlpha = 0 }
    let start = Date()
    var rows: [[String: Any]] = []
    for (index, item) in validation.prefix(limit).enumerated() {
        rows.append(forensicRow(model, item, mode: mode))
        print("\(index + 1)/\(limit) \(item.id) exact=\(rows.last!["rawExactMatch"]!)")
    }
    let exact = rows.filter { ($0["rawExactMatch"] as? Bool) == true }.count
    let normalized = rows.filter { ($0["normalizedExactMatch"] as? Bool) == true }.count
    let report: [String: Any] = [
        "schemaVersion": 1, "lineage": "V3 repository QA, validation only", "condition": mode,
        "checkpoint": args[1],
        "checkpointStep": loaded.step, "checkpointWeightsSHA256": loaded.weightsSHA256,
        "tf32Enabled": false, "maxGeneratedTokens": 160,
        "records": rows, "sampleCount": rows.count, "rawExact": exact,
        "normalizedExact": normalized,
        "meanTeacherForcedNLL": rows.compactMap { $0["teacherForcedNLLPerAnswerToken"] as? Double }.reduce(0, +) / Double(rows.count),
        "maxPromptFullVsStepLogitDifference": rows.compactMap { $0["promptFullVsStepMaxRawLogitDifference"] as? Double }.max() ?? 0,
        "elapsedSeconds": Date().timeIntervalSince(start)
    ]
    let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: output, options: .atomic)
}

do { try run() } catch { fputs("pfphase29: \(error)\n", stderr); exit(1) }
