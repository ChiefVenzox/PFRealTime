import Foundation
import CryptoKit
import Dispatch
import Darwin
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

private let margin: Float = 0.2
private let auxiliaryWeight: Float = 0.3

func sequenceScore(_ model: PFUnifiedNeuralArchitectureV2_10M,
                   prefix: [Int32], answer: [Int32]) -> MLXArray {
    let tokens = prefix + answer
    let mask = [Float](repeating: 0, count: prefix.count) + [Float](repeating: 1, count: answer.count)
    let batch = MLXArray(tokens).reshaped([1, tokens.count])
    let weights = MLXArray(mask).reshaped([1, mask.count])
    return -model.loss(tokens: batch, lossMask: weights, isDocumentStart: true).loss * Float(answer.count)
}

func firstByteMargin(_ model: PFUnifiedNeuralArchitectureV2_10M,
                     context: SemanticRecord, common: [Int32], correct: Int32, alternate: Int32) -> MLXArray {
    let input = context.prefix + common
    let logits = model.forwardSequence(tokens: MLXArray(input).reshaped([1, input.count]),
                                       isDocumentStart: true).logits
    let last = logits[0..., (input.count - 1)..<input.count, 0...].reshaped([model.vocabSize])
    // The softmax denominator cancels exactly in log p(correct) - log p(alternate).
    return last[Int(correct)] - last[Int(alternate)]
}

func objectiveAR1(_ model: PFUnifiedNeuralArchitectureV2_10M, arm: String,
                  basic: SemanticRecord, pair: [SemanticRecord]) -> MLXArray {
    precondition(pair.count == 2 && pair[0].question == pair[1].question && pair[0].answer != pair[1].answer)
    let basicScore = sequenceScore(model, prefix: basic.prefix, answer: basic.answerBytes)
    let positiveA = sequenceScore(model, prefix: pair[0].prefix, answer: pair[0].answerBytes)
    let positiveB = sequenceScore(model, prefix: pair[1].prefix, answer: pair[1].answerBytes)
    let answer = (-basicScore / Float(basic.answerBytes.count) -
                  positiveA / Float(pair[0].answerBytes.count) -
                  positiveB / Float(pair[1].answerBytes.count)) / 3
    var total = answer
    if arm == "B" || arm == "D" {
        let first = firstDifferentBytes(pair[0].answer, pair[1].answer)
        let mA = firstByteMargin(model, context: pair[0], common: first.common,
                                 correct: first.a, alternate: first.b)
        let mB = firstByteMargin(model, context: pair[1], common: first.common,
                                 correct: first.b, alternate: first.a)
        let decision = (softplusStable(MLXArray(margin) - mA) +
                        softplusStable(MLXArray(margin) - mB)) / 2
        total = total + auxiliaryWeight * decision
    }
    return total
}

private func scoreAtPrompt(_ model: PFUnifiedNeuralArchitectureV2_10M, _ record: SemanticRecord) -> ProbeStep {
    probePrefix(model, tokens: record.prefix)
}

private func freeAnswer(_ model: PFUnifiedNeuralArchitectureV2_10M, _ record: SemanticRecord) -> String {
    greedy(model, boundary: scoreAtPrompt(model, record), terminator: 10, maxBytes: 64)
}

private func decisionValues(_ model: PFUnifiedNeuralArchitectureV2_10M,
                            _ a: SemanticRecord, _ b: SemanticRecord) -> [String: Any] {
    let first = firstDifferentBytes(a.answer, b.answer)
    let promptA = scoreAtPrompt(model, a)
    let promptB = scoreAtPrompt(model, b)
    let decisionA = first.common.isEmpty ? promptA : probePrefix(model, tokens: first.common, start: promptA.state)
    let decisionB = first.common.isEmpty ? promptB : probePrefix(model, tokens: first.common, start: promptB.state)
    let mA = Double(decisionA.logits[Int(first.a)] - decisionA.logits[Int(first.b)])
    let mB = Double(decisionB.logits[Int(first.b)] - decisionB.logits[Int(first.a)])
    let aCorrect = teacherScore(model, boundary: promptA, answer: a.answer, terminator: 10)
    let aWrong = teacherScore(model, boundary: promptA, answer: b.answer, terminator: 10)
    let bCorrect = teacherScore(model, boundary: promptB, answer: b.answer, terminator: 10)
    let bWrong = teacherScore(model, boundary: promptB, answer: a.answer, terminator: 10)
    let generatedA = greedy(model, boundary: promptA, terminator: 10, maxBytes: 64)
    let generatedB = greedy(model, boundary: promptB, terminator: 10, maxBytes: 64)
    let correctA = normalized(generatedA, language: a.language) == normalized(a.answer, language: a.language)
    let correctB = normalized(generatedB, language: b.language) == normalized(b.answer, language: b.language)
    return ["pairID": a.pairID!, "language": a.language, "expectedA": a.answer, "expectedB": b.answer,
            "generatedA": generatedA, "generatedB": generatedB, "freeCorrectA": correctA,
            "freeCorrectB": correctB, "bothCorrect": correctA && correctB,
            "identicalOutput": normalized(generatedA, language: a.language) == normalized(generatedB, language: b.language),
            "sharedAnswerPrefixBytes": first.common.count, "firstDistinctA": first.a, "firstDistinctB": first.b,
            "decisionMarginA": mA, "decisionMarginB": mB,
            "firstDistinctBothCorrect": mA > 0 && mB > 0,
            "summedPairMarginA": aCorrect - aWrong, "summedPairMarginB": bCorrect - bWrong,
            "summedPairBothCorrect": aCorrect > aWrong && bCorrect > bWrong,
            "meanPairMarginA": aCorrect / Double(a.answerBytes.count) - aWrong / Double(b.answerBytes.count),
            "meanPairMarginB": bCorrect / Double(b.answerBytes.count) - bWrong / Double(a.answerBytes.count),
            "meanPairBothCorrect": aCorrect / Double(a.answerBytes.count) > aWrong / Double(b.answerBytes.count) &&
                bCorrect / Double(b.answerBytes.count) > bWrong / Double(a.answerBytes.count)]
}

func evaluateAR1(_ model: PFUnifiedNeuralArchitectureV2_10M,
                 records all: [SemanticRecord], split: String = "development") -> [String: Any] {
    let subset = all.filter { $0.split == split }
    let pairs = Dictionary(grouping: subset.filter { $0.pairID != nil }, by: { $0.pairID! })
        .sorted { $0.key < $1.key }.map { $0.value.sorted { $0.id < $1.id } }
    var rows: [[String: Any]] = []
    for pair in pairs where pair.count == 2 { rows.append(decisionValues(model, pair[0], pair[1])) }
    var basics: [[String: Any]] = []
    for record in subset.filter({ $0.pairID == nil }).sorted(by: { $0.id < $1.id }) {
        let generated = freeAnswer(model, record)
        basics.append(["id": record.id, "language": record.language, "expected": record.answer,
                       "generated": generated,
                       "correct": normalized(generated, language: record.language) == normalized(record.answer, language: record.language)])
    }
    let summary: [[String: Any]] = ["tr", "en"].map { language in
        let selected = rows.filter { $0["language"] as? String == language }
        let b = basics.filter { $0["language"] as? String == language }
        let pairCount = selected.count
        let both = selected.filter { $0["bothCorrect"] as? Bool == true }.count
        return ["language": language, "pairCount": pairCount,
                "bothCorrectPairs": both, "bothCorrectWilson95": wilson(both, pairCount),
                "identicalOutputPairs": selected.filter { $0["identicalOutput"] as? Bool == true }.count,
                "firstDistinctBothCorrect": selected.filter { $0["firstDistinctBothCorrect"] as? Bool == true }.count,
                "summedPairBothCorrect": selected.filter { $0["summedPairBothCorrect"] as? Bool == true }.count,
                "meanPairBothCorrect": selected.filter { $0["meanPairBothCorrect"] as? Bool == true }.count,
                "basicCorrect": b.filter { $0["correct"] as? Bool == true }.count, "basicTotal": b.count] as [String: Any]
    }
    return ["split": split, "pairs": rows, "basic": basics, "summary": summary,
            "acceptableAnswerDefinition": "Case-folded, punctuation-trimmed exact answer; fixed before arm training",
            "generationDefinition": "Unconstrained greedy, 64-byte cap; no oracle answer prefix"]
}

func runBaselineDiscrimination() throws {
    let model = try loadV2()
    let data = try records()
    try writeJSON(evaluateAR1(model, records: data), "answer_discrimination_baseline.json")
}

private final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func request() { lock.lock(); value = true; lock.unlock() }
    var requested: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

private func saveResearch(_ model: PFUnifiedNeuralArchitectureV2_10M,
                          _ optimizer: PFFP32MetalAdamW, arm: String,
                          seed: UInt64, steps: Int) throws -> [String: Any] {
    let relative = "Checkpoints/phase29ar2_research/\(arm)_seed\(seed)_steps\(steps)/latest"
    let target = URL(fileURLWithPath: relative)
    let fm = FileManager.default
    guard !fm.fileExists(atPath: target.path) else { throw ResearchError("R2 checkpoint already exists: \(arm), seed \(seed), steps \(steps)") }
    let staging = target.deletingLastPathComponent().appendingPathComponent(".staging_\(UUID().uuidString)")
    try fm.createDirectory(at: staging, withIntermediateDirectories: true)
    let params = model.parameters
    eval(Array(params.values))
    var floats: [String: [Float]] = [:], shapes: [String: [Int]] = [:]
    for key in params.keys.sorted() {
        floats[key] = params[key]!.asArray(Float.self)
        shapes[key] = params[key]!.shape
    }
    let weights = try PropertyListSerialization.data(fromPropertyList: floats, format: .binary, options: 0)
    let digest = CryptoKit.SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
    try weights.write(to: staging.appendingPathComponent("weights.bin"), options: .atomic)
    try JSONSerialization.data(withJSONObject: shapes, options: [.sortedKeys])
        .write(to: staging.appendingPathComponent("shapes.json"), options: .atomic)
    guard let optimizerState = optimizer.exportBinaryState() else { throw ResearchError("Optimizer export failed") }
    try optimizerState.write(to: staging.appendingPathComponent("optimizer_state.bin"), options: .atomic)
    try fm.copyItem(at: URL(fileURLWithPath: "Experiments/Phase28AR1/semantic_manifest.json"),
                    to: staging.appendingPathComponent("dataset_manifest.json"))
    let config: [String: Any] = ["arm": arm, "seed": seed, "steps": optimizer.stepCount,
                                 "learningRate": 1e-4, "clipNorm": 1, "decisionWeight": arm == "B" || arm == "D" ? 0.3 : 0,
                                 "pairWeight": 0,
                                 "curriculumOrder": arm == "C" || arm == "D",
                                 "margin": margin, "replayWeight": 0,
                                 "sequenceScore": "sum of log probabilities including newline termination"]
    try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("experiment_config.json"), options: .atomic)
    let meta: [String: Any] = ["schemaVersion": 29, "architecture": model.architectureIdentifier,
                                "globalStep": 294860 + optimizer.stepCount, "sourceGlobalStep": 294860,
                                "weightsSHA256": digest, "hasOptimizerState": true,
                                "hasRecurrentState": false, "hasSchedulerState": false,
                                "researchArm": arm, "researchSeed": seed,
                                "datasetSHA256": semanticDatasetDigest]
    try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("metadata.json"), options: .atomic)
    try fm.moveItem(at: staging, to: target)
    let verifier = Process()
    verifier.executableURL = URL(fileURLWithPath: "Integrations/PFControlPlane/.build/release/pfcontrol")
    verifier.arguments = ["write-manifest", relative]
    try verifier.run()
    verifier.waitUntilExit()
    guard verifier.terminationStatus == 0 else { throw ResearchError("PFControlPlane manifest verification failed") }
    return ["directory": relative, "weightsSHA256": digest, "weightsBytes": weights.count,
            "optimizerBytes": optimizerState.count]
}

func runArm(_ arm: String, seed: UInt64, steps: Int = 100) throws {
    guard ["A", "B", "C", "D"].contains(arm) else { throw ResearchError("Unknown arm") }
    guard [100, 400].contains(steps) else { throw ResearchError("Arm budget must be 100 or 400") }
    guard [291201, 291202, 291203].contains(seed) else { throw ResearchError("Unfrozen seed") }
    let all = try records()
    let training = all.filter { $0.split == "train" }
    let model = try loadV2(seed: seed)
    let initialParameters = model.parameters
    let trackedParameterNames = ["embedding", "mem_wKey", "mem_wQuery", "wFinalOut"]
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    let flag = StopFlag()
    let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .utility))
    let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .utility))
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN)
    intSource.setEventHandler { flag.request() }; termSource.setEventHandler { flag.request() }
    intSource.resume(); termSource.resume()
    defer { intSource.cancel(); termSource.cancel(); signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL) }
    let start = Date()
    var history: [[String: Any]] = []
    var uniquePositions = Set<String>()
    var mainTargets = 0, decisionTargets = 0, positivePairTargets = 0, negativeTargets = 0
    var nonfinite = false
    typealias Assignment = (basic: SemanticRecord, pair: [SemanticRecord])
    var schedules: [String: [Assignment]] = [:]
    let seedOrdinal = Int(seed - 291201)
    for language in ["en", "tr"] {
        let basics = training.filter { $0.language == language && $0.pairID == nil }.sorted { $0.id < $1.id }
        let pairs = Dictionary(grouping: training.filter { $0.language == language && $0.pairID != nil }, by: { $0.pairID! })
            .sorted { $0.key < $1.key }.map { $0.value.sorted { $0.id < $1.id } }
        var assignments: [Assignment] = (0..<50).map { iteration in
            (basic: basics[(iteration * 37) % basics.count], pair: pairs[(iteration * 17) % pairs.count])
        }
        if arm == "C" || arm == "D" {
            assignments.sort { lhs, rhs in
                let a = lhs.pair[0].prefix.count + lhs.pair[1].prefix.count
                let b = rhs.pair[0].prefix.count + rhs.pair[1].prefix.count
                return a == b ? lhs.pair[0].id < rhs.pair[0].id : a < b
            }
            // Keep the easy-to-hard ten-example blocks, but vary order within each
            // block across predetermined seeds. Every arm sees the same multiset.
            for begin in stride(from: 0, to: assignments.count, by: 10) {
                let chunk = Array(assignments[begin..<(begin + 10)])
                let offset = (seedOrdinal * 3) % chunk.count
                for index in 0..<chunk.count {
                    assignments[begin + index] = chunk[(index + offset) % chunk.count]
                }
            }
        } else {
            let offset = (seedOrdinal * 7) % assignments.count
            assignments = (0..<assignments.count).map { assignments[($0 + offset) % assignments.count] }
        }
        schedules[language] = assignments
    }
    for step in 1...steps {
        if flag.requested { break }
        let language = step % 2 == 1 ? "en" : "tr"
        let assignment = schedules[language]![((step - 1) / 2) % 50]
        let basic = assignment.basic
        let pair = assignment.pair
        let main = [basic] + pair
        let positions = main.reduce(0) { $0 + $1.answerBytes.count }
        mainTargets += positions
        for example in main {
            for index in example.answerBytes.indices { uniquePositions.insert("\(example.id):\(index)") }
        }
        if arm == "B" || arm == "D" { decisionTargets += 2 }
        let current = model.parameters
        let keys = current.keys.sorted()
        let values = keys.map { current[$0]! }
        let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
            var map: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { map[key] = parameters[index] }
            model.parameters = map
            return [objectiveAR1(model, arm: arm, basic: basic, pair: pair)]
        }, argumentNumbers: Array(values.indices))
        let (losses, gradients) = vg(values)
        var gradientMap: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { gradientMap[key] = gradients[index] }
        let (clipped, norm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1)
        eval(losses[0], norm)
        let lossValue = Double(losses[0].item(Float.self)), normValue = Double(norm.item(Float.self))
        if !lossValue.isFinite || !normValue.isFinite { nonfinite = true; break }
        var updated = current
        optimizer.update(parameters: &updated, gradients: clipped)
        model.parameters = updated
        if step == 1 || step % 10 == 0 {
            history.append(["step": step, "loss": lossValue, "gradientNorm": normValue,
                            "elapsedSeconds": Date().timeIntervalSince(start),
                            "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes()])
            try writeJSON(["arm": arm, "seed": seed, "step": step, "history": history],
                          "progress_\(arm)_seed\(seed)_steps\(steps).json")
            print("arm \(arm) seed \(seed) step \(step) loss \(lossValue)")
        }
    }
    let seconds = Date().timeIntervalSince(start)
    let development = evaluateAR1(model, records: all)
    try writeJSON(development, "answer_discrimination_\(arm)_seed\(seed)_steps\(steps).json")
    let retention = try retentionSample(model: model, lineage: "V2", sample: corpusSample())
    let checkpoint = try saveResearch(model, optimizer, arm: arm, seed: seed, steps: steps)
    let finalParameters = model.parameters
    var relativeParameterUpdates: [String: Double] = [:]
    for name in trackedParameterNames {
        if let before = initialParameters[name], let after = finalParameters[name] {
            relativeParameterUpdates[name] = normOf(after - before) / max(normOf(before), 1e-12)
        }
    }
    let both = (development["summary"] as! [[String: Any]]).reduce(0) { $0 + ($1["bothCorrectPairs"] as! Int) }
    let passesExpansion = both >= 2
    let sequenceCalls = 3 + ((arm == "B" || arm == "D") ? 2 : 0)
    try writeJSON(["arm": arm, "seed": seed, "sourceStep": 294860,
                   "steps": optimizer.stepCount, "interrupted": flag.requested, "nonfinite": nonfinite,
                   "optimizer": optimizer.identifier, "learningRate": 1e-4, "clipNorm": 1,
                   "decisionWeight": arm == "B" || arm == "D" ? 0.3 : 0,
                   "pairWeight": 0,
                   "curriculumOrder": arm == "C" || arm == "D",
                   "seedScheduleOrdinal": seedOrdinal,
                   "replayWeight": 0, "mainAnswerTargets": mainTargets,
                   "decisionTargets": decisionTargets, "positivePairTargetsReused": positivePairTargets,
                   "negativeContextTargets": negativeTargets, "generalReplayTargets": 0,
                   "uniqueMainSupervisedPositions": uniquePositions.count,
                   "cumulativeMainSupervisedPositions": mainTargets,
                   "forwardSequenceCallsPerStep": sequenceCalls,
                   "backwardGraphCount": optimizer.stepCount,
                   "totalForwardSequenceCalls": optimizer.stepCount * sequenceCalls,
                   "trainingSeconds": seconds,
                   "relativeParameterUpdates": relativeParameterUpdates,
                   "mainAnswerBytesPerSecond": Double(mainTargets) / max(seconds, 1e-9),
                   "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
                   "developmentBothCorrect": both, "expansionEligible": passesExpansion,
                   "expandedTo400": steps == 400, "retentionSample": retention,
                   "checkpoint": checkpoint, "history": history],
                  "training_\(arm)_seed\(seed)_steps\(steps).json")
    print("arm \(arm) complete; both-correct \(both)/20")
}

func retentionSample(model: any PFUnifiedArchitectureModeling, lineage: String,
                     sample: [Int32]) throws -> [String: Any] {
    let hashData = sample.flatMap { withUnsafeBytes(of: $0.littleEndian, Array.init) }
    let sampleSHA = CryptoKit.SHA256.hash(data: Data(hashData)).map { String(format: "%02x", $0) }.joined()
    let window = 256
    var state: [String: MLXArray]? = nil
    var nll = 0.0, count = 0, offset = 0
    while offset + window + 1 <= sample.count {
        let input = Array(sample[offset..<(offset + window)])
        let next = model.forwardSequenceOpaque(tokens: MLXArray(input).reshaped([1, window]),
                                               initialState: state, isDocumentStart: offset == 0)
        eval(next.logits)
        let values = next.logits.asArray(Float.self)
        var skip = 0
        for position in 0..<window {
            let target = sample[offset + position + 1]
            if target == Int32(ByteEncoder.resetTokenId) { continue }
            if input[position] == 263 { skip = 8 }
            if skip > 0 { skip -= 1; continue }
            let row = Array(values[(position * model.vocabSize)..<((position + 1) * model.vocabSize)])
            nll -= logProbability(row, target)
            count += 1
        }
        state = model.detachOpaqueState(next.finalState)
        offset += window
    }
    guard count > 0 else { throw ResearchError("Empty general-language sample") }
    return ["lineage": lineage, "sampleBytes": sample.count, "sampleSHA256": sampleSHA,
            "targets": count, "nll": nll / Double(count), "bpb": nll / Double(count) / log(2),
            "evaluation": "fixed historical validation/test partition sample; diagnostic R2 evaluator, not a substitute for the original Gate H/I"]
}

func runBaselineRetention() throws {
    let sample = try corpusSample()
    let v2 = try loadV2()
    let v3 = try loadV3()
    let a = try retentionSample(model: v2, lineage: "V2 baseline", sample: sample)
    let b = try retentionSample(model: v3, lineage: "V3 preferred", sample: sample)
    try writeJSON(["baseline": a, "v3Preferred": b,
                   "matchedSample": true, "gateIStatus": "diagnostic only; V2/V3 checkpoints are not a matched training lineage"],
                  "general_language_retention_baseline.json")
}
