import Foundation
import Dispatch
import Darwin
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

struct ReadinessExample: Decodable {
    let id: String
    let split: String
    let language: String
    let category: String
    let pairID: String?
    let context: String
    let question: String
    let answer: String
    let alternative: String

    var prompt: String {
        language == "tr" ? "Bağlam: \(context)\nSoru: \(question)\nYanıt: " :
            "Context: \(context)\nQuestion: \(question)\nAnswer: "
    }
    var prefix: [Int32] { [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init) }
    var answerTokens: [Int32] { answer.utf8.map(Int32.init) + [10] }
    var tokens: [Int32] { prefix + answerTokens }
    var mask: [Float] { [Float](repeating: 0, count: prefix.count) + [Float](repeating: 1, count: answerTokens.count) }
}

private final class ResearchInterruptionState: @unchecked Sendable {
    private let lock = NSLock()
    private var requested = false
    func request() { lock.lock(); requested = true; lock.unlock() }
    var isRequested: Bool { lock.lock(); defer { lock.unlock() }; return requested }
}

private func maskedLoss(_ model: PFUnifiedNeuralArchitectureV2_10M,
                        tokens: [Int32], mask: [Float]) -> MLXArray {
    let ids = MLXArray(tokens).reshaped([1, tokens.count])
    let weights = MLXArray(mask).reshaped([1, mask.count])
    return model.loss(tokens: ids, lossMask: weights, isDocumentStart: true).loss
}

private func answerLoss(_ model: PFUnifiedNeuralArchitectureV2_10M, _ item: ReadinessExample) -> MLXArray {
    maskedLoss(model, tokens: item.tokens, mask: item.mask)
}

private func correctedPrefixTokens(_ model: PFUnifiedNeuralArchitectureV2_10M,
                                   _ item: ReadinessExample) -> (tokens: [Int32], mask: [Float], deviated: Bool) {
    var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
    var last: [Float] = []
    for id in item.prefix {
        let (z, next, _, _, _) = model.forwardStep(tokenID: id, state: state, computeEntropy: false)
        eval(z)
        last = z.asArray(Float.self)
        state = next
    }
    let generated = Int32(last.indices.max(by: { last[$0] < last[$1] }) ?? 0)
    if generated == item.answerTokens[0] || generated < 0 || generated > 255 {
        return (item.tokens, item.mask, false)
    }
    // A wrong model byte is followed by an explicit revision marker. The target
    // thereafter is a fresh full answer, never a contradictory suffix of the wrong byte.
    let prefix = item.prefix + [generated, Int32(PFDialogueControlTokens.revisionToken)]
    let tokens = prefix + item.answerTokens
    let mask = [Float](repeating: 0, count: item.prefix.count + 1) +
        [Float](repeating: 1, count: 1 + item.answerTokens.count)
    return (tokens, mask, true)
}

private func objective(_ model: PFUnifiedNeuralArchitectureV2_10M, arm: String,
                       basic: ReadinessExample, pair: [ReadinessExample],
                       robust: (tokens: [Int32], mask: [Float], deviated: Bool)) -> MLXArray {
    let basicLoss = answerLoss(model, basic)
    let pairA = answerLoss(model, pair[0])
    let pairB = answerLoss(model, pair[1])
    let answer = (basicLoss + pairA + pairB) / 3
    var result = answer
    if arm == "C" || arm == "D" {
        let wrongA = maskedLoss(model, tokens: pair[1].prefix + pair[0].answerTokens,
                                mask: [Float](repeating: 0, count: pair[1].prefix.count) +
                                    [Float](repeating: 1, count: pair[0].answerTokens.count))
        let wrongB = maskedLoss(model, tokens: pair[0].prefix + pair[1].answerTokens,
                                mask: [Float](repeating: 0, count: pair[0].prefix.count) +
                                    [Float](repeating: 1, count: pair[1].answerTokens.count))
        let margin = MLXArray(Float(0.2))
        let one = MLXArray(Float(1))
        let context = (log(one + exp(margin + pairA - wrongA)) +
                       log(one + exp(margin + pairB - wrongB))) / 2
        result = result + MLXArray(Float(0.3)) * context
    }
    if arm == "B" || arm == "D" {
        result = result + MLXArray(Float(0.3)) * maskedLoss(model, tokens: robust.tokens, mask: robust.mask)
    }
    return result
}

private func loadV2() throws -> PFUnifiedNeuralArchitectureV2_10M {
    let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    let corpus = root.appendingPathComponent("Datasets/corpus_phase26")
    let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpus)
    guard let manifest = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
        throw NSError(domain: "phase29", code: 11, userInfo: [NSLocalizedDescriptionKey: "Phase 26 corpus unavailable"])
    }
    let scheduler = PFPhase26CorpusScheduler(baseDirectory: corpus, datasetVersion: manifest.datasetVersion,
                                              records: acquisition.records, numLanes: 2)
    MLXRandom.seed(290_151)
    let model = PFUnifiedNeuralArchitectureV2_10M()
    let loader = PFSustainedLearningEngineV4(model: model, scheduler: scheduler, batchSize: 2, chunkSize: 1024)
    _ = try loader.migrateOrRestore(from: root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207/latest"),
                                    preserveOptimizerState: false)
    return model
}

private func loadExamples() throws -> [ReadinessExample] {
    let path = URL(fileURLWithPath: "Experiments/Phase28AR1/semantic_dataset.json")
    let data = try Data(contentsOf: path)
    let actual = CryptoKit.SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    guard actual == "cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21" else {
        throw NSError(domain: "phase29", code: 12, userInfo: [NSLocalizedDescriptionKey: "Frozen semantic dataset digest changed"])
    }
    return try JSONDecoder().decode([ReadinessExample].self, from: data)
}

private func generatedAnswer(_ model: PFUnifiedNeuralArchitectureV2_10M,
                             _ item: ReadinessExample) -> (String, Bool) {
    var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
    var current: [Float] = []
    for id in item.prefix {
        let (z, next, _, _, _) = model.forwardStep(tokenID: id, state: state, computeEntropy: false)
        eval(z)
        current = z.asArray(Float.self)
        state = next
    }
    var bytes: [UInt8] = []
    var revisionUsed = false
    for _ in 0..<64 {
        let id = current.indices.max(by: { current[$0] < current[$1] }) ?? 0
        if id == 10 || id == ByteEncoder.eosTokenId { break }
        if id == PFDialogueControlTokens.revisionToken && !revisionUsed {
            bytes.removeAll()
            revisionUsed = true
        } else if id < 256 { bytes.append(UInt8(id)) }
        else { break }
        let (z, next, _, _, _) = model.forwardStep(tokenID: Int32(id), state: state, computeEntropy: false)
        eval(z)
        current = z.asArray(Float.self)
        state = next
    }
    return (String(decoding: bytes, as: UTF8.self), revisionUsed)
}

private func normalized(_ text: String, language: String) -> String {
    text.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
        .lowercased(with: Locale(identifier: language == "tr" ? "tr_TR" : "en_US"))
}

private func evaluateDevelopment(_ model: PFUnifiedNeuralArchitectureV2_10M,
                                 _ all: [ReadinessExample]) -> [String: Any] {
    var rows: [[String: Any]] = []
    for item in all.filter({ $0.split == "development" }).sorted(by: { $0.id < $1.id }) {
        let (generated, revision) = generatedAnswer(model, item)
        rows.append(["id": item.id, "language": item.language, "pairID": item.pairID as Any? ?? NSNull(),
                     "category": item.category, "expected": item.answer, "generated": generated,
                     "correct": normalized(generated, language: item.language) == normalized(item.answer, language: item.language),
                     "revisionUsed": revision])
    }
    var languages: [[String: Any]] = []
    for lang in ["tr", "en"] {
        let subset = rows.filter { $0["language"] as? String == lang }
        let basics = subset.filter { $0["pairID"] is NSNull }
        let pairs = Dictionary(grouping: subset.filter { !($0["pairID"] is NSNull) }, by: { $0["pairID"] as! String })
        languages.append(["language": lang, "basicCorrect": basics.filter { $0["correct"] as? Bool == true }.count,
                          "basicN": basics.count, "bothCorrectPairs": pairs.values.filter { $0.count == 2 && $0.allSatisfy { $0["correct"] as? Bool == true } }.count,
                          "pairN": pairs.count, "revisionCount": subset.filter { $0["revisionUsed"] as? Bool == true }.count])
    }
    return ["languages": languages, "rows": rows]
}

private func writeJSON(_ object: [String: Any], to url: URL) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: url, options: .atomic)
}

private func saveResearchCheckpoint(_ model: PFUnifiedNeuralArchitectureV2_10M,
                                    _ optimizer: PFFP32MetalAdamW, arm: String) throws -> [String: Any] {
    let directory = URL(fileURLWithPath: "Checkpoints/phase29_research/\(arm)/latest")
    let fm = FileManager.default
    guard !fm.fileExists(atPath: directory.path) else {
        throw NSError(domain: "phase29", code: 13, userInfo: [NSLocalizedDescriptionKey: "Research checkpoint already exists: \(arm)"])
    }
    let staging = directory.deletingLastPathComponent().appendingPathComponent(".staging_\(UUID().uuidString)")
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
    guard let optimizerState = optimizer.exportBinaryState() else {
        throw NSError(domain: "phase29", code: 14, userInfo: [NSLocalizedDescriptionKey: "Optimizer state export failed"])
    }
    try optimizerState.write(to: staging.appendingPathComponent("optimizer_state.bin"), options: .atomic)
    try fm.copyItem(at: URL(fileURLWithPath: "Experiments/Phase28AR1/semantic_manifest.json"),
                    to: staging.appendingPathComponent("dataset_manifest.json"))
    let config: [String: Any] = ["arm": arm, "seed": 290_151, "steps": optimizer.stepCount,
                                 "optimizer": optimizer.identifier, "learningRate": 1e-4,
                                 "clipNorm": 1, "lambdaContext": arm == "C" || arm == "D" ? 0.3 : 0,
                                 "lambdaRobustness": arm == "B" || arm == "D" ? 0.3 : 0,
                                 "lambdaRetention": 0]
    try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("experiment_config.json"), options: .atomic)
    let metadata: [String: Any] = ["schemaVersion": 29, "architecture": model.architectureIdentifier,
                                   "globalStep": optimizer.stepCount, "sourceGlobalStep": 294_860,
                                   "weightsSHA256": digest, "hasOptimizerState": true,
                                   "hasRecurrentState": false, "hasSchedulerState": false,
                                   "researchArm": arm, "datasetSHA256": "cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21"]
    try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("metadata.json"), options: .atomic)
    try fm.moveItem(at: staging, to: directory)
    return ["directory": "Checkpoints/phase29_research/\(arm)/latest", "weightsSHA256": digest, "weightsBytes": weights.count,
            "optimizerBytes": optimizerState.count]
}

func runV2Readiness(arm: String) throws {
    guard ["baseline", "A", "B", "C", "D"].contains(arm) else {
        throw NSError(domain: "phase29", code: 15, userInfo: [NSLocalizedDescriptionKey: "Unknown arm"])
    }
    let all = try loadExamples()
    let model = try loadV2()
    let output = URL(fileURLWithPath: "Experiments/Phase29")
    if arm == "baseline" {
        try writeJSON(evaluateDevelopment(model, all), to: output.appendingPathComponent("development_baseline_v2.json"))
        print("V2 development baseline complete")
        return
    }
    let interruption = ResearchInterruptionState()
    let sigint = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .utility))
    let sigterm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .utility))
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    sigint.setEventHandler { interruption.request() }
    sigterm.setEventHandler { interruption.request() }
    sigint.resume()
    sigterm.resume()
    defer {
        sigint.cancel(); sigterm.cancel()
        signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL)
    }
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    let training = all.filter { $0.split == "train" }
    let start = Date()
    var history: [[String: Any]] = []
    var supervisedBytes = 0, generatedDeviationSteps = 0, nonfinite = false
    for step in 1...100 {
        if interruption.isRequested { print("Graceful interruption requested before step \(step)"); break }
        let lang = step % 2 == 1 ? "en" : "tr"
        let index = (step - 1) / 2
        let basic = training.filter { $0.language == lang && $0.pairID == nil }.sorted { $0.id < $1.id }
        let pairs = Dictionary(grouping: training.filter { $0.language == lang && $0.pairID != nil }, by: { $0.pairID! })
            .sorted { $0.key < $1.key }.map { $0.value.sorted { $0.id < $1.id } }
        let chosenBasic = basic[(index * 37) % basic.count]
        let chosenPair = pairs[(index * 17) % pairs.count]
        let robust = correctedPrefixTokens(model, chosenBasic)
        if robust.deviated { generatedDeviationSteps += 1 }
        let current = model.parameters
        let keys = current.keys.sorted()
        let values = keys.map { current[$0]! }
        let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
            var map: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { map[key] = parameters[index] }
            model.parameters = map
            return [objective(model, arm: arm, basic: chosenBasic, pair: chosenPair, robust: robust)]
        }, argumentNumbers: Array(values.indices))
        let (losses, gradients) = vg(values)
        var gradientMap: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { gradientMap[key] = gradients[index] }
        let (clipped, gradientNorm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1)
        eval(losses[0], gradientNorm)
        let loss = Double(losses[0].item(Float.self))
        let norm = Double(gradientNorm.item(Float.self))
        if !loss.isFinite || !norm.isFinite {
            nonfinite = true
            history.append(["step": step, "nonfinite": true])
            break
        }
        var updated = current
        optimizer.update(parameters: &updated, gradients: clipped)
        model.parameters = updated
        supervisedBytes += chosenBasic.answerTokens.count + chosenPair.reduce(0) { $0 + $1.answerTokens.count }
        if step == 1 || step % 10 == 0 {
            history.append(["step": step, "loss": loss, "gradientNorm": norm,
                            "supervisedAnswerBytes": supervisedBytes,
                            "elapsedSeconds": Date().timeIntervalSince(start),
                            "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes()])
            try writeJSON(["arm": arm, "history": history, "step": step],
                          to: output.appendingPathComponent("training_\(arm)_progress.json"))
        }
    }
    let duration = Date().timeIntervalSince(start)
    let development = evaluateDevelopment(model, all)
    try writeJSON(development, to: output.appendingPathComponent("development_\(arm).json"))
    let checkpoint = try saveResearchCheckpoint(model, optimizer, arm: arm)
    try writeJSON(["arm": arm, "steps": optimizer.stepCount, "nonfinite": nonfinite,
                   "interrupted": interruption.isRequested,
                   "optimizer": optimizer.identifier, "learningRate": 1e-4, "clipNorm": 1,
                   "lambdaContext": arm == "C" || arm == "D" ? 0.3 : 0,
                   "lambdaRobustness": arm == "B" || arm == "D" ? 0.3 : 0,
                   "lambdaRetention": 0, "seed": 290_151,
                   "supervisedAnswerBytes": supervisedBytes,
                   "generatedDeviationSteps": generatedDeviationSteps,
                   "trainingSeconds": duration,
                   "effectiveAnswerBytesPerSecond": Double(supervisedBytes) / max(duration, 1e-9),
                   "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
                   "history": history, "checkpoint": checkpoint,
                   "developmentSummary": development["languages"]!],
                  to: output.appendingPathComponent("training_\(arm).json"))
    print("Arm \(arm): \(optimizer.stepCount) steps, \(duration) s")
}

func runV2GradientCheck() throws {
    let all = try loadExamples().filter { $0.split == "train" && $0.language == "en" }
    let basic = all.first { $0.pairID == nil }!
    let pair = Dictionary(grouping: all.filter { $0.pairID != nil }, by: { $0.pairID! })
        .sorted { $0.key < $1.key }.first!.value.sorted { $0.id < $1.id }
    let model = try loadV2()
    let robust = correctedPrefixTokens(model, basic)
    let original = model.wFinalOut
    let originalValues = original.asArray(Float.self)
    let epsilon: Float = 0.01
    var results: [[String: Any]] = []
    for arm in ["A", "B", "C", "D"] {
        model.wFinalOut = original
        let vg = valueAndGrad({ (weights: [MLXArray]) -> [MLXArray] in
            model.wFinalOut = weights[0]
            return [objective(model, arm: arm, basic: basic, pair: pair, robust: robust)]
        }, argumentNumbers: [0])
        let (losses, gradients) = vg([original])
        eval(losses[0], gradients[0])
        let grad = gradients[0].asArray(Float.self)
        let index = grad.indices.max(by: { abs(grad[$0]) < abs(grad[$1]) }) ?? 0
        var plus = originalValues, minus = originalValues
        plus[index] += epsilon; minus[index] -= epsilon
        model.wFinalOut = MLXArray(plus).reshaped(original.shape)
        let plusLoss = objective(model, arm: arm, basic: basic, pair: pair, robust: robust)
        eval(plusLoss)
        model.wFinalOut = MLXArray(minus).reshaped(original.shape)
        let minusLoss = objective(model, arm: arm, basic: basic, pair: pair, robust: robust)
        eval(minusLoss)
        let finite = Double(plusLoss.item(Float.self) - minusLoss.item(Float.self)) / (2 * Double(epsilon))
        let automatic = Double(grad[index])
        let relative = abs(automatic - finite) / max(1e-5, abs(finite))
        results.append(["arm": arm, "loss": Double(losses[0].item(Float.self)),
                        "weightFlatIndex": index, "automaticGradient": automatic,
                        "finiteDifferenceGradient": finite, "relativeError": relative,
                        "finite": automatic.isFinite && finite.isFinite,
                        "pass": relative <= 0.05 && automatic.isFinite && finite.isFinite])
    }
    model.wFinalOut = original
    let report: [String: Any] = ["tf32Enabled": false, "epsilon": epsilon,
                                 "datasetSHA256": "cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21",
                                 "generatedPrefixDeviated": robust.deviated, "arms": results,
                                 "pass": results.allSatisfy { $0["pass"] as? Bool == true }]
    try writeJSON(report, to: URL(fileURLWithPath: "Experiments/Phase29/gradient_check.json"))
    print("Phase 29A objective gradient check: \(report["pass"]!)")
}
