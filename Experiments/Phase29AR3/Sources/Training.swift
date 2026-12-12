import Foundation
import CryptoKit
import Dispatch
import Darwin
import Metal
import MLX
import PFCore
import PFNeural
import PFTraining

private final class R3StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var requestedValue = false
    func request() { lock.lock(); requestedValue = true; lock.unlock() }
    var requested: Bool { lock.lock(); defer { lock.unlock() }; return requestedValue }
}

private func answerLoss(_ model: PFUnifiedNeuralArchitectureV2_10M,
                        _ example: SemanticRecord) -> MLXArray {
    model.loss(tokens: MLXArray(example.tokens).reshaped([1, example.tokens.count]),
               lossMask: MLXArray(example.mask).reshaped([1, example.mask.count]),
               isDocumentStart: true).loss
}

private func firstByteLogitMargin(_ model: PFUnifiedNeuralArchitectureV2_10M,
                                  _ example: SemanticRecord,
                                  common: [Int32], correct: Int32, alternate: Int32) -> MLXArray {
    let tokens = example.prefix + common
    let logits = model.forwardSequence(tokens: MLXArray(tokens).reshaped([1, tokens.count]),
                                       isDocumentStart: true).logits
    let last = logits[0..., (tokens.count - 1)..<tokens.count, 0...].reshaped([model.vocabSize])
    return last[Int(correct)] - last[Int(alternate)]
}

private func r3Objective(_ model: PFUnifiedNeuralArchitectureV2_10M,
                         _ pair: DynamicEpisodePair, arm: String) -> MLXArray {
    var value = (answerLoss(model, pair.left) + answerLoss(model, pair.right)) / 2
    if arm == "C" {
        let first = firstDifferentBytes(pair.left.answer, pair.right.answer)
        let left = firstByteLogitMargin(model, pair.left, common: first.common,
                                        correct: first.a, alternate: first.b)
        let right = firstByteLogitMargin(model, pair.right, common: first.common,
                                         correct: first.b, alternate: first.a)
        value = value + Float(0.3) *
            (softplusStable(MLXArray(Float(0.2)) - left) +
             softplusStable(MLXArray(Float(0.2)) - right)) / 2
    }
    return value
}

private func saveR3(_ model: PFUnifiedNeuralArchitectureV2_10M,
                    optimizer: PFFP32MetalAdamW, arm: String,
                    seed: UInt64, steps: Int) throws -> [String: Any] {
    let relative = "Checkpoints/phase29ar3_research/\(arm)_seed\(seed)_steps\(steps)/latest"
    let target = URL(fileURLWithPath: relative)
    let fm = FileManager.default
    guard !fm.fileExists(atPath: target.path) else { throw ResearchError("R3 checkpoint already exists: \(relative)") }
    let staging = target.deletingLastPathComponent().appendingPathComponent(".staging_\(UUID().uuidString)")
    try fm.createDirectory(at: staging, withIntermediateDirectories: true)
    let params = model.parameters
    eval(Array(params.values))
    var arrays: [String: [Float]] = [:], shapes: [String: [Int]] = [:]
    for name in params.keys.sorted() {
        arrays[name] = params[name]!.asArray(Float.self)
        shapes[name] = params[name]!.shape
    }
    let weights = try PropertyListSerialization.data(fromPropertyList: arrays, format: .binary, options: 0)
    let digest = SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
    try weights.write(to: staging.appendingPathComponent("weights.bin"), options: .atomic)
    try JSONSerialization.data(withJSONObject: shapes, options: [.sortedKeys])
        .write(to: staging.appendingPathComponent("shapes.json"), options: .atomic)
    guard let optimizerState = optimizer.exportBinaryState() else { throw ResearchError("Optimizer export failed") }
    try optimizerState.write(to: staging.appendingPathComponent("optimizer_state.bin"), options: .atomic)
    try fm.copyItem(at: researchDirectory.appendingPathComponent("dataset_manifest.json"),
                    to: staging.appendingPathComponent("dataset_manifest.json"))
    let config: [String: Any] = ["arm": arm, "seed": seed, "steps": steps,
                                 "learningRate": 1e-4, "clipNorm": 1,
                                 "decisionWeight": arm == "C" ? 0.3 : 0,
                                 "generalReplayWeight": 0, "generatorVersion": 1]
    try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("experiment_config.json"), options: .atomic)
    let datasetDigest = SHA256.hash(data: try Data(contentsOf: researchDirectory.appendingPathComponent("dataset_manifest.json")))
        .map { String(format: "%02x", $0) }.joined()
    let meta: [String: Any] = ["schemaVersion": 29, "architecture": model.architectureIdentifier,
                                "globalStep": 294860 + steps, "sourceGlobalStep": 294860,
                                "weightsSHA256": digest, "hasOptimizerState": true,
                                "hasRecurrentState": false, "hasSchedulerState": false,
                                "researchArm": arm, "researchSeed": seed,
                                "datasetSHA256": datasetDigest]
    try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("metadata.json"), options: .atomic)
    try fm.moveItem(at: staging, to: target)
    let verifier = Process()
    verifier.executableURL = URL(fileURLWithPath: "Integrations/PFControlPlane/.build/release/pfcontrol")
    verifier.arguments = ["write-manifest", relative]
    try verifier.run()
    verifier.waitUntilExit()
    guard verifier.terminationStatus == 0 else { throw ResearchError("PFControlPlane manifest failed") }
    return ["directory": relative, "weightsSHA256": digest,
            "weightsBytes": weights.count, "optimizerBytes": optimizerState.count]
}

func loadR3Candidate(arm: String, seed: UInt64, steps: Int) throws -> PFUnifiedNeuralArchitectureV2_10M {
    let model = try loadV2(seed: seed)
    let directory = URL(fileURLWithPath:
        "Checkpoints/phase29ar3_research/\(arm)_seed\(seed)_steps\(steps)/latest")
    let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("metadata.json"))) as! [String: Any]
    let weights = try Data(contentsOf: directory.appendingPathComponent("weights.bin"))
    let digest = SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
    guard digest == metadata["weightsSHA256"] as? String else { throw ResearchError("R3 checkpoint digest mismatch") }
    guard let arrays = try PropertyListSerialization.propertyList(from: weights, format: nil) as? [String: [Float]],
          let shapes = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("shapes.json"))) as? [String: [Int]] else {
        throw ResearchError("R3 checkpoint format invalid")
    }
    var params: [String: MLXArray] = [:]
    for (name, values) in arrays {
        guard let shape = shapes[name], shape.reduce(1, *) == values.count else {
            throw ResearchError("R3 checkpoint shape mismatch")
        }
        params[name] = MLXArray(values).reshaped(shape)
    }
    guard params.keys.count == model.parameters.keys.count else { throw ResearchError("R3 parameter keys incomplete") }
    model.parameters = params
    return model
}

private func memoryPressure() -> [String: Any] {
    var result: [String: Any] = ["peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
                                 "physicalMemoryBytes": ProcessInfo.processInfo.physicalMemory]
    if let device = MTLCreateSystemDefaultDevice() {
        result["metalCurrentAllocatedBytes"] = device.currentAllocatedSize
        result["metalRecommendedWorkingSetBytes"] = device.recommendedMaxWorkingSetSize
    }
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/memory_pressure")
    process.arguments = ["-Q"]
    let pipe = Pipe()
    process.standardOutput = pipe
    if (try? process.run()) != nil {
        process.waitUntilExit()
        let output = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        if let line = output.components(separatedBy: .newlines).first(where: { $0.contains("System-wide memory free percentage:") }),
           let raw = line.split(separator: ":").last,
           let free = Double(raw.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "%", with: "")) {
            result["systemFreePercent"] = free
        }
    }
    return result
}

func runR3Training(arm: String, seed: UInt64, steps: Int) throws {
    guard ["A", "B", "C"].contains(arm), [291301, 291302, 291303].contains(seed),
          [100, 400, 1000, 2000].contains(steps) else { throw ResearchError("Unfrozen arm, seed or budget") }
    let reset = try JSONSerialization.jsonObject(with: Data(contentsOf: researchDirectory.appendingPathComponent("reset_numerical_audit.json"))) as! [String: Any]
    guard reset["safeForV2Training"] as? Bool == true else { throw ResearchError("V2 reset gate not cleared") }
    let dataset = try JSONSerialization.jsonObject(with: Data(contentsOf: researchDirectory.appendingPathComponent("dataset_leakage_audit.json"))) as! [String: Any]
    guard dataset["partitionRulesPass"] as? Bool == true else { throw ResearchError("Dataset gate not cleared") }
    let model = try loadV2(seed: seed)
    guard model.parameterCount == 10_130_329 else { throw ResearchError("V2 parameter ceiling changed") }
    let original = model.parameters
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    let stop = R3StopFlag()
    let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .utility))
    let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .utility))
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN)
    intSource.setEventHandler { stop.request() }; termSource.setEventHandler { stop.request() }
    intSource.resume(); termSource.resume()
    defer { intSource.cancel(); termSource.cancel(); signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL) }
    let started = Date()
    var history: [[String: Any]] = []
    var uniqueSemantic = Set<String>(), uniquePrompts = Set<String>()
    var mainTargets = 0, cumulativeForwardTokens = 0, decisionTargets = 0
    var lengths: [Int] = []
    var nonfinite = false, stopReason = "budget"
    for step in 1...steps {
        if stop.requested { stopReason = "signal"; break }
        if Date().timeIntervalSince(started) > 45 * 60 { stopReason = "wall_ceiling"; break }
        if MemoryTracker.peakResidentMemoryBytes() > 22 * 1024 * 1024 * 1024 {
            stopReason = "rss_ceiling"; break
        }
        let pair = PFDynamicRelationalEpisodeEngine.trainingPair(seed: seed, step: step, arm: arm)
        uniqueSemantic.insert(pair.semanticTaskKey)
        uniquePrompts.insert(pair.left.context + "|" + pair.left.question)
        uniquePrompts.insert(pair.right.context + "|" + pair.right.question)
        mainTargets += pair.left.answerBytes.count + pair.right.answerBytes.count
        cumulativeForwardTokens += pair.left.tokens.count + pair.right.tokens.count - 2
        lengths.append(pair.left.tokens.count); lengths.append(pair.right.tokens.count)
        if arm == "C" { decisionTargets += 2 }
        let current = model.parameters
        let keys = current.keys.sorted(), values = keys.map { current[$0]! }
        let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
            var mapped: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { mapped[key] = parameters[index] }
            model.parameters = mapped
            return [r3Objective(model, pair, arm: arm)]
        }, argumentNumbers: Array(values.indices))
        let (loss, gradients) = vg(values)
        var gradientMap: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { gradientMap[key] = gradients[index] }
        let (clipped, norm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1)
        eval(loss[0], norm)
        let lossValue = Double(loss[0].item(Float.self))
        if !lossValue.isFinite || !norm.item(Float.self).isFinite {
            nonfinite = true; stopReason = "nonfinite"; break
        }
        var updated = current
        optimizer.update(parameters: &updated, gradients: clipped)
        model.parameters = updated
        if step == 1 || step % 25 == 0 || step == steps {
            history.append(["step": step, "loss": lossValue,
                            "gradientNorm": Double(norm.item(Float.self)),
                            "trainingSeconds": Date().timeIntervalSince(started)])
            try writeJSON(["arm": arm, "seed": seed, "requestedSteps": steps,
                           "completedSteps": optimizer.stepCount, "history": history],
                          "progress_\(arm)_seed\(seed)_steps\(steps).json")
            print("train \(arm) seed \(seed) step \(step) loss \(lossValue)")
            fflush(stdout)
        }
    }
    let trainingSeconds = Date().timeIntervalSince(started)
    let trainPairs = (1...min(16, steps)).map {
        PFDynamicRelationalEpisodeEngine.trainingPair(seed: seed, step: $0, arm: arm)
    }
    let trainingEval = evaluateR3Pairs(model, pairs: trainPairs, detailed: false)
    var development: [String: Any] = [:]
    for partition in [EpisodePartition.iidDevelopment, .compositionalDevelopment] {
        for language in ["en", "tr"] {
            let key = "\(partition.rawValue)_\(language)"
            development[key] = evaluateR3Pairs(model,
                pairs: r3ScreenPairs(partition, language: language), detailed: false)
        }
    }
    let checkpoint: [String: Any] = optimizer.stepCount == steps && !nonfinite ?
        try saveR3(model, optimizer: optimizer, arm: arm, seed: seed, steps: steps) :
        ["notSaved": stopReason]
    let tracked = ["embedding", "mem_wKey", "mem_wQuery", "mem_wVal", "wFinalOut"]
    let updates = Dictionary(uniqueKeysWithValues: tracked.compactMap { name -> (String, Double)? in
        guard let before = original[name], let after = model.parameters[name] else { return nil }
        return (name, normOf(after - before) / max(normOf(before), 1e-12))
    })
    let lengthsDigest = SHA256.hash(data: Data(lengths.map(String.init).joined(separator: ",").utf8))
        .map { String(format: "%02x", $0) }.joined()
    let pressure = memoryPressure()
    try writeJSON(["arm": arm, "seed": seed, "requestedSteps": steps,
                   "completedSteps": optimizer.stepCount, "stopReason": stopReason,
                   "nonfinite": nonfinite, "sourceCheckpoint": v2Source.path,
                   "sourceStep": 294860, "parameterCount": model.parameterCount,
                   "optimizer": optimizer.identifier, "optimizerStateBytes": optimizer.persistentStateMemoryBytes,
                   "trainingSeconds": trainingSeconds, "wallSecondsIncludingEvaluation": Date().timeIntervalSince(started),
                   "mainAnswerTargets": mainTargets, "decisionAuxiliaryTargets": decisionTargets,
                   "uniqueExactPromptVariants": uniquePrompts.count,
                   "uniqueSemanticTasks": uniqueSemantic.count,
                   "cumulativeForwardTokenPositions": cumulativeForwardTokens,
                   "forwardSequenceCallsPerStep": arm == "C" ? 4 : 2,
                   "totalForwardSequenceCalls": optimizer.stepCount * (arm == "C" ? 4 : 2),
                   "backwardGraphCount": optimizer.stepCount,
                   "generalLanguageReplayTargets": 0,
                   "sequenceTokenCountSHA256": lengthsDigest,
                   "relativeParameterUpdates": updates,
                   "trainingFreeGeneration": trainingEval,
                   "developmentScreen": development,
                   "memory": pressure, "checkpoint": checkpoint, "history": history],
                  "training_\(arm)_seed\(seed)_steps\(steps).json")
}
