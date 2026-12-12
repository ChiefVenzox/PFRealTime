import Foundation
import CryptoKit
import Dispatch
import Darwin
import MLX
import PFCore
import PFTraining

func r4PairEval(_ model: PFRelationalBindingEngineV1, pairs: [R4Pair], raw: Bool,
                disableMemory: Bool = false, disableWrites: Bool = false,
                disableReads: Bool = false) -> [String: Any] {
    let start = Date()
    var hits = 0, individual = 0, identical = 0, valid = 0, rows: [[String: Any]] = []
    for pair in pairs {
        let left = model.generate(pair.left.prefix, disableMemory: disableMemory,
                                  disableWrites: disableWrites, disableReads: disableReads)
        let right = model.generate(pair.right.prefix, disableMemory: disableMemory,
                                   disableWrites: disableWrites, disableReads: disableReads)
        let l = left == pair.left.answer, r = right == pair.right.answer
        hits += l && r ? 1 : 0
        individual += (l ? 1 : 0) + (r ? 1 : 0)
        identical += left == right ? 1 : 0
        valid += left.utf8.count == 1 ? 1 : 0
        valid += right.utf8.count == 1 ? 1 : 0
        if raw { rows.append(["pairID": pair.id, "language": pair.language,
                              "expectedLeft": pair.left.answer, "expectedRight": pair.right.answer,
                              "generatedLeft": left, "generatedRight": right,
                              "bothCorrect": l && r]) }
    }
    return ["pairCount": pairs.count, "bothCorrectPairs": hits,
            "bothCorrectWilson95": r4Wilson(hits, pairs.count),
            "individualCorrect": individual, "identicalOutputPairs": identical,
            "validOneByteVariants": valid, "evaluationSeconds": Date().timeIntervalSince(start),
            "generation": "independent unrestricted greedy; max 12 bytes; exact one-byte answer",
            "rows": rows]
}

private func r4Save(_ model: PFRelationalBindingEngineV1, optimizer: PFFP32MetalAdamW,
                    seed: UInt64, steps: Int) throws -> [String: Any] {
    let relative = "Checkpoints/phase29ar4_research/standalone_\(model.mode)_seed\(seed)_steps\(steps)/latest"
    let target = URL(fileURLWithPath: relative)
    let fm = FileManager.default
    eval(Array(model.parameters.values))
    var arrays: [String: [Float]] = [:], shapes: [String: [Int]] = [:]
    for key in model.parameters.keys.sorted() {
        arrays[key] = model.parameters[key]!.asArray(Float.self)
        shapes[key] = model.parameters[key]!.shape
    }
    let weightData = try PropertyListSerialization.data(fromPropertyList: arrays, format: .binary, options: 0)
    let digest = r4SHA(weightData)
    if fm.fileExists(atPath: target.path) {
        let prior = try Data(contentsOf: target.appendingPathComponent("weights.bin"))
        guard r4SHA(prior) == digest else { throw R4Error("Existing R4 checkpoint differs: \(relative)") }
        let manifest = target.appendingPathComponent("dataset_manifest.json")
        if !fm.fileExists(atPath: manifest.path) {
            try fm.copyItem(at: r4Directory.appendingPathComponent("dataset_manifest.json"), to: manifest)
        }
        let verifier = Process()
        verifier.executableURL = URL(fileURLWithPath: "Integrations/PFControlPlane/.build/release/pfcontrol")
        verifier.arguments = ["write-manifest", relative]
        try verifier.run(); verifier.waitUntilExit()
        guard verifier.terminationStatus == 0 else { throw R4Error("Existing PFControlPlane manifest failed") }
        return ["directory": relative, "weightsSHA256": digest,
                "weightsBytes": prior.count, "reusedByteIdenticalCheckpoint": true]
    }
    let staging = target.deletingLastPathComponent().appendingPathComponent(".staging_\(UUID().uuidString)")
    try fm.createDirectory(at: staging, withIntermediateDirectories: true)
    try weightData.write(to: staging.appendingPathComponent("weights.bin"), options: .atomic)
    try JSONSerialization.data(withJSONObject: shapes, options: [.sortedKeys])
        .write(to: staging.appendingPathComponent("shapes.json"), options: .atomic)
    guard let state = optimizer.exportBinaryState() else { throw R4Error("Optimizer export failed") }
    try state.write(to: staging.appendingPathComponent("optimizer_state.bin"), options: .atomic)
    try fm.copyItem(at: r4Directory.appendingPathComponent("dataset_manifest.json"),
                    to: staging.appendingPathComponent("dataset_manifest.json"))
    let config: [String: Any] = ["mode": model.mode, "seed": seed, "steps": steps,
                                 "learningRate": 1e-3, "beta1": 0.9, "beta2": 0.995,
                                 "epsilon": 1e-8, "weightDecay": 0, "clipNorm": 1,
                                 "datasetGeneratorVersion": 1, "backboneFrozen": true,
                                 "generalLanguageReplayTargets": 0]
    try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("experiment_config.json"), options: .atomic)
    let metadata: [String: Any] = ["schemaVersion": 29, "architecture": "PFRelationalBindingEngineV1-\(model.mode)",
                                   "globalStep": steps, "weightsSHA256": digest,
                                   "parameterCount": model.parameterCount, "hasOptimizerState": true,
                                   "hasRecurrentState": false, "hasSchedulerState": false,
                                   "researchOnly": true, "backboneSource": r4V2Source.path]
    try JSONSerialization.data(withJSONObject: metadata, options: [.prettyPrinted, .sortedKeys])
        .write(to: staging.appendingPathComponent("metadata.json"), options: .atomic)
    try fm.moveItem(at: staging, to: target)
    let verifier = Process()
    verifier.executableURL = URL(fileURLWithPath: "Integrations/PFControlPlane/.build/release/pfcontrol")
    verifier.arguments = ["write-manifest", relative]
    try verifier.run(); verifier.waitUntilExit()
    guard verifier.terminationStatus == 0 else { throw R4Error("PFControlPlane manifest failed") }
    return ["directory": relative, "weightsSHA256": digest,
            "weightsBytes": weightData.count, "optimizerStateBytes": state.count]
}

func r4LoadCandidate(mode: String, seed: UInt64, steps: Int) throws -> PFRelationalBindingEngineV1 {
    let model = PFRelationalBindingEngineV1(mode: mode, seed: seed)
    let directory = URL(fileURLWithPath: "Checkpoints/phase29ar4_research/standalone_\(mode)_seed\(seed)_steps\(steps)/latest")
    let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("metadata.json"))) as! [String: Any]
    let weights = try Data(contentsOf: directory.appendingPathComponent("weights.bin"))
    guard r4SHA(weights) == metadata["weightsSHA256"] as? String else { throw R4Error("R4 checkpoint digest mismatch") }
    guard let arrays = try PropertyListSerialization.propertyList(from: weights, format: nil) as? [String: [Float]],
          let shapes = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("shapes.json"))) as? [String: [Int]] else {
        throw R4Error("R4 checkpoint invalid")
    }
    var parameters: [String: MLXArray] = [:]
    for (key, values) in arrays {
        guard let shape = shapes[key], shape.reduce(1, *) == values.count else { throw R4Error("R4 shape mismatch") }
        parameters[key] = MLXArray(values).reshaped(shape)
    }
    guard parameters.count == model.parameters.count else { throw R4Error("R4 parameter keys mismatch") }
    model.parameters = parameters
    return model
}

func runR4Training(mode: String, seed: UInt64, steps: Int) throws {
    guard ["memory", "recurrent"].contains(mode), [291401,291402,291403].contains(seed),
          [100,400,1000,2000].contains(steps) else { throw R4Error("Unfrozen training mode/seed/budget") }
    let dataset = try r4Read("dataset_audit.json")
    let op = try r4Read("operator_correctness.json")
    let gradients = try r4Read("gradient_validation.json")
    let numerical = try r4Read("reset_numerical_audit.json")
    guard dataset["allPairAndReferenceChecksPass"] as? Bool == true,
          op["pass"] as? Bool == true,
          gradients["pass"] as? Bool == true,
          numerical["passForStandalone"] as? Bool == true else { throw R4Error("Pretraining gate failed") }
    let model = PFRelationalBindingEngineV1(mode: mode, seed: seed)
    guard model.parameterCount <= 101_303 else { throw R4Error("Parameter ceiling exceeded") }
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-3, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 0, maxNormalizedStep: 20)
    let stop = R4StopFlag()
    let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .utility))
    let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .utility))
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN)
    intSource.setEventHandler { stop.request() }; termSource.setEventHandler { stop.request() }
    intSource.resume(); termSource.resume()
    defer { intSource.cancel(); termSource.cancel(); signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL) }
    let started = Date()
    var lossHistory: [[String: Any]] = [], unique = Set<String>()
    var targets = 0, positions = 0, nonfinite = false, stopReason = "budget"
    for step in 1...steps {
        if stop.requested { stopReason = "signal"; break }
        if Date().timeIntervalSince(started) > 20 * 60 { stopReason = "wall_ceiling"; break }
        if MemoryTracker.peakResidentMemoryBytes() > 22 * 1024 * 1024 * 1024 { stopReason = "rss_ceiling"; break }
        let pair = R4EpisodeEngine.pair(seed: seed, index: step-1)
        unique.insert("\(pair.target)|\(pair.relation)|\(pair.values.0)|\(pair.values.1)")
        targets += pair.left.answer.utf8.count + pair.right.answer.utf8.count + 2
        positions += pair.left.tokens.count + pair.right.tokens.count - 2
        let current = model.parameters
        let keys = current.keys.sorted(), values = keys.map { current[$0]! }
        let vg = valueAndGrad({ (arrays: [MLXArray]) -> [MLXArray] in
            model.parameters = Dictionary(uniqueKeysWithValues: zip(keys, arrays))
            return [(model.loss(pair.left) + model.loss(pair.right)) / 2]
        }, argumentNumbers: Array(values.indices))
        let (loss, gradientArrays) = vg(values)
        let gradients = Dictionary(uniqueKeysWithValues: zip(keys, gradientArrays))
        let (clipped, gradientNorm) = GradientEngine.clipGradientsGPU(gradients, maxNorm: 1)
        eval(loss[0], gradientNorm)
        let lossValue = Double(loss[0].item(Float.self)), gradValue = Double(gradientNorm.item(Float.self))
        if !lossValue.isFinite || !gradValue.isFinite { nonfinite = true; stopReason = "nonfinite"; break }
        var updated = current
        optimizer.update(parameters: &updated, gradients: clipped)
        model.parameters = updated
        if step == 1 || step % 25 == 0 || step == steps {
            lossHistory.append(["step": step, "loss": lossValue,
                                "gradientNorm": gradValue, "seconds": Date().timeIntervalSince(started)])
            try r4Write(["mode": mode, "seed": seed, "requestedSteps": steps,
                         "completedSteps": optimizer.stepCount, "history": lossHistory],
                        "progress_\(mode)_seed\(seed)_steps\(steps).json")
            print("R4 \(mode) seed \(seed) step \(step) loss \(lossValue)")
            fflush(stdout)
        }
    }
    let trainSeconds = Date().timeIntervalSince(started)
    var evaluations: [String: Any] = [:]
    for (name, evalSeed, count) in [("train", seed, 16), ("iid", UInt64(291501), 32),
                                    ("composition", UInt64(291502), 32)] {
        let partition = name == "train" ? "train" : name
        let pairs = (0..<count).map { R4EpisodeEngine.pair(seed: evalSeed, index: $0, partition: partition) }
        evaluations[name] = r4PairEval(model, pairs: pairs, raw: true)
    }
    let checkpoint: [String: Any] = optimizer.stepCount == steps && !nonfinite ?
        try r4Save(model, optimizer: optimizer, seed: seed, steps: steps) : ["notSaved": stopReason]
    try r4Write(["mode": mode, "seed": seed, "requestedSteps": steps,
                 "completedSteps": optimizer.stepCount, "stopReason": stopReason,
                 "nonfinite": nonfinite, "parameterCount": model.parameterCount,
                 "backboneFrozen": true, "backboneParameters": 10_130_329,
                 "mainAnswerTargets": targets, "forwardTokenPositions": positions,
                 "uniqueSemanticTasks": unique.count, "generalLanguageReplayTargets": 0,
                 "trainingSeconds": trainSeconds,
                 "wallSecondsIncludingEvaluation": Date().timeIntervalSince(started),
                 "optimizerStateBytes": optimizer.persistentStateMemoryBytes,
                 "memory": r4Memory(), "history": lossHistory,
                 "evaluations": evaluations, "checkpoint": checkpoint],
                "training_\(mode)_seed\(seed)_steps\(steps).json")
}

/// Recovery of a completed run whose checkpoint manifest failed after the weights were atomically saved.
/// It never retrains or rewrites the checkpoint weights; original resource peak is marked unavailable.
func finalizeR4RecoveredRun(mode: String, seed: UInt64, steps: Int) throws {
    let progress = try r4Read("progress_\(mode)_seed\(seed)_steps\(steps).json")
    guard progress["completedSteps"] as? Int == steps,
          let history = progress["history"] as? [[String: Any]],
          let trainingSeconds = history.last?["seconds"] as? Double else {
        throw R4Error("No completed run to recover")
    }
    let model = try r4LoadCandidate(mode: mode, seed: seed, steps: steps)
    var targets = 0, positions = 0, unique = Set<String>()
    for step in 1...steps {
        let pair = R4EpisodeEngine.pair(seed: seed, index: step-1)
        targets += pair.left.answer.utf8.count + pair.right.answer.utf8.count + 2
        positions += pair.left.tokens.count + pair.right.tokens.count - 2
        unique.insert("\(pair.target)|\(pair.relation)|\(pair.values.0)|\(pair.values.1)")
    }
    let start = Date()
    var evaluations: [String: Any] = [:]
    for (name, evalSeed, count) in [("train", seed, 16), ("iid", UInt64(291501), 32),
                                    ("composition", UInt64(291502), 32)] {
        let pairs = (0..<count).map { R4EpisodeEngine.pair(seed: evalSeed, index: $0, partition: name) }
        evaluations[name] = r4PairEval(model, pairs: pairs, raw: true)
    }
    let path = "Checkpoints/phase29ar4_research/standalone_\(mode)_seed\(seed)_steps\(steps)/latest"
    let directory = URL(fileURLWithPath: path)
    let digest = r4SHA(try Data(contentsOf: directory.appendingPathComponent("weights.bin")))
    let optimizerBytes = try FileManager.default.attributesOfItem(atPath: directory.appendingPathComponent("optimizer_state.bin").path)[.size] as? Int ?? 0
    try r4Write(["mode": mode, "seed": seed, "requestedSteps": steps,
                 "completedSteps": steps, "stopReason": "budget", "nonfinite": false,
                 "parameterCount": model.parameterCount, "backboneFrozen": true,
                 "backboneParameters": 10_130_329, "mainAnswerTargets": targets,
                 "forwardTokenPositions": positions, "uniqueSemanticTasks": unique.count,
                 "generalLanguageReplayTargets": 0, "trainingSeconds": trainingSeconds,
                 "evaluationRecoverySeconds": Date().timeIntervalSince(start),
                 "optimizerStateBytes": optimizerBytes,
                 "trainingPeakRSSBytes": NSNull(),
                 "resourceLimit": "Original training peak was not captured after the post-save manifest failure; recovery process memory is not a training peak",
                 "recoveredAfterManifestFailure": true, "history": history,
                 "evaluations": evaluations,
                 "checkpoint": ["directory": path, "weightsSHA256": digest,
                                "manifestVerified": true, "weightsRewritten": false]],
                "training_\(mode)_seed\(seed)_steps\(steps).json")
}
