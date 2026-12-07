import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFNeural
import PFTraining

private func batchExamples(_ all: [SemanticExample], split: String)
    -> (basic: [SemanticExample], pairs: [[SemanticExample]]) {
    let chosen = all.filter { $0.split == split }
    let basic = chosen.filter { $0.pairID == nil }.sorted {
        ($0.category, $0.id) < ($1.category, $1.id)
    }
    let pairs = Dictionary(grouping: chosen.filter { $0.pairID != nil }, by: { $0.pairID! })
        .sorted { $0.key < $1.key }.map { $0.value.sorted { $0.id < $1.id } }
    return (basic, pairs)
}

private func modelLoss(_ model: PFUnifiedNeuralArchitectureV2_10M,
                       _ example: SemanticExample, masked: Bool) -> MLXArray {
    let ids = example.allTokens
    let tokens = MLXArray(ids).reshaped([1, ids.count])
    let mask = masked ? MLXArray(example.allMask).reshaped([1, ids.count]) : nil
    return model.loss(tokens: tokens, lossMask: mask, isDocumentStart: true).loss
}

private func wrongAnswer(_ example: SemanticExample) -> SemanticExample {
    SemanticExample(id: example.id + "-wrong", split: example.split, language: example.language,
                    category: example.category, pairID: example.pairID, context: example.context,
                    question: example.question, answer: example.alternative,
                    alternative: example.answer)
}

private func marginLoss(_ model: PFUnifiedNeuralArchitectureV2_10M,
                        _ pair: [SemanticExample]) -> MLXArray {
    precondition(pair.count == 2)
    let a = modelLoss(model, pair[0], masked: true)
    let aw = modelLoss(model, wrongAnswer(pair[0]), masked: true)
    let b = modelLoss(model, pair[1], masked: true)
    let bw = modelLoss(model, wrongAnswer(pair[1]), masked: true)
    let margin = MLXArray(Float(0.2))
    return (log(MLXArray(Float(1)) + exp(margin - (aw - a))) +
            log(MLXArray(Float(1)) + exp(margin - (bw - b)))) / 2
}

private func objective(_ model: PFUnifiedNeuralArchitectureV2_10M,
                       arm: String, basic: SemanticExample, pair: [SemanticExample]) -> MLXArray {
    switch arm {
    case "standard":
        return (modelLoss(model, basic, masked: false) + modelLoss(model, pair[0], masked: false) +
                modelLoss(model, pair[1], masked: false)) / 3
    case "masked":
        return (modelLoss(model, basic, masked: true) + modelLoss(model, pair[0], masked: true) +
                modelLoss(model, pair[1], masked: true)) / 3
    case "counterfactual":
        return marginLoss(model, pair)
    case "hybrid":
        let lm = modelLoss(model, basic, masked: false)
        let qa = (modelLoss(model, basic, masked: true) + modelLoss(model, pair[0], masked: true) +
                  modelLoss(model, pair[1], masked: true)) / 3
        return MLXArray(Float(0.30)) * lm + MLXArray(Float(0.40)) * qa +
            MLXArray(Float(0.30)) * marginLoss(model, pair)
    default:
        preconditionFailure("Unknown arm")
    }
}

func saveSemanticCheckpoint(model: PFUnifiedNeuralArchitectureV2_10M,
                            optimizer: PFFP32MetalAdamW, arm: String, step: Int,
                            to root: URL) throws -> [String: Any] {
    let fm = FileManager.default
    let parent = root.appendingPathComponent("Checkpoints/phase28ar1_semantic_research/\(arm)")
    let stage = parent.appendingPathComponent(".staging_\(UUID().uuidString)")
    let target = parent.appendingPathComponent("latest")
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    let p = model.parameters
    eval(Array(p.values))
    var floats: [String: [Float]] = [:], shapes: [String: [Int]] = [:]
    for key in p.keys.sorted() {
        floats[key] = p[key]!.asArray(Float.self)
        shapes[key] = p[key]!.shape
    }
    let weights = try PropertyListSerialization.data(fromPropertyList: floats, format: .binary, options: 0)
    try weights.write(to: stage.appendingPathComponent("weights.bin"))
    try JSONSerialization.data(withJSONObject: shapes, options: [.sortedKeys])
        .write(to: stage.appendingPathComponent("shapes.json"))
    guard let opt = optimizer.exportBinaryState() else {
        throw NSError(domain: "SemanticCheckpoint", code: 1)
    }
    try opt.write(to: stage.appendingPathComponent("optimizer_fp32.bin"))
    let hash = SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
    let meta: [String: Any] = ["arm": arm, "steps": step, "sourceGlobalStep": 294_860,
                               "parameterCount": model.parameterCount, "tf32Enabled": false,
                               "sourceCheckpoint": "Checkpoints/phase26_fp32_completion_20261207/latest",
                               "optimizer": optimizer.identifier, "weightsSHA256": hash]
    try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        .write(to: stage.appendingPathComponent("research_metadata.json"))
    if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
    try fm.moveItem(at: stage, to: target)
    return ["path": target.path, "weightsSHA256": hash, "optimizerBytes": opt.count,
            "weightsBytes": weights.count]
}

func loadSemanticCheckpoint(model: PFUnifiedNeuralArchitectureV2_10M,
                            arm: String, root: URL) throws -> Int {
    let dir = root.appendingPathComponent("Checkpoints/phase28ar1_semantic_research/\(arm)/latest")
    let data = try Data(contentsOf: dir.appendingPathComponent("weights.bin"))
    let dictionary = try PropertyListSerialization.propertyList(from: data, options: [], format: nil)
    guard let floats = dictionary as? [String: [Float]] else {
        throw NSError(domain: "SemanticCheckpoint", code: 2)
    }
    var p = model.parameters
    guard floats.count == p.count else { throw NSError(domain: "SemanticCheckpoint", code: 3) }
    for (key, old) in p {
        guard let values = floats[key], values.count == old.size else {
            throw NSError(domain: "SemanticCheckpoint", code: 4)
        }
        p[key] = MLXArray(values).reshaped(old.shape)
    }
    model.parameters = p
    let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("research_metadata.json"))) as! [String: Any]
    return metadata["steps"] as! Int
}

func runSemanticArm(_ model: PFUnifiedNeuralArchitectureV2_10M,
                    all: [SemanticExample], arm: String, root: URL,
                    startStep: Int = 0, endStep: Int = 100,
                    optimizerState: Data? = nil) throws -> [String: Any] {
    let allowed = ["standard", "masked", "counterfactual", "hybrid"]
    guard allowed.contains(arm), model.parameterCount <= 10_130_329 else {
        throw NSError(domain: "SemanticArm", code: 1)
    }
    let train = batchExamples(all, split: "train")
    let basicEN = train.basic.filter { $0.language == "en" }
    let basicTR = train.basic.filter { $0.language == "tr" }
    let pairEN = train.pairs.filter { $0[0].language == "en" }
    let pairTR = train.pairs.filter { $0[0].language == "tr" }
    let development = all.filter { $0.split == "development" }
    let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                     eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    if let state = optimizerState {
        guard optimizer.restoreBinaryState(state), optimizer.stepCount == startStep else {
            throw NSError(domain: "SemanticArm", code: 2)
        }
    }
    MLXRandom.seed(280_151)
    let start = Date()
    var history: [[String: Any]] = []
    var nonfinite = false
    var supervisedBytes = 0, processedBytes = 0
    for step in (startStep + 1)...endStep {
        let languageIndex = (step - 1) / 2
        let basicPool = step % 2 == 1 ? basicEN : basicTR
        let pairPool = step % 2 == 1 ? pairEN : pairTR
        let basic = basicPool[(languageIndex * 37) % basicPool.count]
        let pair = pairPool[(languageIndex * 17) % pairPool.count]
        let current = model.parameters
        let keys = current.keys.sorted()
        let values = keys.map { current[$0]! }
        let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
            var map: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { map[key] = parameters[index] }
            model.parameters = map
            return [objective(model, arm: arm, basic: basic, pair: pair)]
        }, argumentNumbers: Array(values.indices))
        let (losses, gradients) = vg(values)
        var gradientMap: [String: MLXArray] = [:]
        for (index, key) in keys.enumerated() { gradientMap[key] = gradients[index] }
        let (clipped, norm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1)
        eval(losses[0], norm)
        let loss = Double(losses[0].item(Float.self)), gradientNorm = Double(norm.item(Float.self))
        if !loss.isFinite || !gradientNorm.isFinite {
            nonfinite = true
            history.append(["step": step, "loss": loss.isFinite ? loss : NSNull(),
                            "gradientNorm": gradientNorm.isFinite ? gradientNorm : NSNull(),
                            "nonfinite": true])
            break
        }
        var updated = current
        optimizer.update(parameters: &updated, gradients: clipped)
        model.parameters = updated
        let used = arm == "counterfactual" ? pair : [basic] + pair
        supervisedBytes += used.reduce(0) { $0 + $1.supervisedBytes }
        processedBytes += used.reduce(0) { $0 + $1.allTokens.count }
        if step == startStep + 1 || step % 10 == 0 || step == endStep {
            history.append(["step": step, "loss": loss, "gradientNorm": gradientNorm,
                            "elapsedSeconds": Date().timeIntervalSince(start),
                            "processedBytes": processedBytes, "supervisedBytes": supervisedBytes,
                            "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes()])
            let partial: [String: Any] = ["arm": arm, "startStep": startStep,
                                          "lastStep": step, "history": history,
                                          "nonfinite": nonfinite]
            try writeJSON(partial, to: root.appendingPathComponent("Experiments/Phase28AR1/training_\(arm)_progress.json"))
        }
    }
    let actualSteps = optimizer.stepCount
    let elapsed = Date().timeIntervalSince(start)
    let output = root.appendingPathComponent("Experiments/Phase28AR1")
    let developmentResult = semanticEvaluate(model, examples: development, controls: false)
    try writeJSON(developmentResult, to: output.appendingPathComponent("development_\(arm).json"))
    let checkpoint = try saveSemanticCheckpoint(model: model, optimizer: optimizer, arm: arm,
                                                step: actualSteps, to: root)
    let result: [String: Any] = ["arm": arm, "startStep": startStep, "endStep": actualSteps,
                                 "learningRate": 1e-4, "clipNorm": 1, "freshOptimizer": startStep == 0,
                                 "nonfinite": nonfinite, "history": history,
                                 "trainingElapsedSeconds": elapsed,
                                 "processedBytes": processedBytes, "supervisedBytes": supervisedBytes,
                                 "checkpoint": checkpoint,
                                 "developmentSummary": developmentResult["languages"]!]
    try writeJSON(result, to: output.appendingPathComponent("training_\(arm).json"))
    return result
}
