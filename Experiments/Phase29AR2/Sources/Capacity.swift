import Foundation
import Dispatch
import Darwin
import Metal
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

struct BindingPair {
    let left: SemanticRecord
    let right: SemanticRecord
}

private enum Start: String, CaseIterable {
    case randomV2, pretrainedV2, randomV3, pretrainedV3

    var lineage: String { rawValue.contains("V2") ? "V2" : "V3" }
    var pretrained: Bool { rawValue.hasPrefix("pretrained") }
}

private func makeModel(_ start: Start, seed: UInt64) throws -> any PFUnifiedArchitectureModeling {
    if start.lineage == "V2" { return try loadV2(seed: seed, pretrained: start.pretrained) }
    if start.pretrained { return try loadV3() }
    MLXRandom.seed(seed)
    return PFUnifiedNeuralArchitectureV3_10M_Delta()
}

func pairs(_ count: Int) -> [BindingPair] {
    let en = [("blue", "green"), ("red", "rose"), ("yellow", "purple"), ("black", "white")]
    let tr = [("mavi", "yeşil"), ("sarı", "siyah"), ("kırmızı", "beyaz"), ("mor", "turuncu")]
    return (0..<count).map { index in
        let language = index % 2 == 0 ? "en" : "tr"
        let colors = language == "en" ? en[(index / 2) % en.count] : tr[(index / 2) % tr.count]
        let entity = language == "en" ? "Entity\(index)" : "Kisi\(index)"
        let question = language == "en" ? "What color is \(entity)'s box?" : "\(entity) kutusunun rengi nedir?"
        func row(_ answer: String, _ alternative: String, _ variant: Int) -> SemanticRecord {
            let context = language == "en" ? "\(entity)'s box is \(answer)." :
                "\(entity) kutusu \(answer) renktedir."
            return SemanticRecord(id: "r2-\(count)-\(index)-\(variant)", split: "capacity-train",
                                  language: language, category: "balanced_binding",
                                  pairID: "r2-\(count)-\(index)", context: context,
                                  question: question, answer: answer, alternative: alternative)
        }
        return BindingPair(left: row(colors.0, colors.1, 0), right: row(colors.1, colors.0, 1))
    }
}

private final class CapacityStop: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func request() { lock.lock(); value = true; lock.unlock() }
    var requested: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

private func memorySnapshot() -> [String: Any] {
    var result: [String: Any] = ["currentRSSBytes": MemoryTracker.currentResidentMemoryBytes(),
                                 "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
                                 "physicalMemoryBytes": ProcessInfo.processInfo.physicalMemory]
    if let device = MTLCreateSystemDefaultDevice() {
        result["metalCurrentAllocatedBytes"] = device.currentAllocatedSize
        result["metalRecommendedWorkingSetBytes"] = device.recommendedMaxWorkingSetSize
    } else {
        result["metalCurrentAllocatedBytes"] = NSNull()
    }
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/memory_pressure")
    process.arguments = ["-Q"]
    let output = Pipe()
    process.standardOutput = output
    process.standardError = Pipe()
    if (try? process.run()) != nil {
        process.waitUntilExit()
        let value = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        if let line = value.components(separatedBy: .newlines).first(where: { $0.contains("System-wide memory free percentage:") }),
           let number = line.split(separator: ":").last?.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "%", with: ""),
           let percent = Double(number) {
            result["systemFreePercent"] = percent
            result["systemPressureSource"] = "/usr/bin/memory_pressure -Q"
        } else { result["systemPressureSource"] = "unavailable" }
    } else { result["systemPressureSource"] = "unavailable" }
    return result
}

private func parameterSnapshot(_ model: any PFUnifiedArchitectureModeling) -> [String: MLXArray] {
    let wanted = ["embedding", "mem_wKey", "mem_wQuery", "mem_wVal", "wFinalOut"]
    let params = model.parameters
    return Dictionary(uniqueKeysWithValues: wanted.compactMap { name in
        params[name].map { (name, $0) }
    })
}

private func relativeUpdates(_ model: any PFUnifiedArchitectureModeling,
                             source: [String: MLXArray]) -> [String: Double] {
    let params = model.parameters
    var result: [String: Double] = [:]
    for (name, before) in source {
        guard let after = params[name] else { continue }
        result[name] = normOf(after - before) / max(normOf(before), 1e-12)
    }
    return result
}

func evaluate(_ model: any PFUnifiedArchitectureModeling,
                      pairs: [BindingPair]) -> [String: Any] {
    let started = Date()
    var rows: [[String: Any]] = []
    var promptTokens = 0, scoredBytes = 0
    for pair in pairs {
        let a = pair.left, b = pair.right
        let pa = probePrefix(model, tokens: a.prefix)
        let pb = probePrefix(model, tokens: b.prefix)
        promptTokens += a.prefix.count + b.prefix.count
        let genA = greedy(model, boundary: pa, terminator: 10, maxBytes: 32)
        let genB = greedy(model, boundary: pb, terminator: 10, maxBytes: 32)
        let okA = normalized(genA, language: a.language) == normalized(a.answer, language: a.language)
        let okB = normalized(genB, language: b.language) == normalized(b.answer, language: b.language)
        let first = firstDifferentBytes(a.answer, b.answer)
        let da = first.common.isEmpty ? pa : probePrefix(model, tokens: first.common, start: pa.state)
        let db = first.common.isEmpty ? pb : probePrefix(model, tokens: first.common, start: pb.state)
        let ma = Double(da.logits[Int(first.a)] - da.logits[Int(first.b)])
        let mb = Double(db.logits[Int(first.b)] - db.logits[Int(first.a)])
        let scoreA = teacherScore(model, boundary: pa, answer: a.answer, terminator: 10)
        let wrongA = teacherScore(model, boundary: pa, answer: b.answer, terminator: 10)
        let scoreB = teacherScore(model, boundary: pb, answer: b.answer, terminator: 10)
        let wrongB = teacherScore(model, boundary: pb, answer: a.answer, terminator: 10)
        scoredBytes += 2 * (a.answerBytes.count + b.answerBytes.count)
        rows.append(["pairID": a.pairID!, "language": a.language, "question": a.question,
                     "expectedA": a.answer, "expectedB": b.answer,
                     "generatedA": genA, "generatedB": genB,
                     "freeCorrectA": okA, "freeCorrectB": okB, "bothCorrect": okA && okB,
                     "firstByteMarginA": ma, "firstByteMarginB": mb,
                     "firstByteBothCorrect": ma > 0 && mb > 0,
                     "summedFullAnswerMarginA": scoreA - wrongA,
                     "summedFullAnswerMarginB": scoreB - wrongB,
                     "fullAnswerBothCorrect": scoreA > wrongA && scoreB > wrongB])
    }
    return ["pairCount": pairs.count, "rows": rows,
            "bothCorrectPairs": rows.filter { $0["bothCorrect"] as? Bool == true }.count,
            "freeCorrectVariants": rows.reduce(0) { $0 + (($1["freeCorrectA"] as? Bool == true) ? 1 : 0) + (($1["freeCorrectB"] as? Bool == true) ? 1 : 0) },
            "firstByteBothCorrectPairs": rows.filter { $0["firstByteBothCorrect"] as? Bool == true }.count,
            "fullAnswerBothCorrectPairs": rows.filter { $0["fullAnswerBothCorrect"] as? Bool == true }.count,
            "promptTokensProcessed": promptTokens, "teacherScoredTargetBytes": scoredBytes,
            "greedyMaxBytesPerVariant": 32, "evaluationSeconds": Date().timeIntervalSince(started)]
}

func runCapacity() throws {
    let stop = CapacityStop()
    let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .utility))
    let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .utility))
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN)
    intSource.setEventHandler { stop.request() }; termSource.setEventHandler { stop.request() }
    intSource.resume(); termSource.resume()
    defer { intSource.cancel(); termSource.cancel(); signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL) }

    let globalStart = Date(), wallCap: TimeInterval = 25 * 60
    let rssCap = 22 * 1024 * 1024 * 1024
    let seeds: [UInt64] = [291201, 291202, 291203]
    var runs: [[String: Any]] = []
    var globalStopReason: String? = nil
    for start in Start.allCases {
        for level in [2, 8, 32, 128] {
            let selectedSeeds = level == 2 ? seeds : [seeds[0]]
            for seed in selectedSeeds {
                if stop.requested || globalStopReason != nil { break }
                let model = try makeModel(start, seed: seed)
                guard model.parameterCount <= (start.lineage == "V2" ? 10_130_329 : 10_130_713) else {
                    throw ResearchError("Parameter ceiling exceeded")
                }
                let trainingPairs = pairs(level)
                let source = parameterSnapshot(model)
                let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9,
                                                 beta2: 0.995, eps: 1e-8,
                                                 weightDecay: 1e-5, maxNormalizedStep: 20)
                let started = Date()
                var lastLoss = 0.0, cumulativeTargets = 0, forwardTokens = 0
                var unique = Set<String>()
                var milestones: [[String: Any]] = []
                var stopReason: String? = nil
                let priorLevel = runs.last(where: { ($0["start"] as? String) == start.rawValue &&
                    ($0["seed"] as? Int) == Int(seed) && ($0["pairCount"] as? Int) == level / 4 })
                let priorSuccess = (priorLevel?["finalBothCorrect"] as? Int ?? 0) * 4 >= level * 3 / 4
                let cap: Int
                if level == 2 { cap = seed == seeds[0] ? 2000 : 400 }
                else if level == 128 && (priorLevel?["finalBothCorrect"] as? Int ?? 0) == 0 { cap = 100 }
                else { cap = priorSuccess ? 2000 : 400 }
                for step in 1...cap {
                    if stop.requested { stopReason = "signal"; break }
                    if Date().timeIntervalSince(globalStart) >= wallCap { stopReason = "global_25_minute_wall_cap"; globalStopReason = stopReason; break }
                    if step % 10 == 1 && MemoryTracker.currentResidentMemoryBytes() > rssCap {
                        stopReason = "22_GiB_RSS_ceiling"; globalStopReason = stopReason; break
                    }
                    let pairIndex = ((step - 1) / 2) % level
                    let example = step % 2 == 1 ? trainingPairs[pairIndex].left : trainingPairs[pairIndex].right
                    let current = model.parameters
                    let keys = current.keys.sorted()
                    let values = keys.map { current[$0]! }
                    let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
                        var map: [String: MLXArray] = [:]
                        for (index, key) in keys.enumerated() { map[key] = parameters[index] }
                        model.parameters = map
                        let tokens = MLXArray(example.tokens).reshaped([1, example.tokens.count])
                        let mask = MLXArray(example.mask).reshaped([1, example.mask.count])
                        return [model.lossOpaque(tokens: tokens, lossMask: mask, initialState: nil,
                                                 isDocumentStart: true).loss]
                    }, argumentNumbers: Array(values.indices))
                    let (loss, gradients) = vg(values)
                    var gradientMap: [String: MLXArray] = [:]
                    for (index, key) in keys.enumerated() { gradientMap[key] = gradients[index] }
                    let (clipped, norm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1)
                    eval(loss[0], norm)
                    lastLoss = Double(loss[0].item(Float.self))
                    if !lastLoss.isFinite || !norm.item(Float.self).isFinite { stopReason = "nonfinite"; break }
                    var updated = current
                    optimizer.update(parameters: &updated, gradients: clipped)
                    model.parameters = updated
                    cumulativeTargets += example.answerBytes.count
                    forwardTokens += example.tokens.count - 1
                    for index in example.answerBytes.indices { unique.insert("\(example.id):\(index)") }
                    if step == 100 || step == 400 || step == 1000 || step == 2000 || step == cap {
                        let result = evaluate(model, pairs: trainingPairs)
                        let snapshot = memorySnapshot()
                        milestones.append(["step": step, "loss": lastLoss, "evaluation": result,
                                           "relativeParameterUpdates": relativeUpdates(model, source: source),
                                           "cumulativeSupervisedPositions": cumulativeTargets,
                                           "uniqueSupervisedPositions": unique.count,
                                           "forwardTokenPositions": forwardTokens,
                                           "forwardGraphCount": step, "backwardGraphCount": step,
                                           "trainingSeconds": Date().timeIntervalSince(started),
                                           "memory": snapshot])
                        try writeJSON(["start": start.rawValue, "pairCount": level, "seed": seed,
                                       "step": step, "milestones": milestones], "capacity_live.json")
                        print("capacity \(start.rawValue) n=\(level) seed=\(seed) step=\(step) both=\(result["bothCorrectPairs"]!)/\(level) loss=\(lastLoss)")
                        fflush(stdout)
                        if level == 2 && step <= 400 && (result["bothCorrectPairs"] as? Int == level) { break }
                        if level > 2 && step == 400 && !priorSuccess { break }
                    }
                }
                let finalBoth = (milestones.last?["evaluation"] as? [String: Any])?["bothCorrectPairs"] as? Int ?? 0
                runs.append(["start": start.rawValue, "lineage": start.lineage,
                             "pretrained": start.pretrained, "pairCount": level,
                             "seed": Int(seed), "parameterCount": model.parameterCount,
                             "completedSteps": optimizer.stepCount,
                             "stopReason": stopReason ?? "frozen_budget_or_success",
                             "finalBothCorrect": finalBoth, "milestones": milestones])
                try writeJSON(["runs": runs, "complete": false,
                               "globalElapsedSeconds": Date().timeIntervalSince(globalStart)],
                              "minimal_binding_capacity_progress.json")
            }
            if stop.requested || globalStopReason != nil { break }
        }
        if stop.requested || globalStopReason != nil { break }
    }
    try writeJSON(["runs": runs, "complete": !stop.requested && globalStopReason == nil && runs.count == 24,
                   "globalStopReason": globalStopReason ?? (stop.requested ? "signal" : "none"),
                   "globalElapsedSeconds": Date().timeIntervalSince(globalStart),
                   "scope": "Train-only capacity, never official Phase 29 semantic gate evidence"],
                  "minimal_binding_capacity.json")
}
