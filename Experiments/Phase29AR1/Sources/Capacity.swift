import Foundation
import Dispatch
import Darwin
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

private struct TinyPair {
    let left: SemanticRecord
    let right: SemanticRecord
}

private func capacityPairs(_ count: Int) -> [TinyPair] {
    let english = [("blue", "green"), ("red", "rose"), ("yellow", "purple"), ("black", "white")]
    let turkish = [("mavi", "yeşil"), ("sarı", "siyah"), ("kırmızı", "beyaz"), ("mor", "turuncu")]
    return (0..<count).map { index in
        let language = index % 2 == 0 ? "en" : "tr"
        let colors = language == "en" ? english[(index / 2) % english.count] : turkish[(index / 2) % turkish.count]
        let entity = language == "en" ? "Entity\(index)" : "Kisi\(index)"
        let question = language == "en" ? "What color is \(entity)'s box?" : "\(entity) kutusunun rengi nedir?"
        func example(_ color: String, alternative: String, variant: Int) -> SemanticRecord {
            let context = language == "en" ? "\(entity)'s box is \(color)." : "\(entity) kutusu \(color) renktedir."
            return SemanticRecord(id: "tiny-\(count)-\(index)-\(variant)", split: "train", language: language,
                                  category: "balanced_context_binding", pairID: "tiny-\(count)-\(index)",
                                  context: context, question: question, answer: color, alternative: alternative)
        }
        return TinyPair(left: example(colors.0, alternative: colors.1, variant: 0),
                        right: example(colors.1, alternative: colors.0, variant: 1))
    }
}

private func withDistractor(_ example: SemanticRecord, bytes count: Int) -> SemanticRecord {
    let phrase = " Quiet fields and low clouds."
    let filler = String(String(repeating: phrase, count: count / phrase.utf8.count + 1).prefix(count))
    return SemanticRecord(id: example.id, split: example.split, language: example.language,
                          category: example.category, pairID: example.pairID,
                          context: example.context + filler, question: example.question,
                          answer: example.answer, alternative: example.alternative)
}

private func tinyGenerated(_ model: PFUnifiedNeuralArchitectureV2_10M, _ example: SemanticRecord) -> String {
    let boundary = probePrefix(model, tokens: example.prefix)
    return greedy(model, boundary: boundary, terminator: 10, maxBytes: 32)
}

private final class CapacityStop: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    func request() { lock.lock(); stopped = true; lock.unlock() }
    var requested: Bool { lock.lock(); defer { lock.unlock() }; return stopped }
}

func runMinimalCapacity() throws {
    let stop = CapacityStop()
    let intSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global(qos: .utility))
    let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global(qos: .utility))
    signal(SIGINT, SIG_IGN); signal(SIGTERM, SIG_IGN)
    intSource.setEventHandler { stop.request() }; termSource.setEventHandler { stop.request() }
    intSource.resume(); termSource.resume()
    defer { intSource.cancel(); termSource.cancel(); signal(SIGINT, SIG_DFL); signal(SIGTERM, SIG_DFL) }
    var runs: [[String: Any]] = []
    for pretrained in [false, true] {
        for pairCount in [2, 8, 32] {
            if stop.requested { break }
            let model = try loadV2(seed: 291001, pretrained: pretrained)
            let pairs = capacityPairs(pairCount)
            let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                             eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
            let budget = pairCount == 32 ? 128 : 48
            var nonfinite = false
            let started = Date()
            for step in 0..<budget {
                if stop.requested { break }
                let pair = pairs[(step / 2) % pairCount]
                let example = step % 2 == 0 ? pair.left : pair.right
                let current = model.parameters
                let keys = current.keys.sorted()
                let values = keys.map { current[$0]! }
                let vg = valueAndGrad({ (parameters: [MLXArray]) -> [MLXArray] in
                    var map: [String: MLXArray] = [:]
                    for (index, key) in keys.enumerated() { map[key] = parameters[index] }
                    model.parameters = map
                    let tokens = MLXArray(example.tokens).reshaped([1, example.tokens.count])
                    let mask = MLXArray(example.mask).reshaped([1, example.mask.count])
                    return [model.loss(tokens: tokens, lossMask: mask, isDocumentStart: true).loss]
                }, argumentNumbers: Array(values.indices))
                let (loss, gradients) = vg(values)
                var gradientMap: [String: MLXArray] = [:]
                for (index, key) in keys.enumerated() { gradientMap[key] = gradients[index] }
                let (clipped, gradientNorm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1)
                eval(loss[0], gradientNorm)
                if !loss[0].item(Float.self).isFinite || !gradientNorm.item(Float.self).isFinite {
                    nonfinite = true; break
                }
                var updated = current
                optimizer.update(parameters: &updated, gradients: clipped)
                model.parameters = updated
            }
            var distances: [[String: Any]] = []
            for distance in [0, 16, 64, 128, 256, 512, 1024] {
                if stop.requested && distance > 0 { break }
                let checked = Array(pairs.prefix(distance == 0 ? pairCount : min(pairCount, 8)))
                var rows: [[String: Any]] = []
                for pair in checked {
                    let a = withDistractor(pair.left, bytes: distance)
                    let b = withDistractor(pair.right, bytes: distance)
                    let ga = tinyGenerated(model, a), gb = tinyGenerated(model, b)
                    let okA = normalized(ga, language: a.language) == normalized(a.answer, language: a.language)
                    let okB = normalized(gb, language: b.language) == normalized(b.answer, language: b.language)
                    rows.append(["pairID": a.pairID!, "language": a.language,
                                 "expectedA": a.answer, "expectedB": b.answer,
                                 "generatedA": ga, "generatedB": gb,
                                 "correctA": okA, "correctB": okB,
                                 "bothCorrect": okA && okB,
                                 "identicalOutput": normalized(ga, language: a.language) == normalized(gb, language: b.language)])
                }
                distances.append(["distractorBytes": distance, "pairsEvaluated": rows.count,
                                  "bothCorrectPairs": rows.filter { $0["bothCorrect"] as? Bool == true }.count,
                                  "identicalOutputPairs": rows.filter { $0["identicalOutput"] as? Bool == true }.count,
                                  "rows": rows])
            }
            runs.append(["initialization": pretrained ? "pretrained V2 step 294860" : "fresh random V2",
                         "pairCount": pairCount, "seed": 291001, "budgetSteps": budget,
                         "completedSteps": optimizer.stepCount, "interrupted": stop.requested,
                         "nonfinite": nonfinite, "trainingSeconds": Date().timeIntervalSince(started),
                         "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(), "distances": distances,
                         "questionOnlyShortcutPrevented": true])
            try writeJSON(["runs": runs, "complete": false], "minimal_capacity_progress.json")
            print("capacity \(pretrained ? "pretrained" : "random") \(pairCount) pairs complete")
        }
    }
    try writeJSON(["runs": runs, "complete": !stop.requested && runs.count == 6,
                   "scope": "Training-pair memorization diagnostic, not generalization or acceptance evidence"],
                  "minimal_capacity.json")
}
