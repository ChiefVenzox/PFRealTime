import Foundation
import MLX
import PFByteEngine
import PFNeural
import PFTraining

private func asciiDistractor(_ count: Int, language: String) -> String {
    let phrase = language == "tr" ? " Hava sakin ve yollar acik." : " Rain falls over quiet fields."
    let repeated = String(repeating: phrase, count: count / phrase.utf8.count + 1)
    return String(repeated.prefix(count))
}

private func scoreContext(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                          prompt: String, answer: String, language: String,
                          zeroState: Bool = false) -> (nll: Double, output: String, stateNorms: [String: Double]) {
    let ids = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: prompt,
                                                               language: language, isFreshConversation: true)
    var state: V3State? = nil
    var current: [Float] = []
    for id in ids { (current, state) = runStep(model, id, state) }
    if zeroState { (current, state) = runStep(model, Int32(PFDialogueControlTokens.assistantTurnToken), nil) }
    let norms = stateNorms(state!)
    let expected = answer.utf8.map { Int32($0) } + [Int32(ByteEncoder.eosTokenId)]
    var teacherState = state!
    var teacher = current
    var total = 0.0
    for (index, id) in expected.enumerated() {
        total -= log(max(probabilities(teacher)[Int(id)], 1e-300))
        if index + 1 < expected.count { (teacher, teacherState) = runStep(model, id, teacherState) }
    }
    var generatedState = state!
    var generated = current
    var bytes: [UInt8] = []
    for _ in 0..<32 {
        let next = generated.indices.max(by: { generated[$0] < generated[$1] }) ?? 0
        if next >= 256 || next == 10 { break }
        bytes.append(UInt8(next))
        (generated, generatedState) = runStep(model, Int32(next), generatedState)
    }
    return (total / Double(expected.count), String(decoding: bytes, as: UTF8.self), norms)
}

func runContextualMemoryProbe() throws {
    let model = PFUnifiedNeuralArchitectureV3_10M_Delta()
    let checkpoint = URL(fileURLWithPath: "Checkpoints/repository_qa_experiment/best_combined_validation")
    guard let loaded = model.loadCheckpointBundle(from: checkpoint) else {
        throw NSError(domain: "phase29", code: 21, userInfo: [NSLocalizedDescriptionKey: "V3 checkpoint invalid"])
    }
    let distances = [16, 64, 128, 256, 512, 1024]
    var rows: [[String: Any]] = []
    let start = Date()
    for language in ["en", "tr"] {
        let colors = language == "en" ? ["blue", "green"] : ["mavi", "yeşil"]
        for distance in distances {
            let distractor = asciiDistractor(distance, language: language)
            for variant in 0..<2 {
                let answer = colors[variant]
                let fact = language == "en" ? "Ali's cat is \(answer)." : "Ali'nin kedisi \(answer) renktedir."
                let reversedFact = fact.split(separator: " ").reversed().joined(separator: " ")
                let question = language == "en" ? "What color is Ali's cat? Answer with one color." :
                    "Ali'nin kedisi ne renk? Tek renk yaz."
                let makePrompt = { (context: String) in
                    language == "en" ? "Context: \(context)\nQuestion: \(question)" :
                        "Bağlam: \(context)\nSoru: \(question)"
                }
                let prompt = makePrompt(fact + distractor)
                let freePrompt = makePrompt((language == "en" ? "No color is given." : "Renk belirtilmedi.") + distractor)
                let reorderedPrompt = makePrompt(reversedFact + distractor)
                model.memoryV3.pathwayInterpolationAlpha = 1
                let normal = scoreContext(model, prompt: prompt, answer: answer, language: language)
                let free = scoreContext(model, prompt: freePrompt, answer: answer, language: language)
                let reordered = scoreContext(model, prompt: reorderedPrompt, answer: answer, language: language)
                model.memoryV3.pathwayInterpolationAlpha = 0
                let disabled = scoreContext(model, prompt: prompt, answer: answer, language: language)
                model.memoryV3.pathwayInterpolationAlpha = 1
                let zero = scoreContext(model, prompt: prompt, answer: answer, language: language, zeroState: true)
                rows.append(["language": language, "distractorBytes": distance,
                             "variant": variant, "fact": fact, "expected": answer,
                             "generated": normal.output,
                             "generationCorrect": normal.output.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == answer,
                             "correctContextNLL": normal.nll, "contextFreeNLL": free.nll,
                             "reorderedContextNLL": reordered.nll,
                             "deltaDisabledNLL": disabled.nll, "zeroStateNLL": zero.nll,
                             "advantageVsFree": free.nll - normal.nll,
                             "advantageVsReordered": reordered.nll - normal.nll,
                             "normalStateL2": normal.stateNorms,
                             "deltaDisabledGenerated": disabled.output,
                             "zeroStateGenerated": zero.output])
                print("\(language) \(distance)B variant \(variant): \(normal.output)")
            }
        }
    }
    var summaries: [[String: Any]] = []
    for language in ["en", "tr"] {
        for distance in distances {
            let subset = rows.filter { $0["language"] as? String == language && $0["distractorBytes"] as? Int == distance }
            summaries.append(["language": language, "distractorBytes": distance,
                              "bothCorrect": subset.count == 2 && subset.allSatisfy { $0["generationCorrect"] as? Bool == true },
                              "meanAdvantageVsFree": subset.map { $0["advantageVsFree"] as! Double }.reduce(0, +) / Double(subset.count),
                              "meanAdvantageVsReordered": subset.map { $0["advantageVsReordered"] as! Double }.reduce(0, +) / Double(subset.count),
                              "meanDeltaDisabledNLLIncrease": subset.map { ($0["deltaDisabledNLL"] as! Double) - ($0["correctContextNLL"] as! Double) }.reduce(0, +) / Double(subset.count)])
        }
    }
    let report: [String: Any] = ["lineage": "V3 exploratory synthetic contextual memory probe",
                                 "checkpointStep": loaded.step, "checkpointSHA256": loaded.weightsSHA256,
                                 "distractorDefinition": "ASCII filler bytes inserted after the factual sentence",
                                 "distances": distances, "rows": rows, "summaries": summaries,
                                 "elapsedSeconds": Date().timeIntervalSince(start),
                                 "lockedDatasetUsed": false]
    let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: URL(fileURLWithPath: "Experiments/Phase29/contextual_memory_probe.json"), options: .atomic)
}
