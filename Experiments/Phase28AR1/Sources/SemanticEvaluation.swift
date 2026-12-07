import Foundation
import MLX
import PFByteEngine
import PFNeural

private func feed(_ model: PFUnifiedNeuralArchitectureV2_10M, prompt: String)
    -> ([Float], PFAdaptiveMemoryV6.MemoryStateV6) {
    var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
    var current: [Float] = []
    for id in [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init) {
        let (z, next, _, _, _) = model.forwardStep(tokenID: id, state: state, computeEntropy: false)
        eval(z)
        current = z.asArray(Float.self)
        state = next
    }
    return (current, state!)
}

private func answerNLL(_ model: PFUnifiedNeuralArchitectureV2_10M,
                       first: [Float], state: PFAdaptiveMemoryV6.MemoryStateV6,
                       answer: String) -> Double {
    var current = first
    var state = state
    var total = 0.0
    let bytes = Array(answer.utf8) + [10]
    for byte in bytes {
        total -= logProbability(current, target: Int(byte))
        let (z, next, _, _, _) = model.forwardStep(tokenID: Int32(byte), state: state, computeEntropy: false)
        eval(z)
        current = z.asArray(Float.self)
        state = next
    }
    return total / Double(bytes.count)
}

private func greedy(_ model: PFUnifiedNeuralArchitectureV2_10M,
                    first: [Float], state: PFAdaptiveMemoryV6.MemoryStateV6) -> (String, [Int]) {
    var current = first
    var state = state
    var bytes: [UInt8] = [], ids: [Int] = []
    for _ in 0..<64 {
        let id = current.indices.max(by: { current[$0] < current[$1] }) ?? 0
        ids.append(id)
        if id == 10 || id >= 256 { break }
        bytes.append(UInt8(id))
        let (z, next, _, _, _) = model.forwardStep(tokenID: Int32(id), state: state, computeEntropy: false)
        eval(z)
        current = z.asArray(Float.self)
        state = next
    }
    return (String(decoding: bytes, as: UTF8.self), ids)
}

private func normalized(_ answer: String, language: String) -> String {
    let locale = Locale(identifier: language == "tr" ? "tr_TR" : "en_US")
    return answer.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
        .lowercased(with: locale)
}

func semanticEvaluate(_ model: PFUnifiedNeuralArchitectureV2_10M,
                      examples: [SemanticExample], controls: Bool) -> [String: Any] {
    let started = Date()
    var rows: [[String: Any]] = []
    for e in examples {
        let (first, state) = feed(model, prompt: e.prompt)
        let (response, generatedIDs) = greedy(model, first: first, state: state)
        let correct = answerNLL(model, first: first, state: state, answer: e.answer)
        let alternative = answerNLL(model, first: first, state: state, answer: e.alternative)
        let generationCorrect = normalized(response, language: e.language) == normalized(e.answer, language: e.language)
        var row: [String: Any] = [
            "id": e.id, "language": e.language, "split": e.split, "category": e.category,
            "pairID": e.pairID ?? NSNull(), "prompt": e.prompt,
            "expected": e.answer, "alternative": e.alternative,
            "generated": response, "generatedTokenIds": generatedIDs,
            "generationCorrect": generationCorrect, "correctNLLPerByte": correct,
            "alternativeNLLPerByte": alternative, "correctAnswerRankedFirst": correct < alternative,
        ]
        if controls {
            let withoutContext = e.language == "tr" ? "Bağlam: (bilgi yok)\nSoru: \(e.question)\nYanıt: " :
                "Context: (no information)\nQuestion: \(e.question)\nAnswer: "
            let reorderedContext = e.context.split(separator: " ").reversed().joined(separator: " ")
            let shuffled = e.language == "tr" ? "Bağlam: \(reorderedContext)\nSoru: \(e.question)\nYanıt: " :
                "Context: \(reorderedContext)\nQuestion: \(e.question)\nAnswer: "
            let free = feed(model, prompt: withoutContext)
            let reordered = feed(model, prompt: shuffled)
            let freeNLL = answerNLL(model, first: free.0, state: free.1, answer: e.answer)
            let reorderedNLL = answerNLL(model, first: reordered.0, state: reordered.1, answer: e.answer)
            row["contextAdvantageVsFreeNatsPerByte"] = freeNLL - correct
            row["contextAdvantageVsReorderedNatsPerByte"] = reorderedNLL - correct
        }
        rows.append(row)
    }
    var languages: [[String: Any]] = []
    for lang in ["tr", "en"] {
        let subset = rows.filter { ($0["language"] as? String) == lang }
        let basic = subset.filter { $0["pairID"] is NSNull }
        let pairRows = subset.filter { !($0["pairID"] is NSNull) }
        let groups = Dictionary(grouping: pairRows, by: { $0["pairID"] as! String })
        let bothCorrect = groups.values.filter { $0.count == 2 && $0.allSatisfy { ($0["generationCorrect"] as? Bool) == true } }.count
        let basicCorrect = basic.filter { ($0["generationCorrect"] as? Bool) == true }.count
        let basicRank = basic.filter { ($0["correctAnswerRankedFirst"] as? Bool) == true }.count
        let correctAdvFree = subset.compactMap { $0["contextAdvantageVsFreeNatsPerByte"] as? Double }
        let correctAdvReordered = subset.compactMap { $0["contextAdvantageVsReorderedNatsPerByte"] as? Double }
        languages.append(["language": lang, "basicN": basic.count, "basicCorrect": basicCorrect,
                          "basicGenerationAccuracy": Double(basicCorrect) / Double(max(1, basic.count)),
                          "basicRankCorrect": basicRank,
                          "basicRankingAccuracy": Double(basicRank) / Double(max(1, basic.count)),
                          "counterfactualPairs": groups.count, "bothCorrectPairs": bothCorrect,
                          "bothCorrectAccuracy": Double(bothCorrect) / Double(max(1, groups.count)),
                          "meanContextAdvantageVsFree": correctAdvFree.isEmpty ? NSNull() :
                            correctAdvFree.reduce(0, +) / Double(correctAdvFree.count) as Any,
                          "meanContextAdvantageVsReordered": correctAdvReordered.isEmpty ? NSNull() :
                            correctAdvReordered.reduce(0, +) / Double(correctAdvReordered.count) as Any])
    }
    return ["rows": rows, "languages": languages, "elapsedSeconds": Date().timeIntervalSince(started)]
}
