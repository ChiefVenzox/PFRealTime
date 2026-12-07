import Foundation
import MLX
import PFNeural
import PFTraining

extension Phase27AuditContext {
    func contextCapacityAudit() throws -> [String: Any] {
        func probs(_ logits: MLXArray) -> [Double] {
            eval(logits)
            let raw = logits[0].asArray(Float.self).map(Double.init)
            let maxValue = raw.max() ?? 0
            let expValues = raw.map { exp($0 - maxValue) }
            let sum = expValues.reduce(0, +)
            return expValues.map { $0 / max(1e-15, sum) }
        }
        func entropy(_ p: [Double]) -> Double {
            p.reduce(0) { $0 - $1 * log(max(1e-15, $1)) }
        }
        func jsd(_ a: [Double], _ b: [Double]) -> Double {
            zip(a, b).reduce(0) { total, pair in
                let p = max(1e-15, pair.0), q = max(1e-15, pair.1), m = (p + q) / 2
                return total + (p * log(p / m) + q * log(q / m)) / 2
            }
        }
        let distances = [8, 16, 32, 64, 128, 256, 512, 1024]
        var rows: [[String: Any]] = []
        for language in ["en", "tr"] {
            let query = language == "en" ? "Question: BOX_A? Answer: " : "Soru: KUTU_A? Yanıt: "
            let contextFree = prefixState(query, language: language)
            let contextFreeDistribution = probs(contextFree.logits)
            let choices = language == "en" ? ["amber", "violet"] : ["kehribar", "mor"]
            for assignment in 0..<2 {
                let correct = choices[assignment], wrong = choices[1 - assignment]
                let fact = language == "en" ? "Fact: BOX_A=\(correct)." : "Bilgi: KUTU_A=\(correct)."
                let distractor = language == "en" ? "Fact: BOX_B=\(wrong)." : "Bilgi: KUTU_B=\(wrong)."
                for distance in distances {
                    let filler = String(repeating: "x", count: distance)
                    for hasDistractor in [false, true] {
                        let prompt = fact + " " + filler + " " + (hasDistractor ? distractor + " " : "") + query
                        let p = prefixState(prompt, language: language)
                        let correctNLL = answerNLL(correct, from: p.state, firstLogits: p.logits)
                        let wrongNLL = answerNLL(wrong, from: p.state, firstLogits: p.logits)
                        let distribution = probs(p.logits)
                        let freeNLL = answerNLL(correct, from: contextFree.state, firstLogits: contextFree.logits)
                        rows.append(["language": language, "assignment": assignment,
                                     "distanceBytes": distance, "distractorPresent": hasDistractor,
                                     "prompt": prompt, "correctAnswer": correct, "distractorAnswer": wrong,
                                     "correctNLL": correctNLL, "distractorNLL": wrongNLL,
                                     "rank1Correct": correctNLL < wrongNLL,
                                     "contextFreeCorrectNLL": freeNLL,
                                     "contextAdvantageNats": freeNLL - correctNLL,
                                     "firstTokenEntropyNats": entropy(distribution),
                                     "firstTokenJSDVsContextFreeNats": jsd(distribution, contextFreeDistribution)])
                    }
                }
            }
        }
        let summaries: [[String: Any]] = distances.map { distance in
            let selected = rows.filter { ($0["distanceBytes"] as? Int) == distance }
            let correct = selected.filter { ($0["rank1Correct"] as? Bool) == true }.count
            let gains = selected.compactMap { $0["contextAdvantageNats"] as? Double }
            return ["distanceBytes": distance, "cases": selected.count,
                    "rank1Accuracy": Double(correct) / Double(max(1, selected.count)),
                    "meanContextAdvantageNats": gains.reduce(0, +) / Double(max(1, gains.count))]
        }
        let successful = summaries.filter {
            (($0["rank1Accuracy"] as? Double) ?? 0) >= 0.75 &&
            (($0["meanContextAdvantageNats"] as? Double) ?? -1) > 0.02
        }.compactMap { $0["distanceBytes"] as? Int }
        let result: [String: Any] = [
            "modelConfiguredTrainingChunkBytes": metadata.chunkSize,
            "explicitInferenceContextTruncation": false,
            "distancesBytes": distances,
            "counterbalancedAssignments": true,
            "cases": rows,
            "distanceSummary": summaries,
            "longestDistanceMeetingPredeclaredSignalBytes": successful.max() ?? 0,
            "interpretationLimit": "This is a controlled answer-ranking proxy, not natural-language retrieval accuracy.",
        ]
        try writeJSON(result, "experiment027_context_capacity.json")
        let csv = "distance_bytes,cases,rank1_accuracy,mean_context_advantage_nats\n" + summaries.map {
            "\($0["distanceBytes"]!),\($0["cases"]!),\($0["rank1Accuracy"]!),\($0["meanContextAdvantageNats"]!)"
        }.joined(separator: "\n") + "\n"
        try writeText(csv, "experiment027_context_capacity.csv")
        return result
    }
}
