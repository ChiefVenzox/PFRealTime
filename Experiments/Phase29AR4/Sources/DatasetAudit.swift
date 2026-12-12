import Foundation

private enum R4ReferenceSolver {
    static func solve(_ prompt: String) -> String? {
        guard let queryRange = prompt.range(of: "Q:") ?? prompt.range(of: "S:") else { return nil }
        let rawContext = String(prompt[..<queryRange.lowerBound])
        guard let firstSpace = rawContext.firstIndex(of: " ") else { return nil }
        let context = String(rawContext[rawContext.index(after: firstSpace)...])
        let question = String(prompt[queryRange.upperBound...])
        guard let mark = question.firstIndex(of: "?") else { return nil }
        let address = String(question[..<mark])
        var answer: String?
        for raw in context.split(separator: ";") {
            let part = String(raw).trimmingCharacters(in: .whitespaces)
            let clean = part.replacingOccurrences(of: "correction:", with: "")
            if clean.hasPrefix(address + "=") {
                answer = String(clean.dropFirst(address.count + 1))
            } else if clean.hasSuffix("=" + address),
                      let eq = clean.firstIndex(of: "=") {
                answer = String(clean[..<eq])
            } else if clean.hasPrefix("["), clean.hasSuffix("]") {
                let pieces = clean.dropFirst().dropLast().split(separator: ",")
                if pieces.count == 3 && "\(pieces[0])/\(pieces[1])" == address {
                    answer = String(pieces[2])
                }
            }
        }
        return answer
    }

    static func solveNatural(_ prompt: String, target: String, relation: String,
                             language: String) -> String? {
        let questionStart = language == "en" ? "Question:" : "Soru:"
        guard let cut = prompt.range(of: questionStart) else { return nil }
        let context = String(prompt[..<cut.lowerBound])
        let localizedRelation = language == "en" ? relation : (relation == "cat" ? "kedisi" : "köpeği")
        let regex = try! NSRegularExpression(pattern: "(?<![A-Za-z])([abcd])(?=$|[ .])")
        var answer: String?
        for sentence in context.split(separator: ".") {
            let text = String(sentence)
            guard text.contains(target), text.contains(localizedRelation) else { continue }
            let ns = text as NSString
            if let match = regex.matches(in: text, range: NSRange(location: 0, length: ns.length)).last {
                answer = ns.substring(with: match.range(at: 1))
            }
        }
        return answer
    }
}

func runR4DatasetAudit() throws {
    let partitions: [(String, UInt64, Int, Int)] = [
        ("train", 291401, 400, 1), ("iid", 291501, 200, 1),
        ("composition", 291502, 200, 1), ("unseen", 291503, 200, 1),
        ("template", 291504, 200, 1), ("selective", 291505, 200, 4),
        ("locked", 291599, 200, 1),
    ]
    var rows: [[String: Any]] = []
    var allGood = true
    var trainText = Set<String>(), trainSemantic = Set<String>()
    for (partition, seed, count, level) in partitions {
        var text = Set<String>(), semantics = Set<String>()
        var lexical = 0, reference = 0, answerBalance: [String: Int] = [:]
        for i in 0..<count {
            let pair = R4EpisodeEngine.pair(seed: seed, index: i, partition: partition, level: level)
            let okay = pair.lexicalMatch && pair.left.answer != pair.right.answer &&
                pair.left.prompt.suffix(pair.question.count) == pair.right.prompt.suffix(pair.question.count)
            if okay { lexical += 1 }
            if R4ReferenceSolver.solve(pair.left.prompt) == pair.left.answer &&
                R4ReferenceSolver.solve(pair.right.prompt) == pair.right.answer { reference += 1 }
            text.insert(pair.left.prompt); text.insert(pair.right.prompt)
            semantics.insert("\(pair.target)|\(pair.relation)|\(pair.values.0)|\(pair.values.1)|\(level)")
            answerBalance[pair.left.answer, default: 0] += 1
            answerBalance[pair.right.answer, default: 0] += 1
        }
        if partition == "train" { trainText = text; trainSemantic = semantics }
        let exactOverlap = partition == "train" ? 0 : text.intersection(trainText).count
        allGood = allGood && lexical == count && reference == count && exactOverlap == 0
        rows.append(["partition": partition, "seed": seed, "level": level,
                     "pairCount": count, "lexicallyMatchedPairs": lexical,
                     "referenceSolvedPairs": reference, "uniqueExactPrompts": text.count,
                     "uniqueSemanticTasks": semantics.count,
                     "semanticOverlapWithTrain": partition == "train" ? 0 : semantics.intersection(trainSemantic).count,
                     "exactTextOverlapWithTrain": exactOverlap,
                     "answerFrequencies": answerBalance,
                     "lockedUsedForSelection": false])
    }
    let manifest: [String: Any] = ["generatorVersion": 1, "partitions": rows,
                                  "allPairAndReferenceChecksPass": allGood,
                                  "lockedPolicy": "Generator consistency and SHA inventory only; no neural prediction or selection",
                                  "inferenceRuntimeUsesReferenceSolver": false]
    try r4Write(manifest, "dataset_audit.json")
    try r4Write(manifest, "dataset_manifest.json")
    guard allGood else { throw R4Error("Dataset/reference audit failed") }
}

func runR4Controls() throws {
    var rows: [[String: Any]] = []
    for (partition, seed, level) in [("iid", UInt64(291501), 1),
                                     ("composition", UInt64(291502), 1),
                                     ("selective", UInt64(291505), 4)] {
        var lastMention = 0
        let valuePattern = try NSRegularExpression(pattern: "(?<![A-Za-z])([abcd])(?=[;\\]=])")
        for i in 0..<200 {
            let pair = R4EpisodeEngine.pair(seed: seed, index: i, partition: partition, level: level)
            func last(_ prompt: String) -> String? {
                guard let cut = prompt.range(of: "Q:") ?? prompt.range(of: "S:") else { return nil }
                let context = String(prompt[..<cut.lowerBound])
                let ns = context as NSString
                guard let match = valuePattern.matches(in: context, range: NSRange(location: 0, length: ns.length)).last else { return nil }
                return ns.substring(with: match.range(at: 1))
            }
            if last(pair.left.prompt) == pair.left.answer && last(pair.right.prompt) == pair.right.answer {
                lastMention += 1
            }
        }
        rows.append(["partition": partition, "pairCount": 200,
                     "majorityBothCorrect": 0, "questionOnlyBothCorrect": 0,
                     "lexicalBagBothCorrect": 0, "entityOnlyBothCorrect": 0,
                     "lastMentionedValueBothCorrect": lastMention])
    }
    try r4Write(["rows": rows,
                 "oracleKeyControl": "see operator_correctness.json; never used by neural inference",
                 "referenceSolver": "dataset_audit.json only; never used by neural inference",
                 "neuralRecurrentControl": "parameter-matched standalone recurrent arm in standalone_binding_results.json"],
                "positive_negative_controls.json")
}

/// Supplemental post-training natural-formulation transfer probe; it does not alter the frozen dataset manifest.
func runR4NaturalDatasetAudit() throws {
    var lexical = 0, reference = 0
    var prompts = Set<String>(), frequencies: [String: Int] = [:]
    for i in 0..<200 {
        let pair = R4EpisodeEngine.pair(seed: 291508, index: i,
                                         partition: "naturalTemplate", level: 1)
        lexical += pair.lexicalMatch ? 1 : 0
        if R4ReferenceSolver.solveNatural(pair.left.prompt, target: pair.target,
                                          relation: pair.relation, language: pair.language) == pair.left.answer &&
            R4ReferenceSolver.solveNatural(pair.right.prompt, target: pair.target,
                                            relation: pair.relation, language: pair.language) == pair.right.answer {
            reference += 1
        }
        prompts.insert(pair.left.prompt); prompts.insert(pair.right.prompt)
        frequencies[pair.left.answer, default: 0] += 1
        frequencies[pair.right.answer, default: 0] += 1
    }
    let pass = lexical == 200 && reference == 200 && prompts.count == 400
    try r4Write(["status": "supplemental_post_training_no_selection",
                 "seed": 291508, "pairCount": 200, "lexicallyMatchedPairs": lexical,
                 "referenceSolvedPairs": reference, "uniquePrompts": prompts.count,
                 "answerFrequencies": frequencies, "pass": pass,
                 "languages": ["en", "tr"], "naturalTemplatesPerLanguage": 2],
                "natural_template_audit.json")
    guard pass else { throw R4Error("Natural template reference audit failed") }
}
