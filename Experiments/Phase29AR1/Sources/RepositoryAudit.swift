import Foundation
import CryptoKit
import PFByteEngine
import PFNeural
import PFTraining

private func readRows(_ path: String) throws -> [[String: Any]] {
    guard let rows = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as? [[String: Any]] else {
        throw ResearchError("Invalid repository dataset: \(path)")
    }
    return rows
}

private func sourcePath(_ url: String) -> String {
    let pieces = URL(string: url)?.pathComponents ?? []
    guard let blob = pieces.firstIndex(of: "blob"), blob + 2 < pieces.count else { return "" }
    return pieces.dropFirst(blob + 2).joined(separator: "/")
}

private func symbolFamily(_ symbol: String) -> String {
    String(symbol.split(separator: ".").first ?? Substring(symbol))
        .split(separator: "(").first.map(String.init) ?? symbol
}

private func template(_ question: String, symbol: String) -> String {
    var text = question.lowercased()
    text = text.replacingOccurrences(of: symbol.lowercased(), with: "{symbol}")
    text = text.replacingOccurrences(of: "swiftcryptengine", with: "{repo}")
        .replacingOccurrences(of: "swiftstate", with: "{repo}")
    text = text.replacingOccurrences(of: #"[^\p{L}0-9{}]+"#, with: " ", options: .regularExpression)
    return text.trimmingCharacters(in: .whitespaces)
}

func runRepositoryLeakageAudit() throws {
    let old = try readRows("Datasets/repository_qa/qa_records_phase28.json")
    let new = try readRows("Datasets/repository_qa_v2/qa_records_phase29_v2.json")
    var rows: [[String: Any]] = []
    for current in new {
        let question = current["question"] as! String
        let answer = current["answer"] as! String
        let family = symbolFamily(current["symbolIdentity"] as! String)
        let path = current["sourceFile"] as! String
        var overlaps: [[String: String]] = []
        for previous in old {
            let oldSymbol = previous["entityKey"] as! String
            var modes: [String] = []
            if question == previous["question"] as! String { modes.append("exact_question") }
            if answer == previous["answer"] as! String { modes.append("exact_answer") }
            if family.caseInsensitiveCompare(symbolFamily(oldSymbol)) == .orderedSame { modes.append("symbol_family") }
            if path == sourcePath(previous["sourceURL"] as! String) { modes.append("source_file") }
            if template(question, symbol: current["symbolIdentity"] as! String) ==
                template(previous["question"] as! String, symbol: oldSymbol) { modes.append("question_template") }
            for mode in modes {
                overlaps.append(["priorID": previous["id"] as! String,
                                 "priorPartition": previous["partition"] as! String, "mode": mode])
            }
        }
        rows.append(["newID": current["id"]!, "newPartition": current["partition"]!,
                     "symbolFamily": family, "sourceFile": path,
                     "overlaps": overlaps] as [String: Any])
    }
    let allOverlap = rows.flatMap { $0["overlaps"] as! [[String: String]] }
    let modes = Dictionary(grouping: allOverlap, by: { $0["mode"]! }).mapValues(\.count)
    let oldTrainSymbols = Set(old.filter { $0["partition"] as? String == "train" }
        .map { symbolFamily($0["entityKey"] as! String).lowercased() })
    let newValidationSymbols = Set(new.filter { $0["partition"] as? String == "validation" }
        .map { symbolFamily($0["symbolIdentity"] as! String).lowercased() })
    try writeJSON(["historicalRecordCount": old.count, "newRecordCount": new.count,
                   "overlapCounts": modes, "records": rows,
                   "newValidationSymbolFamiliesSeenInOldTrain": Array(newValidationSymbols.intersection(oldTrainSymbols)).sorted(),
                   "safeToClaimCrossVersionUnseenSymbol": allOverlap.filter { $0["mode"] == "symbol_family" }.isEmpty,
                   "trainingDecision": "No new-dataset training in R1; semantic/template overlap must be reviewed before future use",
                   "lockedTestContentUsedForModelSelection": false],
                  "repository_leakage_audit.json")
}

private func evaluatedRow(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                          id: String, task: String, question: String, expected: String,
                          sourceSupplied: Bool) -> [String: Any] {
    let prompt = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: question, language: "en", isFreshConversation: true)
    let boundary = probePrefix(model, tokens: prompt)
    let generated = greedy(model, boundary: boundary, terminator: Int32(ByteEncoder.eosTokenId), maxBytes: 160)
    let correct = normalized(generated, language: "en") == normalized(expected, language: "en")
    return ["id": id, "task": task, "question": question, "expected": expected,
            "generated": generated, "exact": correct, "acceptable": correct,
            "sourceSupplied": sourceSupplied]
}

private func excerpt(_ row: [String: Any]) throws -> String {
    let repo = row["repository"] as! String
    let source = row["sourceFile"] as! String
    let root = repo.hasSuffix("SwiftState") ? "Integrations/PFControlPlane/.build/checkouts/SwiftState" :
        "/tmp/pfphase29-swiftcrypt-6347227"
    let url = URL(fileURLWithPath: root).appendingPathComponent(source)
    let data = try Data(contentsOf: url)
    let digest = CryptoKit.SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    guard digest == row["sourceFileSHA256"] as? String else { throw ResearchError("Source digest mismatch for \(source)") }
    let lines = String(decoding: data, as: UTF8.self).components(separatedBy: .newlines)
    let line = row["sourceLine"] as! Int
    let low = max(1, line - 3), high = min(lines.count, line + 9)
    return (low...high).map { "\($0): \(lines[$0 - 1])" }.joined(separator: "\n")
}

func runRepositoryKnowledgeEvaluation() throws {
    guard FileManager.default.fileExists(atPath: researchDirectory.appendingPathComponent("repository_leakage_audit.json").path) else {
        throw ResearchError("Run cross-version leakage audit before repository evaluation")
    }
    let old = try readRows("Datasets/repository_qa/qa_records_phase28.json")
    let new = try readRows("Datasets/repository_qa_v2/qa_records_phase29_v2.json")
    let model = try loadV3()
    let seen = old.filter { $0["partition"] as? String == "train" }
        .sorted { ($0["id"] as! String) < ($1["id"] as! String) }.prefix(8)
    var rows: [[String: Any]] = []
    for row in seen {
        let id = row["id"] as! String, question = row["question"] as! String, answer = row["answer"] as! String
        rows.append(evaluatedRow(model, id: id, task: "seen_train_recall", question: question,
                                 expected: answer, sourceSupplied: false))
        let entity = row["entityKey"] as! String, repo = row["sourceID"] as! String
        let paraphrase = "In the \(repo) code, explain the role of \(entity)."
        rows.append(evaluatedRow(model, id: id, task: "seen_train_paraphrase", question: paraphrase,
                                 expected: answer, sourceSupplied: false))
    }
    for row in new.filter({ $0["partition"] as? String == "validation" }) {
        let sourceText = try excerpt(row)
        let prompt = "Use only this Swift source excerpt to answer.\n\(sourceText)\nQuestion: \(row["question"] as! String)"
        rows.append(evaluatedRow(model, id: row["id"] as! String, task: "in_context_source_comprehension",
                                 question: prompt, expected: row["answer"] as! String,
                                 sourceSupplied: true))
    }
    let summaries = ["seen_train_recall", "seen_train_paraphrase", "in_context_source_comprehension"].map { task -> [String: Any] in
        let subset = rows.filter { $0["task"] as? String == task }
        let exact = subset.filter { $0["exact"] as? Bool == true }.count
        return ["task": task, "sampleCount": subset.count, "exact": exact,
                "acceptable": exact, "wilson95": wilson(exact, subset.count)]
    }
    try writeJSON(["checkpointStep": 179082, "rows": rows, "summaries": summaries,
                   "task4UnseenWithoutFacts": "excluded as invalid memorization test",
                   "historicalValidation": ["exact": 0, "sampleCount": 25,
                                             "scope": "held-out symbols; historical Phase 29A result, not recall of seen facts"],
                   "acceptableDefinition": "Case-folded, punctuation-trimmed exact answer, fixed before evaluation; no candidate-constrained decoding",
                   "historicalLockedTestTouched": false],
                  "repository_knowledge_evaluation.json")
}
