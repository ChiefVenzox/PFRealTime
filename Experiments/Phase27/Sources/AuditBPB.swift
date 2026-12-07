import Foundation
import MLX
import PFByteEngine
import PFNeural
import PFTraining

extension Phase27AuditContext {
    func bpbDecompositionAudit() throws -> [String: Any] {
        let tokenizerData = try Data(contentsOf: out.appendingPathComponent("experiment027_tokenizer_audit.json"))
        let tokenizerObject = try JSONSerialization.jsonObject(with: tokenizerData) as? [String: Any] ?? [:]
        let frequency = tokenizerObject["byteFrequencies"] as? [Int] ?? [Int](repeating: 0, count: 256)
        let totalTraining = Double(max(1, frequency.reduce(0, +)))

        let sourceModel = PFUnifiedNeuralArchitectureV2_10M()
        sourceModel.memoryV6.useAcceleratedMetalKernels = true
        let sourceScheduler = PFPhase26CorpusScheduler(
            baseDirectory: corpusURL, datasetVersion: "corpus_phase26_v2", records: records, numLanes: 2
        )
        let loader = PFSustainedLearningEngineV4(model: sourceModel, scheduler: sourceScheduler, batchSize: 2, chunkSize: 1024)
        _ = try loader.migrateOrRestore(from: root.appendingPathComponent("Checkpoints/phase26_production_10m/latest"), preserveOptimizerState: false)

        func evaluate(_ m: PFUnifiedNeuralArchitectureV2_10M, _ tokens: [Int32]) -> [String: [String: Any]] {
            var groups: [String: (sum: Double, count: Int)] = [:]
            var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
            var offset = 0
            while offset + 257 <= tokens.count {
                let slice = Array(tokens[offset..<(offset + 257)])
                let input = MLXArray(Array(slice[0..<256])).reshaped([1, 256])
                let (logits, _, _, nextState) = m.forwardSequence(tokens: input, initialState: state, isDocumentStart: offset == 0)
                let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
                eval(logProbs, nextState.sFast, nextState.matrixMem)
                let values = logProbs.asArray(Float.self)
                var skipPrefix = 0
                for pos in 0..<256 {
                    let target = Int(slice[pos + 1])
                    if target == ByteEncoder.resetTokenId { continue }
                    if slice[pos] == 263 { skipPrefix = 8 }
                    if skipPrefix > 0 { skipPrefix -= 1; continue }
                    let nll = -Double(values[pos * 264 + target])
                    let category: String
                    if target >= 256 { category = "control_token" }
                    else if [9, 10, 13, 32].contains(target) { category = "whitespace" }
                    else if (48...57).contains(target) { category = "digit" }
                    else if (65...90).contains(target) || (97...122).contains(target) { category = "ascii_letter" }
                    else if target >= 128 { category = "utf8_nonascii_byte" }
                    else if (33...47).contains(target) || (58...64).contains(target) ||
                                (91...96).contains(target) || (123...126).contains(target) { category = "punctuation_symbol" }
                    else { category = "other_ascii" }
                    let position = pos < 16 ? "0_15" : pos < 64 ? "16_63" : pos < 128 ? "64_127" : "128_255"
                    let count = target < 256 ? frequency[target] : 0
                    let rate = Double(count) / totalTraining
                    let freqBin = rate >= 0.01 ? "common_ge_1pct" : rate >= 0.0001 ? "medium" : "rare_lt_0p01pct"
                    let before = Array(slice[0...pos]).map(Int.init)
                    let lastDistance = before.reversed().firstIndex(of: target).map { $0 + 1 }
                    let recency = lastDistance == nil ? "not_seen_in_window" : lastDistance! <= 8 ? "seen_last_8" :
                        lastDistance! <= 32 ? "seen_last_32" : "seen_earlier_256"
                    for group in ["all:all", "byte:\(category)", "position:\(position)",
                                  "frequency:\(freqBin)", "byte_recency:\(recency)"] {
                        var item = groups[group] ?? (0, 0)
                        item.sum += nll; item.count += 1
                        groups[group] = item
                    }
                }
                state = (
                    sFast: stopGradient(nextState.sFast), sMid: stopGradient(nextState.sMid),
                    sPhrase: stopGradient(nextState.sPhrase), sSlow: stopGradient(nextState.sSlow),
                    sUltra: stopGradient(nextState.sUltra), matrixMem: stopGradient(nextState.matrixMem)
                )
                offset += 256
            }
            var out: [String: [String: Any]] = [:]
            for (group, value) in groups {
                let mean = value.sum / Double(max(1, value.count))
                out[group] = ["targets": value.count, "nll": mean, "bpb": mean / log(2.0)]
            }
            return out
        }

        let sample = scheduler.collectPartitionBytes(partition: .test, maxBytes: 24_576)
        let sourceGroups = evaluate(sourceModel, sample)
        let finalGroups = evaluate(model, sample)
        var rows: [[String: Any]] = []
        for key in Set(sourceGroups.keys).union(finalGroups.keys).sorted() {
            guard let a = sourceGroups[key], let b = finalGroups[key],
                  let sourceNLL = a["nll"] as? Double, let finalNLL = b["nll"] as? Double,
                  let count = a["targets"] as? Int else { continue }
            let pieces = key.split(separator: ":", maxSplits: 1).map(String.init)
            rows.append(["group": pieces.first ?? "", "category": pieces.last ?? "",
                         "targets": count, "sourceNLL": sourceNLL, "finalNLL": finalNLL,
                         "sourceBPB": sourceNLL / log(2.0), "finalBPB": finalNLL / log(2.0),
                         "deltaBPB": (finalNLL - sourceNLL) / log(2.0)])
        }
        for domain in Phase26KnowledgeDomain.allCases {
            let stream = scheduler.collectPartitionBytes(partition: .test, domain: domain, maxBytes: 8_192)
            let a = evaluate(sourceModel, stream)["all:all"]
            let b = evaluate(model, stream)["all:all"]
            if let a, let b, let an = a["nll"] as? Double, let bn = b["nll"] as? Double {
                rows.append(["group": "domain", "category": domain.rawValue,
                             "targets": a["targets"] ?? 0, "sourceNLL": an, "finalNLL": bn,
                             "sourceBPB": an / log(2.0), "finalBPB": bn / log(2.0),
                             "deltaBPB": (bn - an) / log(2.0)])
            }
        }
        let result: [String: Any] = [
            "sourceCheckpointStep": loader.globalStep,
            "finalCheckpointStep": metadata.globalStep,
            "sampleByteBudget": 24_576,
            "rows": rows,
            "recencyCaveat": "Byte recurrence is a local statistical proxy, not semantic dependency complexity.",
            "aggregation": "Target-weighted mean NLL per group, then divide by ln(2); independent sample and domain strata kept separate.",
        ]
        try writeJSON(result, "experiment027_bpb_decomposition.json")
        let header = "group,category,targets,source_nll,final_nll,source_bpb,final_bpb,delta_bpb\n"
        let csv = header + rows.map { row in
            "\(row["group"]!),\(row["category"]!),\(row["targets"]!),\(row["sourceNLL"]!),\(row["finalNLL"]!),\(row["sourceBPB"]!),\(row["finalBPB"]!),\(row["deltaBPB"]!)"
        }.joined(separator: "\n") + "\n"
        try writeText(csv, "experiment027_bpb_decomposition.csv")
        return result
    }
}
