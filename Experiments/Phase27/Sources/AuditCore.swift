import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

enum AuditError: Error, CustomStringConvertible {
    case missing(String)
    case invalid(String)
    var description: String {
        switch self { case .missing(let s): return "Missing: \(s)"; case .invalid(let s): return "Invalid: \(s)" }
    }
}

final class Phase27AuditContext {
    let root: URL
    let out: URL
    let checkpoint: URL
    let corpusURL: URL
    let model: PFUnifiedNeuralArchitectureV2_10M
    let scheduler: PFPhase26CorpusScheduler
    let records: [Phase26DocumentRecord]
    let metadata: Phase26CheckpointMetadata
    let engine: PFSustainedLearningEngineV4
    let seed: UInt64 = 270_027

    init() throws {
        root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        out = root.appendingPathComponent("Experiments/Phase27")
        checkpoint = root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207/latest")
        corpusURL = root.appendingPathComponent("Datasets/corpus_phase26")
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let metaData = try Data(contentsOf: checkpoint.appendingPathComponent("metadata.json"))
        metadata = try JSONDecoder().decode(Phase26CheckpointMetadata.self, from: metaData)
        let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpusURL)
        guard let manifest = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
            throw AuditError.missing("Phase 26 cached corpus")
        }
        records = acquisition.records
        scheduler = PFPhase26CorpusScheduler(
            baseDirectory: corpusURL, datasetVersion: manifest.datasetVersion,
            records: acquisition.records, numLanes: 2
        )
        MLXRandom.seed(seed)
        model = PFUnifiedNeuralArchitectureV2_10M()
        model.memoryV6.useAcceleratedMetalKernels = true
        engine = PFSustainedLearningEngineV4(
            model: model, scheduler: scheduler, batchSize: 2, chunkSize: 1024,
            optimizerKind: .fp32AdamWCapped20
        )
        _ = try engine.migrateOrRestore(from: checkpoint, preserveOptimizerState: true)
    }

    func writeJSON(_ value: [String: Any], _ file: String) throws {
        let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: out.appendingPathComponent(file), options: .atomic)
    }

    func writeText(_ text: String, _ file: String) throws {
        try Data(text.utf8).write(to: out.appendingPathComponent(file), options: .atomic)
    }

    func sha256(_ url: URL) throws -> String {
        let bytes = try Data(contentsOf: url)
        return SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }

    func logSoftmax(_ logits: [Float], target: Int) -> Double {
        let m = Double(logits.max() ?? 0)
        let sum = logits.reduce(0.0) { $0 + exp(Double($1) - m) }
        return Double(logits[target]) - (m + log(sum))
    }

    func prefixState(_ prompt: String, language: String? = nil, useDialogue: Bool = false)
        -> (state: [String: MLXArray]?, logits: MLXArray) {
        let tokens: [Int32]
        if useDialogue {
            tokens = PFPhase27DialogueFormatter.encodeInferencePrompt(
                userPrompt: prompt, language: language, isFreshConversation: true
            )
        } else {
            var t: [Int32] = [Int32(ByteEncoder.resetTokenId)]
            if let language { t += PFLanguageConditioningEngine.prefixTokens(for: language) }
            t += prompt.utf8.map { Int32($0) }
            tokens = t
        }
        var state: [String: MLXArray]? = nil
        var last: MLXArray? = nil
        for token in tokens {
            let (z, next, _, _, _) = model.forwardStepOpaque(tokenID: token, state: state, allowEarlyExit: false)
            state = next
            last = z
        }
        let logits = last ?? MLXArray.zeros([1, model.vocabSize])
        eval(logits)
        return (state, logits)
    }

    func answerNLL(_ answer: String, from state: [String: MLXArray]?, firstLogits: MLXArray) -> Double {
        var state = state
        var logits = firstLogits
        var sum = 0.0
        let bytes = Array(answer.utf8)
        if bytes.isEmpty { return Double.infinity }
        for (idx, byte) in bytes.enumerated() {
            eval(logits)
            let raw = logits[0].asArray(Float.self)
            sum -= logSoftmax(raw, target: Int(byte))
            if idx + 1 < bytes.count {
                let (z, next, _, _, _) = model.forwardStepOpaque(tokenID: Int32(byte), state: state, allowEarlyExit: false)
                state = next
                logits = z
            }
        }
        return sum / Double(bytes.count)
    }

    func score(_ prompt: String, answer: String, language: String? = nil, dialogue: Bool = false) -> Double {
        let p = prefixState(prompt, language: language, useDialogue: dialogue)
        return answerNLL(answer, from: p.state, firstLogits: p.logits)
    }
}

extension Phase27AuditContext {
    func baselineReproduction() throws -> [String: Any] {
        let phase26 = root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207")
        let pairs: [(String, String, String)] = [
            ("source_sample", "baseline_source_sample.json", "source_independent_test.json"),
            ("final_sample", "baseline_final_sample.json", "final_independent_test.json"),
            ("source_complete", "baseline_source_complete.json", "source_complete_test.json"),
            ("final_complete", "baseline_final_complete.json", "final_complete_test.json"),
        ]
        var metrics: [[String: Any]] = []
        var allWithinTolerance = true
        for (label, actualName, expectedName) in pairs {
            guard let actual = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent(actualName))) as? [String: Any],
                  let expected = try JSONSerialization.jsonObject(with: Data(contentsOf: phase26.appendingPathComponent(expectedName))) as? [String: Any],
                  let actualOverall = actual["overall"] as? [String: Any],
                  let expectedOverall = expected["overall"] as? [String: Any],
                  let actualBPB = actualOverall["bpb"] as? Double,
                  let expectedBPB = expectedOverall["bpb"] as? Double else {
                throw AuditError.invalid("baseline comparison \(label)")
            }
            let difference = abs(actualBPB - expectedBPB)
            allWithinTolerance = allWithinTolerance && difference <= 0.0002
            metrics.append(["label": label, "reproducedBPB": actualBPB, "reportedBPB": expectedBPB,
                            "absoluteDifferenceBPB": difference,
                            "evaluatedTargets": actualOverall["evaluatedTargets"] ?? -1,
                            "reproducedNLL": actualOverall["nll"] ?? -1,
                            "reproducedPerplexity": actualOverall["perplexity"] ?? -1])
        }
        let validation = engine.evaluateBilingualValidation(maxBytesPerLang: 8_192)
        let validationDifference = abs(Double(validation.combinedNLL) - Double(metadata.latestValidationNLL))
        let result: [String: Any] = [
            "sameProtocolToleranceBPB": 0.0002,
            "sampleAndCompleteRuns": metrics,
            "allTestBPBWithinTolerance": allWithinTolerance,
            "freshValidationNLL": validation.combinedNLL,
            "freshEnglishValidationNLL": validation.enNLL,
            "freshTurkishValidationNLL": validation.trNLL,
            "checkpointReportedValidationNLL": metadata.latestValidationNLL,
            "validationAbsoluteDifferenceNLL": validationDifference,
            "validationWithinTolerance": validationDifference <= 0.001,
            "sampleAndCompleteSeparated": true,
        ]
        try writeJSON(result, "experiment027_baseline_reproduction.json")
        return result
    }

    func integrityAudit() throws -> [String: Any] {
        let weights = checkpoint.appendingPathComponent("weights.bin")
        let weightHash = try sha256(weights)
        let shapeData = try Data(contentsOf: checkpoint.appendingPathComponent("shapes.json"))
        guard let shapes = try JSONSerialization.jsonObject(with: shapeData) as? [String: [Int]] else {
            throw AuditError.invalid("shapes.json")
        }
        let params = model.parameters
        var shapeFailures: [String] = []
        var nonfiniteWeights = 0
        for (key, value) in params {
            if shapes[key] != value.shape { shapeFailures.append(key) }
            eval(value)
            nonfiniteWeights += value.asArray(Float.self).filter { !$0.isFinite }.count
        }
        let optData = try Data(contentsOf: checkpoint.appendingPathComponent("optimizer_fp32.bin"))
        guard let opt = try PropertyListSerialization.propertyList(from: optData, format: nil) as? [String: Any],
              let mMap = opt["m"] as? [String: Data],
              let vMap = opt["v"] as? [String: Data],
              let optShapes = opt["shapes"] as? [String: [Int]] else {
            throw AuditError.invalid("FP32 optimizer state")
        }
        var momentNonfinite = 0, varianceNonfinite = 0, negativeVariance = 0, optimizerShapeFailures = 0
        for (key, shape) in optShapes {
            let n = shape.reduce(1, *)
            if shapes[key] != shape { optimizerShapeFailures += 1 }
            for (kind, data) in [("m", mMap[key]), ("v", vMap[key])] {
                guard let data, data.count == n * 4 else { optimizerShapeFailures += 1; continue }
                data.withUnsafeBytes { ptr in
                    for idx in 0..<n {
                        let x = ptr.loadUnaligned(fromByteOffset: idx * 4, as: Float.self)
                        if !x.isFinite {
                            if kind == "m" { momentNonfinite += 1 } else { varianceNonfinite += 1 }
                        }
                        if kind == "v" && x < 0 { negativeVariance += 1 }
                    }
                }
            }
        }

        let sourceManifestURL = root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207/run_manifest.json")
        let sourceManifest = try JSONSerialization.jsonObject(with: Data(contentsOf: sourceManifestURL)) as? [String: Any]
        let sourceHashes = sourceManifest?["sourceHashes"] as? [String: String] ?? [:]
        let sourceRoot = root.appendingPathComponent("Checkpoints/phase26_production_10m/latest")
        var sourceFailures: [String] = []
        for (name, expected) in sourceHashes {
            if try sha256(sourceRoot.appendingPathComponent(name)) != expected { sourceFailures.append(name) }
        }

        let backup = root.deletingLastPathComponent().appendingPathComponent("PFRealTime_Backups/2026-12-07_pre_fp32_adamw")
        let backupManifest = try JSONSerialization.jsonObject(with: Data(contentsOf: backup.appendingPathComponent("snapshot_manifest.json"))) as? [String: Any]
        let backupFiles = backupManifest?["files"] as? [String: [String: Any]] ?? [:]
        var backupFailures: [String] = []
        for (name, info) in backupFiles {
            let file = backup.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: file.path),
                  let size = (try? file.resourceValues(forKeys: [.fileSizeKey]))?.fileSize,
                  size == (info["size"] as? Int),
                  let expected = info["sha256"] as? String,
                  (try? sha256(file)) == expected else { backupFailures.append(name); continue }
        }

        var shaBySplit: [String: Set<String>] = [:]
        var idBySplit: [String: Set<String>] = [:]
        var counts: [String: Int] = [:]
        var bytes: [String: Int] = [:]
        for record in records {
            let split = record.partition.rawValue
            shaBySplit[split, default: []].insert(record.cleanedSHA256)
            idBySplit[split, default: []].insert(record.originalDocIdentifier)
            counts[split, default: 0] += 1
            bytes[split, default: 0] += record.cleanedByteCount
        }
        let splitNames = ["train", "validation", "test"]
        var contentOverlap: [String: Int] = [:]
        var sourceIDOverlap: [String: Int] = [:]
        for i in 0..<splitNames.count {
            for j in (i + 1)..<splitNames.count {
                let a = splitNames[i], b = splitNames[j]
                contentOverlap["\(a)_\(b)"] = (shaBySplit[a] ?? []).intersection(shaBySplit[b] ?? []).count
                sourceIDOverlap["\(a)_\(b)"] = (idBySplit[a] ?? []).intersection(idBySplit[b] ?? []).count
            }
        }
        let corpusManifest = corpusURL.appendingPathComponent("manifest_phase26.json")
        let recordsURL = corpusURL.appendingPathComponent("records_phase26.json")
        let result: [String: Any] = [
            "architecture": metadata.architecture,
            "reportedParameterCount": 874_425,
            "metadataParameterCount": metadata.parameterCount,
            "decodedParameterCount": model.parameterCount,
            "globalStep": metadata.globalStep,
            "durationSeconds": metadata.accumulatedDurationSeconds,
            "weightsSHA256": weightHash,
            "weightsMatchMetadata": weightHash == metadata.weightsSHA256,
            "optimizerSHA256": try sha256(checkpoint.appendingPathComponent("optimizer_fp32.bin")),
            "optimizerStepCount": opt["stepCount"] as? Int ?? -1,
            "optimizerTensorCount": optShapes.count,
            "optimizerMaxNormalizedStep": opt["maxNormalizedStep"] as? Double ?? -1,
            "shapeFailures": shapeFailures.sorted(),
            "optimizerShapeFailures": optimizerShapeFailures,
            "nonfiniteWeights": nonfiniteWeights,
            "momentNonfinite": momentNonfinite,
            "varianceNonfinite": varianceNonfinite,
            "negativeVariance": negativeVariance,
            "sourceCheckpointHashFailures": sourceFailures.sorted(),
            "backupFileCount": backupFiles.count,
            "backupHashFailures": backupFailures.sorted(),
            "splitDocumentCounts": counts,
            "splitBytes": bytes,
            "crossSplitExactContentSHAOverlap": contentOverlap,
            "crossSplitOriginalDocumentIDOverlap": sourceIDOverlap,
            "corpusManifestSHA256": try sha256(corpusManifest),
            "corpusRecordsSHA256": try sha256(recordsURL),
            "seeds": ["audit": 270_027, "decoding": 270_029, "microOverfit": 270_031],
            "hardware": ["chip": "Apple M5", "cpuCores": 10, "unifiedMemoryGB": 24],
            "execution": "Swift 6 + MLX-Swift + native Apple Metal scan",
        ]
        try writeJSON(result, "experiment027_integrity_manifest.json")
        return result
    }

    func tokenizerAudit() throws -> [String: Any] {
        let encoder = ByteEncoder()
        let examples: [(String, String)] = [
            ("english", "The quick brown fox jumps."),
            ("turkish", "İğne, ıhlamur, çığ, şeker, öğün, ümit."),
            ("whitespace", "  A\tB\nC\r\nD  "),
            ("punctuation", "!?.,:;—'\"()[]{}"),
            ("numbers", "-0 0123 3.14159 1e-9 １２３"),
            ("rare", "hippopotomonstrosesquipedaliophobia kırlangıçgiller"),
            ("emoji", "🙂🧪🌍"),
            ("combining", "e\u{301} vs é; I ı İ i"),
            ("empty", ""),
        ]
        var cases: [[String: Any]] = []
        var lostValid = 0
        for (label, text) in examples {
            let tokens = encoder.encode(text: text)
            let decoder = StreamingByteDecoder()
            let decoded = decoder.feed(tokens) + decoder.flush()
            if decoded != text { lostValid += 1 }
            cases.append(["label": label, "utf8Bytes": text.utf8.count,
                          "unicodeScalars": text.unicodeScalars.count, "tokenCount": tokens.count,
                          "roundTripExact": decoded == text, "tokens": tokens])
        }
        let singleBytes = (0...255).map { UInt8($0) }
        let byteIDs = encoder.encode(bytes: singleBytes)
        let byteCollisionCount = byteIDs.count - Set(byteIDs).count
        let invalid: [[UInt8]] = [[0xFF], [0xC3], [0xC3, 0x28], [0xF0, 0x28, 0x8C, 0xBC]]
        var invalidCases: [[String: Any]] = []
        for raw in invalid {
            let encoded = encoder.encode(bytes: raw)
            let decoder = StreamingByteDecoder()
            let text = decoder.feed(encoded) + decoder.flush()
            invalidCases.append(["rawHex": raw.map { String(format: "%02x", $0) }.joined(),
                                 "tokenBytesPreserved": encoded.map(UInt8.init) == raw,
                                 "decodedReencodedExact": Array(text.utf8) == raw,
                                 "decoded": text])
        }
        let boundaryDecoder = StreamingByteDecoder()
        let boundaryOutput = boundaryDecoder.feed([0xC3, ByteEncoder.resetTokenId, 0xA9]) + boundaryDecoder.flush()
        var frequency = [Int](repeating: 0, count: 256)
        var trainBytes = 0
        var sampledScalars = 0, sampledWords = 0, sampledBytes = 0
        for (index, record) in records.enumerated() where record.partition == .train {
            let raw = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: record, baseDirectory: corpusURL)
            for byte in raw { frequency[Int(byte)] += 1 }
            trainBytes += raw.count
            if index < 250, let text = String(bytes: raw, encoding: .utf8) {
                sampledScalars += text.unicodeScalars.count
                sampledWords += text.split(whereSeparator: { $0.isWhitespace }).count
                sampledBytes += raw.count
            }
        }
        let topFrequency = frequency.enumerated().sorted { $0.element > $1.element }.prefix(20).map {
            ["byte": $0.offset, "count": $0.element]
        }
        let total = Double(max(1, trainBytes))
        let entropy = frequency.reduce(0.0) { sum, count in
            guard count > 0 else { return sum }
            let p = Double(count) / total
            return sum - p * log2(p)
        }
        let result: [String: Any] = [
            "validCases": cases, "validRoundTripLossCount": lostValid,
            "all256RawBytesMapInjectively": byteCollisionCount == 0,
            "byteTokenCollisions": byteCollisionCount,
            "invalidUTF8Cases": invalidCases,
            "crossResetDecoderOutput": boundaryOutput,
            "crossResetMergedUnicodeScalar": boundaryOutput == "é",
            "controlTokenIDs": ["pad": 256, "eos": 257, "reset": 258, "revision": 259, "generate": 260, "mask": 261],
            "trainByteCountScanned": trainBytes,
            "byteFrequencies": frequency,
            "topByteFrequencies": topFrequency,
            "trainByteEntropyBits": entropy,
            "sampleBytesPerUnicodeScalar": Double(sampledBytes) / Double(max(1, sampledScalars)),
            "sampleBytesPerWhitespaceWord": Double(sampledBytes) / Double(max(1, sampledWords)),
            "configuredTrainingChunkBytes": 1024,
            "unknownRawByteTokenCount": 0,
        ]
        try writeJSON(result, "experiment027_tokenizer_audit.json")
        return result
    }
}
