import Foundation
import CryptoKit
import MLX
import PFByteEngine
import PFNeural
import PFTraining

private struct Phase26CompletionSplitMetrics: Codable {
    let evaluatedTargets: Int
    let nll: Double
    let bpb: Double
    let perplexity: Double
    let top1Accuracy: Double
    let top5Accuracy: Double
}

private struct Phase26CompletionEvaluation: Codable {
    let checkpoint: String
    let checkpointStep: Int
    let weightsSHA256: String
    let maxBytesPerSplit: Int
    let overall: Phase26CompletionSplitMetrics
    let english: Phase26CompletionSplitMetrics
    let turkish: Phase26CompletionSplitMetrics
}

/// Reuses the held-out token stream and 256-byte window method from the Phase 27 forensic audit.
/// The default overall stream is 24,576 bytes, matching the reported Phase 26 2.1154 BPB baseline.
public func runPhase26CompletionEvaluation(args: [String]) throws {
    var checkpointDir: String?
    var outputFile: String?
    var maxBytes = 24_576
    var idx = 2
    while idx < args.count {
        switch args[idx] {
        case "--checkpoint-dir":
            checkpointDir = try optionValue(args, at: idx); idx += 2
        case "--output-file" where idx + 1 < args.count:
            outputFile = args[idx + 1]; idx += 2
        case "--max-test-bytes" where idx + 1 < args.count:
            maxBytes = max(512, Int(args[idx + 1]) ?? 24_576); idx += 2
        default:
            idx += 1
        }
    }
    guard let checkpointDir else {
        throw CLIError("Use --checkpoint-dir <Phase 26 checkpoint directory>.")
    }

    let checkpointURL = URL(fileURLWithPath: checkpointDir)
    let weightsURL = checkpointURL.appendingPathComponent("weights.bin")
    guard let weights = try? Data(contentsOf: weightsURL),
          let metadata = try? Data(contentsOf: checkpointURL.appendingPathComponent("metadata.json")),
          let meta = try? JSONSerialization.jsonObject(with: metadata) as? [String: Any],
          let expectedSHA = meta["weightsSHA256"] as? String else {
        throw CLIError("Cannot read weights.bin or metadata.json in '\(checkpointDir)'. Use --checkpoint-dir with a complete local Phase 26 checkpoint, e.g. Checkpoints/phase26_production_10m/latest.")
    }
    let actualSHA = SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
    guard actualSHA == expectedSHA else {
        throw CLIError("Weights checksum mismatch in '\(checkpointDir)'. Restore the complete checkpoint or choose a different --checkpoint-dir.")
    }

    let corpusURL = URL(fileURLWithPath: "Datasets/corpus_phase26")
    let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpusURL)
    guard let corpus = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
        throw CLIError("Restore the cached Phase 26 corpus under Datasets/corpus_phase26 before running evaluation.")
    }
    let scheduler = PFPhase26CorpusScheduler(
        baseDirectory: corpusURL, datasetVersion: corpus.datasetVersion,
        records: acquisition.records, numLanes: 2
    )
    let model = PFUnifiedNeuralArchitectureV2_10M()
    model.memoryV6.useAcceleratedMetalKernels = true
    let loader = PFSustainedLearningEngineV4(model: model, scheduler: scheduler, batchSize: 2, chunkSize: 1024)
    do {
        _ = try loader.migrateOrRestore(from: checkpointURL, preserveOptimizerState: false)
    } catch {
        throw CLIError("Cannot load '\(checkpointDir)': \(error.localizedDescription) Choose a complete V2 checkpoint with --checkpoint-dir.")
    }

    func evaluate(_ tokens: [Int32]) -> Phase26CompletionSplitMetrics {
        let window = 256
        var sumNLL = 0.0
        var targets = 0
        var top1 = 0
        var top5 = 0
        var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        var offset = 0
        while offset + window + 1 <= tokens.count {
            let slice = Array(tokens[offset..<(offset + window + 1)])
            let input = MLXArray(Array(slice[0..<window])).reshaped([1, window])
            let (logits, _, _, nextState) = model.forwardSequence(
                tokens: input, initialState: state, isDocumentStart: offset == 0
            )
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            eval(logProbs, nextState.sFast, nextState.matrixMem)
            let values = logProbs.asArray(Float.self)
            var skipLanguagePrefix = 0
            for pos in 0..<window {
                let target = Int(slice[pos + 1])
                if target == Int(ByteEncoder.resetTokenId) { continue }
                if slice[pos] == 263 { skipLanguagePrefix = 8 }
                if skipLanguagePrefix > 0 { skipLanguagePrefix -= 1; continue }
                let base = pos * 264
                let targetLogProb = values[base + target]
                sumNLL -= Double(targetLogProb)
                var better = 0
                for token in 0..<264 where token != target {
                    if values[base + token] > targetLogProb { better += 1 }
                }
                if better == 0 { top1 += 1 }
                if better < 5 { top5 += 1 }
                targets += 1
            }
            state = (
                sFast: stopGradient(nextState.sFast), sMid: stopGradient(nextState.sMid),
                sPhrase: stopGradient(nextState.sPhrase), sSlow: stopGradient(nextState.sSlow),
                sUltra: stopGradient(nextState.sUltra), matrixMem: stopGradient(nextState.matrixMem)
            )
            offset += window
        }
        let nll = targets > 0 ? sumNLL / Double(targets) : Double.nan
        return Phase26CompletionSplitMetrics(
            evaluatedTargets: targets, nll: nll, bpb: nll / log(2.0), perplexity: exp(nll),
            top1Accuracy: targets > 0 ? Double(top1) / Double(targets) : 0,
            top5Accuracy: targets > 0 ? Double(top5) / Double(targets) : 0
        )
    }

    let overall = evaluate(scheduler.collectPartitionBytes(partition: .test, maxBytes: maxBytes))
    let english = evaluate(scheduler.collectPartitionBytes(partition: .test, language: "en", maxBytes: min(maxBytes, 16_384)))
    let turkish = evaluate(scheduler.collectPartitionBytes(partition: .test, language: "tr", maxBytes: min(maxBytes, 16_384)))
    let report = Phase26CompletionEvaluation(
        checkpoint: checkpointURL.path,
        checkpointStep: loader.globalStep,
        weightsSHA256: actualSHA,
        maxBytesPerSplit: maxBytes,
        overall: overall, english: english, turkish: turkish
    )
    if let outputFile {
        let url = URL(fileURLWithPath: outputFile)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(report).write(to: url, options: .atomic)
    }
    print(String(format: "Phase 26 independent test: Step %d | Overall %.4f NLL / %.4f BPB / %.3f PPL (%d targets) | EN %.4f BPB | TR %.4f BPB",
                 loader.globalStep, overall.nll, overall.bpb, overall.perplexity, overall.evaluatedTargets,
                 english.bpb, turkish.bpb))
}
