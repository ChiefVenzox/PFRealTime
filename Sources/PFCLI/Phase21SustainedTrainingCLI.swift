import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFGrowth
import CryptoKit

/// Phase 26 & Phase 25 Production Sustained Pretraining CLI (`pfcli train-sustained`).
/// Supports:
/// - `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` params) with `PFSustainedLearningEngineV4` & `Datasets/corpus_phase26/`.
/// - Explicit dataset-version checkpoint migration (`--migrate-from`), exact full-state resumption (`--resume`),
///   configurable batch/chunk sizes, warmup/cosine LR decay, 4-stage curriculum (`--curriculum-stage`),
///   native Metal parallel scan vs sequential fallback (`--execution-mode`), and machine-readable JSONL telemetry.
/// - Full backward compatibility with `PFUnifiedNeuralArchitectureV1` (`874,425` params) and `Datasets/corpus_phase25/`.
public func runSustainedTrainingCLI(args: [String]) throws {
    print("===================================================================")
    print(" PFRealTime — Sustained Neural Training (Phase 26 / Phase 28)")
    print(" Pure Swift 6 & MLX-Swift | Native Metal Scan | Full State Persistence")
    print(" Target: Physical Apple Silicon M5 (24 GiB Unified Memory)")
    print("===================================================================\n")

    var modelType = "PFUnifiedNeuralArchitectureV2-10M"
    var corpusDir = "Datasets/corpus_phase26"
    var durationHours: Double = 8.0
    var durationSecondsOverride: Double? = nil
    var maxSteps: Int = 500_000
    var optimizerType = "metal-8bit"
    var optimizerWasSpecified = false
    var lr: Float = 2.5e-4
    var minLR: Float? = nil
    var warmupSteps: Int = 200
    var batchSize: Int? = nil
    var chunkSize = 256
    var validationEverySteps = 200
    var checkpointIntervalMins = 15
    var checkpointEveryStepsOverride: Int? = nil
    var checkpointDir = "Checkpoints/phase26_production_10m"
    var initialCheckpointDir: String? = nil
    var migrateFromDir: String? = nil
    var expandFromDir: String? = nil
    var curriculumStageArg = "balanced"
    var executionMode = "metal-parallel"
    var langPrefixProb: Double = 0.85
    var knowledgeCorpusDir: String? = nil
    var repositoryQAIndex: String? = nil
    var repositoryQAShare: Double = 0.50
    var factualQARatioOpt: Double? = nil
    var contextTaskRatioOpt: Double? = nil
    var dialogueCorpusDir: String? = nil
    var dialogueRatioOpt: Double? = nil
    var replayRatioOpt: Double? = nil
    var validationMode: String = "combined"
    var selectiveFreeze: Bool = false
    var anchorLambda: Float = 0.01
    var resume = false
    var offline = false
    var allowRandomInit = false

    var idx = 2
    while idx < args.count {
        let arg = args[idx]
        if (arg == "--model" || arg == "--architecture") && idx + 1 < args.count {
            modelType = args[idx + 1]; idx += 2
        } else if arg == "--corpus-dir" && idx + 1 < args.count {
            corpusDir = args[idx + 1]; idx += 2
        } else if arg == "--knowledge-corpus-dir" && idx + 1 < args.count {
            knowledgeCorpusDir = args[idx + 1]; idx += 2
        } else if arg == "--repo-qa-index" && idx + 1 < args.count {
            repositoryQAIndex = args[idx + 1]; idx += 2
        } else if arg == "--repo-qa-share" && idx + 1 < args.count {
            repositoryQAShare = Double(args[idx + 1]) ?? -1; idx += 2
        } else if arg == "--factual-qa-ratio" && idx + 1 < args.count {
            factualQARatioOpt = Double(args[idx + 1]); idx += 2
        } else if arg == "--context-task-ratio" && idx + 1 < args.count {
            contextTaskRatioOpt = Double(args[idx + 1]); idx += 2
        } else if arg == "--dialogue-corpus-dir" && idx + 1 < args.count {
            dialogueCorpusDir = args[idx + 1]; idx += 2
        } else if arg == "--dialogue-ratio" && idx + 1 < args.count {
            dialogueRatioOpt = Double(args[idx + 1]); idx += 2
        } else if arg == "--replay-ratio" && idx + 1 < args.count {
            replayRatioOpt = Double(args[idx + 1]); idx += 2
        } else if arg == "--validation-mode" && idx + 1 < args.count {
            validationMode = args[idx + 1].lowercased(); idx += 2
        } else if arg == "--selective-freeze" {
            selectiveFreeze = true; idx += 1
        } else if arg == "--anchor-lambda" && idx + 1 < args.count {
            anchorLambda = Float(args[idx + 1]) ?? 0.01; idx += 2
        } else if arg == "--duration-hours" && idx + 1 < args.count {
            durationHours = Double(args[idx + 1]) ?? 8.0; idx += 2
        } else if arg == "--duration-seconds" && idx + 1 < args.count {
            durationSecondsOverride = Double(args[idx + 1]); idx += 2
        } else if arg == "--max-steps" && idx + 1 < args.count {
            maxSteps = Int(args[idx + 1]) ?? 500_000; idx += 2
        } else if arg == "--optimizer" && idx + 1 < args.count {
            optimizerType = args[idx + 1]; optimizerWasSpecified = true; idx += 2
        } else if (arg == "--learning-rate" || arg == "--lr") && idx + 1 < args.count {
            lr = Float(args[idx + 1]) ?? 2.5e-4; idx += 2
        } else if arg == "--min-lr" && idx + 1 < args.count {
            minLR = Float(args[idx + 1]); idx += 2
        } else if arg == "--warmup-steps" && idx + 1 < args.count {
            warmupSteps = Int(args[idx + 1]) ?? 200; idx += 2
        } else if arg == "--batch-size" && idx + 1 < args.count {
            batchSize = Int(args[idx + 1]); idx += 2
        } else if arg == "--chunk-size" && idx + 1 < args.count {
            chunkSize = Int(args[idx + 1]) ?? 256; idx += 2
        } else if arg == "--validation-every-steps" && idx + 1 < args.count {
            validationEverySteps = max(10, Int(args[idx + 1]) ?? 200); idx += 2
        } else if arg == "--checkpoint-interval-mins" && idx + 1 < args.count {
            checkpointIntervalMins = Int(args[idx + 1]) ?? 15; idx += 2
        } else if arg == "--checkpoint-every-steps" && idx + 1 < args.count {
            checkpointEveryStepsOverride = Int(args[idx + 1]); idx += 2
        } else if arg == "--checkpoint-dir" && idx + 1 < args.count {
            checkpointDir = args[idx + 1]; idx += 2
        } else if (arg == "--initial-checkpoint" || arg == "--init-from") && idx + 1 < args.count {
            initialCheckpointDir = args[idx + 1]; idx += 2
        } else if arg == "--migrate-from" && idx + 1 < args.count {
            migrateFromDir = args[idx + 1]; idx += 2
        } else if arg == "--expand-from" && idx + 1 < args.count {
            expandFromDir = args[idx + 1]; idx += 2
        } else if arg == "--curriculum-stage" && idx + 1 < args.count {
            curriculumStageArg = args[idx + 1].lowercased(); idx += 2
        } else if arg == "--execution-mode" && idx + 1 < args.count {
            executionMode = args[idx + 1].lowercased(); idx += 2
        } else if arg == "--lang-prefix-prob" && idx + 1 < args.count {
            langPrefixProb = Double(args[idx + 1]) ?? 0.85; idx += 2
        } else if arg == "--resume" {
            resume = true; idx += 1
        } else if arg == "--offline" {
            offline = true; idx += 1
        } else if arg == "--allow-random-init" {
            allowRandomInit = true; idx += 1
        } else {
            idx += 1
        }
    }

    let corpusURL = URL(fileURLWithPath: corpusDir)
    let isV3Delta = (modelType == "PFUnifiedNeuralArchitectureV3-10M-Delta" || modelType.lowercased() == "v3-10m-delta" || modelType.lowercased() == "delta-10m")
    let resolvedOptimizerType = isV3Delta && !optimizerWasSpecified ? "fp32" : optimizerType
    let is10M = (modelType == "PFUnifiedNeuralArchitectureV2-10M" || modelType.lowercased() == "10m" || modelType.lowercased() == "v2-10m")
    let isPhase26Corpus = FileManager.default.fileExists(atPath: corpusURL.appendingPathComponent("manifest_phase26.json").path)
        || corpusDir.contains("corpus_phase26")

    // -------------------------------------------------------------------------
    // PHASE 28 SUSTAINED DELTA-RULE UNIFIED PRODUCTION PATH (`PFUnifiedNeuralArchitectureV3-10M-Delta`)
    // -------------------------------------------------------------------------
    if isV3Delta {
        if repositoryQAIndex != nil && !(0...1).contains(repositoryQAShare) {
            print("FATAL ERROR: --repo-qa-share must be between 0 and 1.")
            exit(1)
        }
        var repositoryQARecords: [Phase28FactualQARecord] = []
        if let index = repositoryQAIndex {
            let indexURL = URL(fileURLWithPath: index)
            guard let data = try? Data(contentsOf: indexURL),
                  let records = try? JSONDecoder().decode([Phase28FactualQARecord].self, from: data),
                  !records.isEmpty,
                  records.contains(where: { $0.partition == .train }),
                  records.contains(where: { $0.partition == .validation }) else {
                print("FATAL ERROR: --repo-qa-index must contain train and validation Phase 28 QA records.")
                exit(1)
            }
            let manifestURL = indexURL.deletingLastPathComponent().appendingPathComponent("manifest.json")
            if FileManager.default.fileExists(atPath: manifestURL.path) {
                let expectedSHA = (try? Data(contentsOf: manifestURL))
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }?["indexSHA256"] as? String
                let actualSHA = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                guard expectedSHA == actualSHA else {
                    print("FATAL ERROR: Repository QA index does not match its manifest SHA-256.")
                    exit(1)
                }
            }
            let trainEntities = Set(records.filter { $0.partition == .train }.map { "\($0.sourceID)::\($0.entityKey)" })
            let heldOutEntities = Set(records.filter { $0.partition != .train }.map { "\($0.sourceID)::\($0.entityKey)" })
            guard trainEntities.isDisjoint(with: heldOutEntities),
                  Set(records.map(\.id)).count == records.count else {
                print("FATAL ERROR: Repository QA index has duplicate IDs or entity leakage across partitions.")
                exit(1)
            }
            repositoryQARecords = records
            print("   ✓ Loaded \(records.count) source-linked repository QA records (\(records.filter { $0.partition == .train }.count) train, \(records.filter { $0.partition == .validation }.count) validation)")
        }
        let acq = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpusURL)
        _ = acq.loadExistingIfSatisfied(minRequiredBytes: 10_000) ?? acq.acquirePhase26Corpus(enableNetwork: !offline)

        let kDir = URL(fileURLWithPath: knowledgeCorpusDir ?? "Datasets/knowledge_phase28")
        let dDir = URL(fileURLWithPath: dialogueCorpusDir ?? "Datasets/dialogue_phase28")
        let kEngine = PFPhase28FactualKnowledgeCorpusEngine(knowledgeDir: kDir, dialogueDir: dDir, phase26CorpusDir: corpusURL)
        let corpora = kEngine.buildOrLoadPhase28Corpora(enableNetwork: !offline)

        let resolvedBatch = batchSize ?? 4
        let totalDurationSec = durationSecondsOverride ?? (durationHours * 3600.0)
        let ckptRootURL = URL(fileURLWithPath: checkpointDir == "Checkpoints/phase26_production_10m" ? "Checkpoints/phase28_production_delta_10m" : checkpointDir)
        try? FileManager.default.createDirectory(at: ckptRootURL, withIntermediateDirectories: true)

        let lmR = replayRatioOpt ?? 0.35
        let qaR = factualQARatioOpt ?? 0.35
        let dlgR = dialogueRatioOpt ?? 0.15
        let ctxR = contextTaskRatioOpt ?? max(0.0, 1.0 - (lmR + qaR + dlgR))
        let rSum = max(1e-6, lmR + qaR + dlgR + ctxR)
        let nLM = lmR / rSum, nQA = qaR / rSum, nDlg = dlgR / rSum, nCtx = ctxR / rSum

        let trainEngine = PFPhase28TrainingAndCurriculumEngine(
            phase26CorpusDir: corpusURL,
            generalRecords: acq.records,
            qaRecords: corpora.qaRecords,
            dialogues: corpora.dialogueConversations,
            repositoryQARecords: repositoryQARecords,
            repositoryQAShare: repositoryQAIndex == nil ? 0 : repositoryQAShare
        )

        let model = PFUnifiedNeuralArchitectureV3_10M_Delta()
        model.memoryV3.useAcceleratedMetalKernels = (executionMode != "sequential-fallback" && executionMode != "sequential")

        let opt: PFNeuralOptimizerProtocol
        switch resolvedOptimizerType.lowercased() {
        case "error-feedback-8bit", "ef-8bit":
            opt = PFErrorFeedback8BitAdamW(learningRate: lr, weightDecay: 1e-5)
        case "mixed-fp16", "fp16":
            opt = PFMixedPrecisionMetalAdamW(learningRate: lr, weightDecay: 1e-5)
        case "metal-8bit":
            opt = PFLegacy8BitOptimizerAdapter(learningRate: lr, weightDecay: 1e-5)
        default:
            opt = PFFP32MetalAdamW(learningRate: lr, weightDecay: 1e-5)
        }

        var globalStep = 0
        var cumSupBytes = 0

        if resume {
            var restored = false
            for sub in ["latest", "graceful_shutdown"] {
                let cand = ckptRootURL.appendingPathComponent(sub)
                if FileManager.default.fileExists(atPath: cand.appendingPathComponent("weights.bin").path),
                   FileManager.default.fileExists(atPath: cand.appendingPathComponent("optimizer_state.bin").path),
                   let loaded = model.loadCheckpointBundle(from: cand) {
                    guard let oData = loaded.optimizerData, opt.restoreBinaryState(oData) else {
                        print("FATAL ERROR: V3-Delta optimizer state in '\(cand.path)' is incompatible with \(opt.identifier).")
                        exit(1)
                    }
                    globalStep = loaded.step
                    cumSupBytes = loaded.cumulativeBytes
                    print("✓ Resumed V3-Delta Checkpoint '\(cand.path)' [Step: \(globalStep) | Supervised: \(cumSupBytes) B]")
                    restored = true
                    break
                }
            }
            if !restored {
                print("FATAL ERROR: --resume specified, but no V3-Delta checkpoint with optimizer state found in '\(ckptRootURL.path)'.")
                exit(1)
            }
        } else if let initDir = (initialCheckpointDir ?? migrateFromDir) {
            let initURL = URL(fileURLWithPath: initDir)
            let metadataURL = initURL.appendingPathComponent("metadata.json")
            let sourceArchitecture = (try? Data(contentsOf: metadataURL))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }?["architecture"] as? String
            if sourceArchitecture == model.architectureIdentifier,
               let loadedV3 = model.loadCheckpointBundle(from: initURL) {
                globalStep = loadedV3.step
                cumSupBytes = loadedV3.cumulativeBytes
                if let oData = loadedV3.optimizerData, !opt.restoreBinaryState(oData) {
                    print("FATAL ERROR: V3-Delta optimizer state in '\(initDir)' is incompatible with \(opt.identifier).")
                    exit(1)
                }
                print("✓ Initialized from V3-Delta Checkpoint '\(initDir)' [Step: \(globalStep)]")
            } else {
                guard sourceArchitecture == "PFUnifiedNeuralArchitectureV2-10M" else {
                    print("FATAL ERROR: Unsupported or unreadable source checkpoint architecture in '\(initDir)'.")
                    exit(1)
                }
                let srcV2 = PFUnifiedNeuralArchitectureV2_10M()
                let loaderV2 = PFSustainedLearningEngineV4(model: srcV2, scheduler: trainEngine.generalScheduler, batchSize: resolvedBatch, chunkSize: chunkSize)
                do {
                    _ = try loaderV2.migrateOrRestore(from: initURL, preserveOptimizerState: true)
                } catch {
                    print("FATAL ERROR: Could not restore V2 source checkpoint '\(initDir)': \(error)")
                    exit(1)
                }
                let tr = model.transferBackboneFromV2(source: srcV2, transferKeyValQuery: true, calibratedPathwayScale: 0.22)
                globalStep = loaderV2.globalStep
                cumSupBytes = loaderV2.cumulativeSupervisedBytes
                if let fp32Opt = opt as? PFFP32MetalAdamW {
                    var sh: [String: [Int]] = [:]
                    for (k, v) in model.parameters { sh[k] = v.shape }
                    fp32Opt.seedCompatibleMoments(from: loaderV2.metalOptimizer, targetShapes: sh)
                }
                print("✓ Migrated V2 Backbone '\(initDir)' -> V3-Delta (\(tr.transferredParameterCount) / \(model.parameterCount) params transferred from Step \(globalStep))")
            }
        }

        let shutdown = PFGracefulShutdownController()
        shutdown.installSignalHandlers()

        let anchorParams = model.parameters
        eval(Array(anchorParams.values))
        let pKeys = Array(anchorParams.keys).sorted()
        let ckptEvery = checkpointEveryStepsOverride ?? max(25, checkpointIntervalMins * 40)
        let resolvedMinLR = minLR ?? (lr * 0.20)
        let telemetryURL = ckptRootURL.appendingPathComponent("production_telemetry.jsonl")
        let logURL = ckptRootURL.appendingPathComponent("production_training.log")

        func appendLine(_ url: URL, _ line: String) {
            let data = Data((line + "\n").utf8)
            if FileManager.default.fileExists(atPath: url.path), let fh = try? FileHandle(forWritingTo: url) {
                try? fh.seekToEnd()
                try? fh.write(contentsOf: data)
                try? fh.close()
            } else {
                try? data.write(to: url, options: .atomic)
            }
        }

        print("Phase 28 Sustained Delta-Rule Production Session:")
        print("   • Architecture:      \(model.architectureIdentifier) (\(model.parameterCount) parameters)")
        print("   • Optimizer:         \(opt.identifier) | LR: \(lr) -> \(resolvedMinLR) | Anchor λ: \(anchorLambda)")
        print(String(format: "   • Mixture Ratios:    Replay %.0f%% | Factual QA %.0f%% | Dialogue %.0f%% | Context %.0f%%",
                     nLM * 100, nQA * 100, nDlg * 100, nCtx * 100))
        if !repositoryQARecords.isEmpty {
            print(String(format: "   • Repository QA:     %.0f%% of factual QA rows", repositoryQAShare * 100))
        }
        print("   • Batch x Chunk:     \(resolvedBatch) x \(chunkSize) | Target Duration: \(String(format: "%.1f", totalDurationSec))s")
        print("   • Checkpoint Root:   \(ckptRootURL.path)")
        print("   • Live Telemetry:    \(telemetryURL.path)\n")
        fflush(stdout)

        let repositoryTrainNLLBefore = evaluateRepositoryQANLL(model: model, records: trainEngine.trainRepositoryQARecords)
        let repositoryValNLLBefore = evaluateRepositoryQANLL(model: model, records: trainEngine.valRepositoryQARecords)
        if let trainNLL = repositoryTrainNLLBefore, let valNLL = repositoryValNLLBefore {
            print(String(format: "   • Repository QA baseline: train %.4f | held-out %.4f NLL", trainNLL, valNLL))
        }

        var rng = SplitMix64(seed: 2825 ^ UInt64(globalStep))
        let tStart = DispatchTime.now()
        var sessionSteps = 0
        var sessionSupBytes = 0
        var bestValNLL = Float.infinity
        if resume,
           let bestData = try? Data(contentsOf: ckptRootURL.appendingPathComponent("best_combined_validation/metadata.json")),
           let bestMeta = try? JSONSerialization.jsonObject(with: bestData) as? [String: Any],
           let savedBestNLL = bestMeta["latestValidationNLL"] as? NSNumber {
            bestValNLL = savedBestNLL.floatValue
        }
        var lastLossVal: Float = 2.0
        let valToks = trainEngine.generalScheduler.collectPartitionBytes(partition: .validation, maxBytes: 4_096)

        while sessionSteps < maxSteps {
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9
            if elapsed >= totalDurationSec || shutdown.isShutdownRequested { break }
            let p = min(1.0, max(Float(sessionSteps) / Float(max(1, maxSteps)), Float(elapsed / max(1.0, totalDurationSec))))
            let curLR = (sessionSteps < warmupSteps)
                ? (lr * Float(sessionSteps + 1) / Float(max(1, warmupSteps)))
                : (resolvedMinLR + 0.5 * (1.0 + cos(Float.pi * p)) * (lr - resolvedMinLR))
            opt.learningRate = curLR

            let batch = trainEngine.buildMultiObjectiveBatch(
                batchSize: resolvedBatch, chunkSize: chunkSize,
                lmRatio: nLM, qaRatio: nQA, dlgRatio: nDlg, ctxRatio: nCtx, rng: &rng
            )
            let cur = model.parameters
            let pVals = pKeys.map { cur[$0]! }
            let vg = valueAndGrad({ (ps: [MLXArray]) -> [MLXArray] in
                var d: [String: MLXArray] = [:]
                for (i, k) in pKeys.enumerated() { d[k] = ps[i] }
                model.parameters = d
                let tl = model.loss(tokens: batch.tokens, lossMask: batch.lossMask, isDocumentStart: true).loss
                if anchorLambda > 0 {
                    var reg = MLXArray(Float(0.0))
                    for k in ["embedding", "wStage1", "wStage1To2", "wStage2To3", "wFinalOut"] {
                        if let c = d[k], let a = anchorParams[k] { reg = reg + ((c - a) * (c - a)).mean() }
                    }
                    return [tl + MLXArray(anchorLambda) * reg]
                }
                return [tl]
            }, argumentNumbers: Array(0..<pVals.count))

            let (lArr, gs) = vg(pVals)
            var gD: [String: MLXArray] = [:]
            for (i, k) in pKeys.enumerated() { gD[k] = gs[i] }
            let (cl, nArr) = GradientEngine.clipGradientsGPU(gD, maxNorm: 1.0)
            eval([lArr[0], nArr] + Array(cl.values))
            let lv = lArr[0].item(Float.self)
            if lv.isFinite && nArr.item(Float.self).isFinite {
                var u = cur
                opt.update(parameters: &u, gradients: cl)
                model.parameters = u
                lastLossVal = lv
            } else {
                model.parameters = cur
            }
            sessionSteps += 1
            globalStep += 1
            sessionSupBytes += batch.supBytes
            cumSupBytes += batch.supBytes

            if sessionSteps % validationEverySteps == 0 || sessionSteps % ckptEvery == 0 {
                let vNLL = PFHighPrecisionOptimizerResearch.evalStreamNLL(model: model, tokens: valToks)
                let secNow = max(1e-3, Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9)
                let bps = Double(sessionSupBytes) / secNow
                if vNLL < bestValNLL {
                    bestValNLL = vNLL
                    _ = model.saveCheckpointBundle(
                        to: ckptRootURL.appendingPathComponent("best_combined_validation"),
                        category: "best_combined_validation", globalStep: globalStep, learningRate: curLR,
                        cumulativeSupervisedBytes: cumSupBytes, validationNLL: vNLL,
                        optimizerData: opt.exportBinaryState(), optimizerFormat: opt.identifier
                    )
                }
                if sessionSteps % ckptEvery == 0 {
                    _ = model.saveCheckpointBundle(
                        to: ckptRootURL.appendingPathComponent("latest"),
                        category: "latest", globalStep: globalStep, learningRate: curLR,
                        cumulativeSupervisedBytes: cumSupBytes, validationNLL: vNLL,
                        optimizerData: opt.exportBinaryState(), optimizerFormat: opt.identifier
                    )
                }
                let msg = String(format: "[Step %d (+%d)] TrainLoss %.4f | GenValNLL %.4f | LR %.2e | SupBytes %d | Speed %.1f B/s",
                                 globalStep, sessionSteps, lastLossVal, vNLL, curLR, cumSupBytes, bps)
                print(msg)
                print("[pfcontrol] event=step step=\(globalStep)")
                fflush(stdout)
                appendLine(logURL, msg)
                let jsonLine = String(format: "{\"step\":%d,\"sessionSteps\":%d,\"trainLoss\":%.5f,\"valNLL\":%.5f,\"lr\":%.7f,\"cumulativeSupervisedBytes\":%d,\"throughputBs\":%.2f}",
                                      globalStep, sessionSteps, lastLossVal, vNLL, curLR, cumSupBytes, bps)
                appendLine(telemetryURL, jsonLine)
            }
        }

        let finalVal = PFHighPrecisionOptimizerResearch.evalStreamNLL(model: model, tokens: valToks)
        let repositoryTrainNLLAfter = evaluateRepositoryQANLL(model: model, records: trainEngine.trainRepositoryQARecords)
        let repositoryValNLLAfter = evaluateRepositoryQANLL(model: model, records: trainEngine.valRepositoryQARecords)
        if let trainBefore = repositoryTrainNLLBefore, let valBefore = repositoryValNLLBefore,
           let trainAfter = repositoryTrainNLLAfter, let valAfter = repositoryValNLLAfter {
            print(String(format: "   • Repository QA NLL: train %.4f -> %.4f | held-out %.4f -> %.4f", trainBefore, trainAfter, valBefore, valAfter))
        }
        let optStateData = opt.exportBinaryState()
        if shutdown.isShutdownRequested {
            _ = model.saveCheckpointBundle(
                to: ckptRootURL.appendingPathComponent("graceful_shutdown"),
                category: "graceful_shutdown", globalStep: globalStep, learningRate: opt.learningRate,
                cumulativeSupervisedBytes: cumSupBytes, validationNLL: finalVal,
                optimizerData: optStateData, optimizerFormat: opt.identifier
            )
        }
        _ = model.saveCheckpointBundle(
            to: ckptRootURL.appendingPathComponent("latest"),
            category: "latest", globalStep: globalStep, learningRate: opt.learningRate,
            cumulativeSupervisedBytes: cumSupBytes, validationNLL: finalVal,
            optimizerData: optStateData, optimizerFormat: opt.identifier
        )
        let secTotal = max(1e-3, Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9)
        let summaryLine = String(format: "{\"event\":\"session_end\",\"step\":%d,\"sessionSteps\":%d,\"valNLL\":%.5f,\"cumulativeSupervisedBytes\":%d,\"throughputBs\":%.2f}",
                                 globalStep, sessionSteps, finalVal, cumSupBytes, Double(sessionSupBytes) / secTotal)
        appendLine(telemetryURL, summaryLine)
        print("✓ Phase 28 Delta-Rule Session Saved to '\(ckptRootURL.path)' (Step \(globalStep), +\(sessionSteps) steps | +\(sessionSupBytes) B | ValNLL \(String(format: "%.4f", finalVal)))")
        if shutdown.isShutdownRequested {
            print("[pfcontrol] event=shutdown step=\(globalStep) signal=\(shutdown.signalName)")
        } else {
            print("[pfcontrol] event=completed step=\(globalStep) signal=COMPLETED")
        }
        fflush(stdout)
        return
    }

    // -------------------------------------------------------------------------
    // PHASE 27 SUPERVISED DIALOGUE CONSOLIDATION + REPLAY PATH (`--dialogue-corpus-dir` or `--dialogue-ratio`)
    // -------------------------------------------------------------------------
    if is10M && (dialogueCorpusDir != nil || dialogueRatioOpt != nil) {
        let acq = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpusURL)
        _ = acq.loadExistingIfSatisfied(minRequiredBytes: 10_000) ?? acq.acquirePhase26Corpus(enableNetwork: !offline)

        let dlgDirURL = URL(fileURLWithPath: dialogueCorpusDir ?? "Datasets/dialogue_phase27")
        let convJSONURL = dlgDirURL.appendingPathComponent("conversations_phase27.json")
        let conversations: [Phase27DialogueConversation]
        if let cData = try? Data(contentsOf: convJSONURL),
           let decoded = try? JSONDecoder().decode([Phase27DialogueConversation].self, from: cData),
           !decoded.isEmpty {
            conversations = decoded
        } else {
            conversations = PFPhase27ForensicSuite.auditAndCurateDialogueCorpus(
                phase26CorpusDir: corpusURL,
                phase27DialogueDir: dlgDirURL,
                forbiddenEvaluationSubstrings: []
            ).conversations
        }

        let resolvedDlgRatio: Double
        if let dr = dialogueRatioOpt {
            resolvedDlgRatio = min(1.0, max(0.0, dr))
        } else if let rr = replayRatioOpt {
            resolvedDlgRatio = min(1.0, max(0.0, 1.0 - rr))
        } else {
            resolvedDlgRatio = 0.60
        }
        let resolvedBatch = batchSize ?? 4
        let totalDurationSec = durationSecondsOverride ?? (durationHours * 3600.0)
        let ckptRootURL = URL(fileURLWithPath: checkpointDir)

        var sourceCkptURL = URL(fileURLWithPath: initialCheckpointDir ?? "Checkpoints/phase26_production_10m/best_validation")
        if resume {
            var foundResume = false
            for sub in ["graceful_shutdown", "latest", "best_combined_validation", "best_dialogue_validation", "best_general_validation", ""] {
                let cand = sub.isEmpty ? ckptRootURL : ckptRootURL.appendingPathComponent(sub)
                if FileManager.default.fileExists(atPath: cand.appendingPathComponent("weights.bin").path) {
                    sourceCkptURL = cand
                    foundResume = true
                    break
                }
            }
            if !foundResume && initialCheckpointDir == nil {
                throw PFCLIError.checkpointRestoreFailed(
                    path: checkpointDir,
                    reason: "--resume was specified, but no valid checkpoint was found in '\(checkpointDir)'.",
                    recoveryHints: [
                        "Pass a valid checkpoint directory with: pfcli train-sustained --checkpoint-dir <path> --resume ...",
                        "Or specify a source checkpoint with: pfcli train-sustained --initial-checkpoint <path> ..."
                    ]
                )
            }
        }

        let consEngine = PFDialogueConsolidationEngine(
            baseCorpusDir: corpusURL,
            generalRecords: acq.records,
            conversations: conversations
        )
        let model = PFUnifiedNeuralArchitectureV2_10M()
        model.memoryV6.useAcceleratedMetalKernels = (executionMode != "sequential-fallback" && executionMode != "sequential")
        let loader = PFSustainedLearningEngineV4(model: model, scheduler: consEngine.generalScheduler, batchSize: resolvedBatch, chunkSize: chunkSize)
        do {
            _ = try loader.migrateOrRestore(from: sourceCkptURL, preserveOptimizerState: true)
        } catch {
            if allowRandomInit {
                PFCLIErrorBoundary.warn(
                    "Checkpoint restore failed for '\(sourceCkptURL.path)' (\(error.localizedDescription)). Proceeding from random weights because --allow-random-init was explicitly set."
                )
            } else {
                throw PFCLIError.checkpointRestoreFailed(
                    path: sourceCkptURL.path,
                    reason: error.localizedDescription,
                    recoveryHints: [
                        "Pass a valid source checkpoint with: pfcli train-sustained --initial-checkpoint <path> ...",
                        "Or resume an existing consolidation checkpoint with: pfcli train-sustained --checkpoint-dir <path> --resume ...",
                        "To intentionally start Phase 27 dialogue consolidation from random weights, re-run with --allow-random-init"
                    ]
                )
            }
        }

        let shutdown = PFGracefulShutdownController()
        shutdown.installSignalHandlers()

        print("Phase 27 Conversational Consolidation Session:")
        print("   • Architecture:      \(model.architectureIdentifier) (\(model.parameterCount) parameters)")
        print("   • Source Checkpoint: \(sourceCkptURL.path) (Step \(loader.globalStep))")
        print("   • Dialogue Corpus:   \(dlgDirURL.path) (\(conversations.count) verified trees)")
        print("   • Mixture Ratio:     \(String(format: "%.0f%%", resolvedDlgRatio * 100)) Dialogue Supervision / \(String(format: "%.0f%%", (1.0 - resolvedDlgRatio) * 100)) General Replay")
        print("   • Validation Mode:   \(validationMode) | LR: \(lr) | Batch x Chunk: \(resolvedBatch) x \(chunkSize)")
        print("   • Target Duration:   \(String(format: "%.1f", totalDurationSec))s (\(String(format: "%.2f", totalDurationSec / 3600.0))h)\n")
        fflush(stdout)

        let anchorParams = model.parameters
        eval(Array(anchorParams.values))
        let paramKeys = Array(anchorParams.keys).sorted()
        let opt = loader.metalOptimizer
        var rng = SplitMix64(seed: 2724 ^ UInt64(loader.globalStep))
        let tStart = DispatchTime.now()
        var sessionSteps = 0, respBytes = 0, repBytes = 0
        var bestScore = Float.infinity
        let ckptEvery = checkpointEveryStepsOverride ?? max(25, checkpointIntervalMins * 40)

        while sessionSteps < maxSteps {
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9
            if elapsed >= totalDurationSec || shutdown.isShutdownRequested { break }
            let stepProg = Float(sessionSteps) / Float(max(1, maxSteps))
            let timeProg = Float(elapsed / max(1.0, totalDurationSec))
            let p = min(1.0, max(stepProg, timeProg))
            let curLR = (sessionSteps < warmupSteps)
                ? (lr * Float(sessionSteps + 1) / Float(max(1, warmupSteps)))
                : ((minLR ?? (lr * 0.15)) + 0.5 * (1.0 + cos(Float.pi * p)) * (lr - (minLR ?? (lr * 0.15))))
            opt.learningRate = curLR

            let batch = consEngine.nextMixedBatch(batchSize: resolvedBatch, chunkSize: chunkSize, dialogueRatio: resolvedDlgRatio, rng: &rng)
            let curParams = model.parameters
            let pVals = paramKeys.map { curParams[$0]! }
            let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var d: [String: MLXArray] = [:]
                for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                model.parameters = d
                let (tl, _) = model.loss(tokens: batch.tokens, lossMask: batch.lossMask, isDocumentStart: true)
                if anchorLambda > 0 {
                    var reg = MLXArray(Float(0.0))
                    for k in ["wStage1", "wStage1To2", "wStage2To3", "wFinalOut"] {
                        if let c = d[k], let a = anchorParams[k] { reg = reg + ((c - a) * (c - a)).mean() }
                    }
                    return [tl + MLXArray(anchorLambda) * reg]
                }
                return [tl]
            }, argumentNumbers: Array(0..<pVals.count))

            let (lArr, gList) = vg(pVals)
            var gDict: [String: MLXArray] = [:]
            for (i, k) in paramKeys.enumerated() {
                if selectiveFreeze && (k == "embedding" || k.hasPrefix("mem.wR_fast") || k.hasPrefix("mem.wB_fast")) {
                    gDict[k] = MLXArray.zeros(gList[i].shape)
                } else {
                    gDict[k] = gList[i]
                }
            }
            let (clipped, normArr) = GradientEngine.clipGradientsGPU(gDict, maxNorm: 1.0)
            eval([lArr[0], normArr] + Array(clipped.values))
            if lArr[0].item(Float.self).isFinite && normArr.item(Float.self).isFinite {
                var upd = curParams
                opt.update(parameters: &upd, gradients: clipped)
                model.parameters = upd
            } else {
                model.parameters = curParams
            }
            sessionSteps += 1
            loader.recordExternalOptimizationStep(supervisedBytes: batch.responseSupervisedBytes + batch.replaySupervisedBytes)
            respBytes += batch.responseSupervisedBytes
            repBytes += batch.replaySupervisedBytes

            if sessionSteps % validationEverySteps == 0 || sessionSteps % ckptEvery == 0 {
                let vm = consEngine.evaluateValidationMetrics(model: model)
                let score: Float = (validationMode == "dialogue") ? vm.dialogueValNLL : ((validationMode == "general") ? vm.generalValNLL : vm.combinedScore)
                if score < bestScore {
                    bestScore = score
                    _ = try? loader.saveAtomicCheckpoint(rootDir: ckptRootURL, category: .bestValidation, currentLR: curLR)
                }
                if sessionSteps % ckptEvery == 0 {
                    _ = try? loader.saveAtomicCheckpoint(rootDir: ckptRootURL, category: .latest, currentLR: curLR)
                }
                print(String(format: "[Step %d (+%d)] GenVal %.4f | DlgVal %.4f | CondIG +%.4f | RespB %d | ReplayB %d",
                             loader.globalStep, sessionSteps, vm.generalValNLL, vm.dialogueValNLL, vm.valCondInfoGain, respBytes, repBytes))
                print("[pfcontrol] event=step step=\(loader.globalStep)")
                fflush(stdout)
            }
        }

        if shutdown.isShutdownRequested {
            _ = try? loader.saveAtomicCheckpoint(rootDir: ckptRootURL, category: .gracefulShutdown, currentLR: opt.learningRate)
        }
        _ = try? loader.saveAtomicCheckpoint(rootDir: ckptRootURL, category: .latest, currentLR: opt.learningRate)
        print("✓ Phase 27 Conversational Consolidation Session Saved to '\(ckptRootURL.path)' (Step \(loader.globalStep), +\(sessionSteps) steps | RespBytes: \(respBytes) | ReplayBytes: \(repBytes))")
        if shutdown.isShutdownRequested {
            print("[pfcontrol] event=shutdown step=\(loader.globalStep) signal=\(shutdown.signalName)")
        } else {
            print("[pfcontrol] event=completed step=\(loader.globalStep) signal=COMPLETED")
        }
        fflush(stdout)
        return
    }

    // -------------------------------------------------------------------------
    // PHASE 26 PRODUCTION ENGINE V4 PATH (`PFUnifiedNeuralArchitectureV2-10M` + `corpus_phase26`)
    // -------------------------------------------------------------------------
    if is10M && isPhase26Corpus && expandFromDir == nil {
        let phase26OptimizerKind: Phase26OptimizerKind
        switch optimizerType.lowercased() {
        case "metal-8bit": phase26OptimizerKind = .metal8Bit
        case "fp32", "adamw", "adamw-fp32", "fp32-capped20": phase26OptimizerKind = .fp32AdamWCapped20
        case "fp32-uncapped": phase26OptimizerKind = .fp32AdamWUncapped
        default:
            print("FATAL ERROR: Unsupported Phase 26 optimizer '\(optimizerType)'. Use metal-8bit, fp32, or fp32-uncapped.")
            exit(1)
        }
        let acq = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpusURL)
        let manifest = acq.loadExistingIfSatisfied(minRequiredBytes: 10_000) ?? acq.acquirePhase26Corpus(enableNetwork: !offline)

        let resolvedBatch = batchSize ?? 8
        let currCtrl = PFPhase26CurriculumController()
        var mixture: Phase26MixtureConfiguration
        switch curriculumStageArg {
        case "stage_a", "a": mixture = currCtrl.mixtureForStage(.stageA_FoundationLanguage)
        case "stage_b", "b": mixture = currCtrl.mixtureForStage(.stageB_StructuredKnowledge)
        case "stage_c", "c": mixture = currCtrl.mixtureForStage(.stageC_ContextualLearning)
        case "stage_d", "d": mixture = currCtrl.mixtureForStage(.stageD_ConversationalConsolidation)
        default: mixture = Phase26MixtureConfiguration()
        }
        mixture.languagePrefixProbability = langPrefixProb

        let scheduler = PFPhase26CorpusScheduler(
            baseDirectory: corpusURL,
            datasetVersion: manifest.datasetVersion,
            records: acq.records,
            mixture: mixture,
            numLanes: resolvedBatch
        )

        let model = PFUnifiedNeuralArchitectureV2_10M()
        model.memoryV6.useAcceleratedMetalKernels = (executionMode != "sequential-fallback" && executionMode != "sequential")

        let totalDurationSec = durationSecondsOverride ?? (durationHours * 3600.0)
        let resolvedMinLR = minLR ?? (lr * 0.10)
        let ckptEvery = checkpointEveryStepsOverride ?? max(25, checkpointIntervalMins * 40)

        let shutdownController = PFGracefulShutdownController()
        let engine = PFSustainedLearningEngineV4(
            model: model,
            scheduler: scheduler,
            batchSize: resolvedBatch,
            chunkSize: chunkSize,
            baseLR: lr,
            minLR: resolvedMinLR,
            warmupSteps: warmupSteps,
            maxSessionSteps: maxSteps,
            maxDurationSeconds: totalDurationSec,
            validationEverySteps: validationEverySteps,
            checkpointEverySteps: ckptEvery,
            historicalEverySteps: max(400, ckptEvery * 4),
            logEverySteps: 10,
            shutdownController: shutdownController,
            optimizerKind: phase26OptimizerKind
        )

        let ckptRootURL = URL(fileURLWithPath: checkpointDir)
        if resume {
            var restored = false
            // Continue from the newest full-state checkpoint in this output directory.
            for sub in ["latest", "graceful_shutdown", "best_validation", ""] {
                let candidate = sub.isEmpty ? ckptRootURL : ckptRootURL.appendingPathComponent(sub)
                if FileManager.default.fileExists(atPath: candidate.appendingPathComponent("weights.bin").path),
                   let mode = try? engine.migrateOrRestore(from: candidate, preserveOptimizerState: true) {
                    print("✓ Resumed from '\(candidate.path)' [Mode: \(mode.rawValue) | Step: \(engine.globalStep) | Supervised: \(engine.cumulativeSupervisedBytes) B]")
                    restored = true
                    break
                }
            }
            if !restored, let fallback = (migrateFromDir ?? initialCheckpointDir),
               let mode = try? engine.migrateOrRestore(from: URL(fileURLWithPath: fallback), preserveOptimizerState: true) {
                print("✓ Migrated from initial checkpoint '\(fallback)' [Mode: \(mode.rawValue) | Step: \(engine.globalStep)]")
                restored = true
            }
            if !restored {
                print("\nFATAL ERROR: --resume was specified, but no valid checkpoint was found in '\(checkpointDir)'.")
                print("Refusing to silently initialize random weights.")
                exit(1)
            }
        } else if let migDir = (migrateFromDir ?? initialCheckpointDir) {
            do {
                let mode = try engine.migrateOrRestore(from: URL(fileURLWithPath: migDir), preserveOptimizerState: true)
                print("✓ Migrated Checkpoint '\(migDir)' -> '\(checkpointDir)' [Mode: \(mode.rawValue) | Step: \(engine.globalStep)]")
            } catch {
                print("FATAL ERROR: Failed to migrate checkpoint from '\(migDir)': \(error)")
                exit(1)
            }
        }

        print("Phase 26 Production Session Configuration:")
        print("   • Architecture:      \(model.architectureIdentifier) (\(model.parameterCount) parameters)")
        print("   • Optimizer:         \(phase26OptimizerKind.rawValue)")
        print("   • Execution Mode:    \(model.memoryV6.useAcceleratedMetalKernels ? "Native Metal Associative Scan + Fused VJP" : "Sequential Reference Fallback")")
        print("   • Corpus Version:    \(manifest.datasetVersion) (\(manifest.cleanedUniqueBytes) unique B | EN \(String(format: "%.1f%%", manifest.englishPercentage)) / TR \(String(format: "%.1f%%", manifest.turkishPercentage)))")
        print("   • Curriculum Stage:  \(curriculumStageArg) (Lang Prefix Prob: \(String(format: "%.2f", langPrefixProb)))")
        print("   • Batch x Chunk:     \(resolvedBatch) x \(chunkSize) (~\(resolvedBatch * chunkSize) target B/step)")
        print("   • LR Schedule:       Base \(lr) -> Min \(resolvedMinLR) (Warmup: \(warmupSteps) steps)")
        print("   • Target Duration:   \(String(format: "%.2f", totalDurationSec))s (\(String(format: "%.2f", totalDurationSec / 3600.0))h)")
        print("   • Checkpoint Root:   \(ckptRootURL.path)")
        print("   • JSONL Telemetry:   \(ckptRootURL.path)/production_telemetry.jsonl")
        print("   • Human Log File:    \(ckptRootURL.path)/production_training.log\n")
        fflush(stdout)

        let res = engine.runTrainingSession(checkpointRootDir: ckptRootURL, installSignals: true)

        print("\n===================================================================")
        print(" Phase 26 Session Finished (\(res.gracefulShutdownTriggered ? "Graceful Signal Shutdown" : "Completed Budget")):")
        print("   • Global Steps:         \(res.startStep) -> \(res.endStep) (+\(res.sessionSteps))")
        print("   • Supervised Bytes:     +\(res.sessionSupervisedBytes) (Cumulative: \(res.cumulativeSupervisedBytes) | Unique Exposed: \(res.uniqueExposedBytes))")
        print(String(format: "   • Validation NLL:       %.4f -> %.4f (Best: %.4f | BPB: %.3f | PPL: %.2f)",
                     res.initialValNLL, res.finalValNLL, res.bestValNLL, res.finalValBPB, res.finalValPerplexity))
        print(String(format: "   • Language Val NLL:     EN %.4f | TR %.4f", res.englishValNLL, res.turkishValNLL))
        print(String(format: "   • Effective Throughput: %.1f B/s (Active GPU: %.1f B/s)", res.effectiveThroughputBs, res.activeGPUThroughputBs))
        print(String(format: "   • Memory Snapshot:      RSS %.1f MB | MLX Active %.1f MB | Peak %.1f MB",
                     res.memorySnapshot.processRSS_MB, res.memorySnapshot.mlxActiveMemory_MB, res.memorySnapshot.mlxPeakMemory_MB))
        if let lp = res.latestCheckpointDir { print("   • Latest Checkpoint:    \(lp)") }
        if let bp = res.bestCheckpointDir { print("   • Best Checkpoint:      \(bp)") }
        print("===================================================================")
        if res.gracefulShutdownTriggered {
            print("[pfcontrol] event=shutdown step=\(res.endStep) signal=\(shutdownController.signalName)")
        } else {
            print("[pfcontrol] event=completed step=\(res.endStep) signal=COMPLETED")
        }
        fflush(stdout)
        return
    }

    // -------------------------------------------------------------------------
    // LEGACY PHASE 25 ENGINE V3 COMPATIBILITY PATH
    // -------------------------------------------------------------------------
    let reconstructor = PFNativeCorpusReconstructor(outputDirectory: corpusURL)
    let manifest = reconstructor.reconstructFullPhase25Corpus(fetchWikimediaArticles: !offline)
    let resolvedBatch = batchSize ?? (is10M ? 2 : 4)

    let scheduler = PFAdaptiveCorpusScheduler(
        baseDirectory: corpusURL,
        records: reconstructor.records,
        mixture: CorpusMixtureConfiguration(),
        numParallelLanes: resolvedBatch
    )

    var model: PFUnifiedArchitectureModeling
    if let expDir = expandFromDir {
        guard is10M else {
            print("FATAL ERROR: --expand-from requires --model PFUnifiedNeuralArchitectureV2-10M")
            exit(1)
        }
        let loaded = loadUnifiedModelForInference(from: URL(fileURLWithPath: expDir))
        guard let v1 = loaded.model as? PFUnifiedNeuralArchitectureV1 else {
            print("FATAL ERROR: --expand-from source must be PFUnifiedNeuralArchitectureV1")
            exit(1)
        }
        let expanded = UnifiedKnowledgeExpansion.expandKnowledgePreserving(source: v1)
        model = expanded
        print("✓ Knowledge-Preserving Expansion Complete: \(v1.parameterCount) -> \(expanded.parameterCount) parameters (from step \(loaded.step))")
    } else {
        model = is10M ? PFUnifiedNeuralArchitectureV2_10M() : PFUnifiedNeuralArchitectureV1()
    }

    let totalDurationSec = durationSecondsOverride ?? (durationHours * 3600.0)
    let ckptEverySteps = checkpointEveryStepsOverride ?? max(25, (checkpointIntervalMins * 60) * 2)

    let config = Phase25TrainingConfiguration(
        batchSize: resolvedBatch,
        sequenceLength: chunkSize,
        learningRate: lr,
        minLearningRate: minLR ?? (lr * 0.05),
        warmupSteps: warmupSteps,
        maxSteps: maxSteps,
        gradientClipNorm: 1.0,
        weightDecay: 1e-4,
        useQuantizedOptimizer: (optimizerType == "metal-8bit"),
        validationFrequencySteps: validationEverySteps,
        checkpointFrequencySteps: ckptEverySteps,
        historicalSnapshotEverySteps: max(500, ckptEverySteps * 4),
        logFrequencySteps: 20,
        maxDurationSeconds: totalDurationSec,
        lambdaPlasticity: 0.0,
        multiHorizonAuxWeight: 0.0
    )

    let shutdownController = PFGracefulShutdownController()
    let engine = PFSustainedLearningEngineV3(
        model: model,
        scheduler: scheduler,
        config: config,
        shutdownController: shutdownController
    )

    let ckptRootURL = URL(fileURLWithPath: checkpointDir)
    if let expDir = expandFromDir {
        let loaded = loadUnifiedModelForInference(from: URL(fileURLWithPath: expDir))
        engine.markAsKnowledgePreservingExpanded(inheritedStep: loaded.step, inheritedBytes: loaded.supervisedBytes)
    } else if resume {
        var restored = false
        if let mode = try? engine.restoreCheckpointStrict(from: ckptRootURL) {
            print("✓ Resumed from '\(ckptRootURL.path)' [Continuity Mode: \(mode.rawValue) | Step: \(engine.totalOptimizerSteps)]")
            restored = true
        } else if let fallback = initialCheckpointDir,
                  let mode = try? engine.restoreCheckpointStrict(from: URL(fileURLWithPath: fallback)) {
            print("✓ Seeded from initial checkpoint '\(fallback)' [Continuity Mode: \(mode.rawValue) | Step: \(engine.totalOptimizerSteps)]")
            _ = try? engine.saveCompleteCheckpoint(rootDirectory: ckptRootURL, category: .latest)
            restored = true
        }
        if !restored {
            print("\nFATAL ERROR: --resume was specified, but no valid compatible checkpoint was found in '\(checkpointDir)'.")
            exit(1)
        }
    }

    let report = engine.runTrainingSession(
        maxStepsOverride: maxSteps,
        maxSecondsOverride: totalDurationSec,
        checkpointRootDir: ckptRootURL,
        installSignalHandlers: true,
        onTelemetry: { step, trLoss, valLoss, tp in
            let vStr = valLoss != nil ? String(format: "%.4f", valLoss!) : "   ---"
            print(String(format: " Step %6d | Train NLL: %.4f | Val NLL: %@ | Throughput: %7.0f B/s", step, trLoss, vStr as NSString, tp))
            print("[pfcontrol] event=step step=\(step)")
            fflush(stdout)
        }
    )

    print("\nSession Finished (\(report.terminationSignal)): Steps \(report.startStep)->\(report.endStep) | Val NLL \(String(format: "%.4f", report.finalValNLL)) | \(String(format: "%.1f B/s", report.effectiveThroughputBytesPerSec)) | Corpus \(manifest.cleanedUniqueBytes) B")
    if report.gracefulShutdownTriggered {
        print("[pfcontrol] event=shutdown step=\(report.endStep) signal=\(report.terminationSignal)")
    } else {
        print("[pfcontrol] event=completed step=\(report.endStep) signal=\(report.terminationSignal)")
    }
    fflush(stdout)
}

private func evaluateRepositoryQANLL(
    model: PFUnifiedNeuralArchitectureV3_10M_Delta,
    records: [Phase28FactualQARecord]
) -> Float? {
    guard !records.isEmpty else { return nil }
    var total: Float = 0
    var count = 0
    for item in records.prefix(24) {
        let encoded = PFPhase27DialogueFormatter.encodeSupervisedConversation(
            turns: [DialogueTurnPair(userText: item.question, assistantText: item.answer)],
            language: item.language
        )
        let tokens = MLXArray(encoded.tokens).reshaped([1, encoded.tokens.count])
        let mask = MLXArray(encoded.lossMask).reshaped([1, encoded.lossMask.count])
        let loss = model.loss(tokens: tokens, lossMask: mask, isDocumentStart: true).loss
        eval(loss)
        let value = loss.item(Float.self)
        if value.isFinite { total += value; count += 1 }
    }
    return count > 0 ? total / Float(count) : nil
}
