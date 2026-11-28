import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFGrowth
import CryptoKit

/// Phase 25 Production Sustained Pretraining CLI (`pfcli train-sustained`).
/// Supports:
/// - Both `PFUnifiedNeuralArchitectureV1` (874,425 params) and `PFUnifiedNeuralArchitectureV2-10M` (10,130,329 params).
/// - Fresh initialization, knowledge-preserving V1->V2 expansion (`--expand-from`), and strict full-state resumption (`--resume`).
/// - Balanced bilingual multi-domain `PFAdaptiveCorpusScheduler`.
/// - Reliable non-deadlocking `SIGINT` (Ctrl+C) and `SIGTERM` graceful shutdown with verified checkpoint saving.
public func runSustainedTrainingCLI(args: [String]) {
    print("===================================================================")
    print(" PFRealTime — Phase 25: Sustained Neural Pretraining Engine (V3)")
    print(" Pure Swift 6 & MLX-Swift | 100% Metal GPU | Full State Persistence")
    print(" Target: Apple Silicon M5 (24 GiB Unified Memory)")
    print("===================================================================\n")

    var modelType = "PFUnifiedNeuralArchitectureV1"
    var corpusDir = "Datasets/corpus_phase25"
    var durationHours: Double = 8.0
    var durationSecondsOverride: Double? = nil
    var maxSteps: Int = 500_000
    var optimizerType = "metal-8bit"
    var lr: Float = 3e-4
    var batchSize: Int? = nil
    var chunkSize = 128
    var checkpointIntervalMins = 15
    var checkpointDir = "Checkpoints/phase25_sustained_production"
    var initialCheckpointDir: String? = nil
    var expandFromDir: String? = nil
    var resume = false
    var offline = false

    var idx = 2
    while idx < args.count {
        let arg = args[idx]
        if arg == "--model" && idx + 1 < args.count {
            modelType = args[idx + 1]; idx += 2
        } else if arg == "--corpus-dir" && idx + 1 < args.count {
            corpusDir = args[idx + 1]; idx += 2
        } else if arg == "--duration-hours" && idx + 1 < args.count {
            durationHours = Double(args[idx + 1]) ?? 8.0; idx += 2
        } else if arg == "--duration-seconds" && idx + 1 < args.count {
            durationSecondsOverride = Double(args[idx + 1]); idx += 2
        } else if arg == "--max-steps" && idx + 1 < args.count {
            maxSteps = Int(args[idx + 1]) ?? 500_000; idx += 2
        } else if arg == "--optimizer" && idx + 1 < args.count {
            optimizerType = args[idx + 1]; idx += 2
        } else if arg == "--learning-rate" && idx + 1 < args.count {
            lr = Float(args[idx + 1]) ?? 3e-4; idx += 2
        } else if arg == "--batch-size" && idx + 1 < args.count {
            batchSize = Int(args[idx + 1]); idx += 2
        } else if arg == "--chunk-size" && idx + 1 < args.count {
            chunkSize = Int(args[idx + 1]) ?? 128; idx += 2
        } else if arg == "--checkpoint-interval-mins" && idx + 1 < args.count {
            checkpointIntervalMins = Int(args[idx + 1]) ?? 15; idx += 2
        } else if arg == "--checkpoint-dir" && idx + 1 < args.count {
            checkpointDir = args[idx + 1]; idx += 2
        } else if arg == "--initial-checkpoint" && idx + 1 < args.count {
            initialCheckpointDir = args[idx + 1]; idx += 2
        } else if arg == "--expand-from" && idx + 1 < args.count {
            expandFromDir = args[idx + 1]; idx += 2
        } else if arg == "--resume" {
            resume = true; idx += 1
        } else if arg == "--offline" {
            offline = true; idx += 1
        } else {
            idx += 1
        }
    }

    // Load or reconstruct Phase 25 balanced corpus
    let corpusURL = URL(fileURLWithPath: corpusDir)
    let reconstructor = PFNativeCorpusReconstructor(outputDirectory: corpusURL)
    let manifest = reconstructor.reconstructFullPhase25Corpus(fetchWikimediaArticles: !offline)
    let is10M = (modelType == "PFUnifiedNeuralArchitectureV2-10M" || modelType == "10m")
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
    let ckptEverySteps = max(25, (checkpointIntervalMins * 60) * 2)

    let config = Phase25TrainingConfiguration(
        batchSize: resolvedBatch,
        sequenceLength: chunkSize,
        learningRate: lr,
        minLearningRate: lr * 0.05,
        warmupSteps: 100,
        maxSteps: maxSteps,
        gradientClipNorm: 1.0,
        weightDecay: 1e-4,
        useQuantizedOptimizer: (optimizerType == "metal-8bit"),
        validationFrequencySteps: 100,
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
            print("\nFATAL ERROR: --resume was specified, but no valid compatible checkpoint was found in '\(checkpointDir)'\(initialCheckpointDir != nil ? " or '\(initialCheckpointDir!)'" : "").")
            print("Refusing to silently initialize random weights.")
            exit(1)
        }
    }

    print("Session Configuration:")
    print("   • Architecture:      \(model.architectureIdentifier) (\(model.parameterCount) parameters)")
    print("   • Corpus Unique:     \(manifest.cleanedUniqueBytes) bytes (EN: \(String(format: "%.1f%%", manifest.englishPercentage)), TR: \(String(format: "%.1f%%", manifest.turkishPercentage)))")
    print("   • Batch x Chunk:     \(resolvedBatch) x \(chunkSize) (\(resolvedBatch * (chunkSize - 1)) supervised bytes/step)")
    print("   • Target Duration:   \(String(format: "%.2f", totalDurationSec))s (\(String(format: "%.2f", totalDurationSec / 3600.0))h)")
    print("   • Checkpoint Root:   \(ckptRootURL.path) (categories: latest, best_validation, historical, graceful_shutdown)")
    print("   • Live Log File:     \(ckptRootURL.path)/production_training.log\n")

    let report = engine.runTrainingSession(
        maxStepsOverride: maxSteps,
        maxSecondsOverride: totalDurationSec,
        checkpointRootDir: ckptRootURL,
        installSignalHandlers: true,
        onTelemetry: { step, trLoss, valLoss, tp in
            let vStr = valLoss != nil ? String(format: "%.4f", valLoss!) : "   ---"
            print(String(format: " Step %6d | Train NLL: %.4f | Val NLL: %@ | Throughput: %7.0f B/s", step, trLoss, vStr as NSString, tp))
            fflush(stdout)
        }
    )

    print("\n===================================================================")
    print(" Session Finished (\(report.terminationSignal)):")
    print("   • Steps: \(report.startStep) -> \(report.endStep) (+\(report.stepsCompletedInRun))")
    print("   • Supervised Bytes: +\(report.supervisedBytesInRun) (Cumulative: \(report.cumulativeSupervisedBytes))")
    print("   • Validation NLL: \(String(format: "%.4f", report.initialValNLL)) -> \(String(format: "%.4f", report.finalValNLL)) (Best: \(String(format: "%.4f", report.bestValNLL)))")
    print("   • English Val NLL: \(String(format: "%.4f", report.englishValNLL)) | Turkish Val NLL: \(String(format: "%.4f", report.turkishValNLL))")
    print("   • Effective Throughput: \(String(format: "%.1f B/s", report.effectiveThroughputBytesPerSec)) (Active GPU: \(String(format: "%.1f B/s", report.activeGPUThroughputBytesPerSec)))")
    if let lp = report.latestCheckpointPath { print("   • Latest Checkpoint: \(lp)") }
    if let bp = report.bestCheckpointPath { print("   • Best Checkpoint:   \(bp)") }
    print("===================================================================")
}
