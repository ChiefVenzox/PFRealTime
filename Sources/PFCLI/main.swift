import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFRuntime
import PFGrowth
import PFBenchmark

#if os(Linux)
Device.setDefault(device: .cpu)
#endif

func printBanner() {
    print("""
    ===================================================================
     PFRealTime — Real-Time Stateful Neural Engine
     Pure Swift 6 & MLX-Swift | 128-Bit Event Protocol | Tokenizer-Free
    ===================================================================
    """)
}

func printUsage() {
    printBanner()
    print("""
    Core Workflows:
      pfcli train-sustained [options]
          Train a unified model (V1 / V2-10M / V3-10M-Delta) with atomic checkpoints.

      pfcli chat [options]
          Start interactive byte-level streaming chat on a trained checkpoint.

    Verification Utilities:
      pfcli overfit [--epochs <N>] [--text <string>]
          Run single-batch overfitting verification on PFRT-Micro.

      pfcli benchmark [--profile <micro|1m|10m>]
          Run event codec, state update latency, and throughput benchmarks.

      pfcli compare-baseline [--dataset <path>]
          Compare PFRealTime against Byte-Level N-Gram baselines on unseen text.

      pfcli scaling-report
          Display parameter, memory, and FLOP scaling across all model profiles.

      pfcli help
          Show this help message.

    Research suites & experiment binaries live in Experiments/:
      swift run --package-path Experiments pfresearch <command>
    """)
}

let args = CommandLine.arguments

if args.count < 2 || args[1].lowercased() == "help" || args[1] == "--help" || args[1] == "-h" {
    printUsage()
    exit(0)
}

let command = args[1].lowercased()

switch command {
case "train-sustained":
    runSustainedTrainingCLI(args: args)

case "chat", "interactive-unified":
    runUnifiedInteractiveCLI(args: args)

case "overfit":
    printBanner()
    var epochs = 150
    var text = "PFRealTime Stateful Engine"

    var i = 2
    while i < args.count {
        if args[i] == "--epochs" && i + 1 < args.count {
            epochs = Int(args[i + 1]) ?? 150
            i += 2
        } else if args[i] == "--text" && i + 1 < args.count {
            text = args[i + 1]
            i += 2
        } else {
            i += 1
        }
    }

    print("Verifying backpropagation via single-batch overfitting...")
    print("Target sequence: \"\(text)\" (\(text.utf8.count) bytes)")
    print("Max Epochs: \(epochs)\n")

    let config = ModelConfiguration(
        profile: .micro,
        customLayers: 2,
        customHiddenDim: 96,
        customEmbeddingDim: 48,
        temporal: .disabled
    )
    let model = PFRealTimeModel(config: config)
    let trainConfig = TrainingConfiguration(
        learningRate: 0.015,
        weightDecay: 0.0,
        gradientClipNorm: 1.0
    )
    let trainer = Trainer(model: model, config: trainConfig)

    let res = trainer.overfitSingleBatch(text: text, maxEpochs: epochs, targetLoss: 0.1)

    print("--- OVERFITTING VERIFICATION RESULTS ---")
    print("• Converged:    \(res.converged ? "YES (SUCCESS)" : "NO")")
    print(String(format: "• Initial Loss: %.4f", res.initialLoss))
    print(String(format: "• Final Loss:   %.4f", res.finalLoss))
    print("• Epochs Run:   \(res.epochsRun) / \(epochs)")
    print("----------------------------------------\n")

case "benchmark":
    printBanner()
    let profile: ModelProfile = (args.count > 3 && args[3].lowercased() == "1m") ? .pfrt1M : .micro
    print("Running benchmarks for profile: \(profile.rawValue)...")

    let runner = BenchmarkRunner()
    let res = runner.runBenchmarks(profile: profile, iterations: 100)

    print("\n--- BENCHMARK RESULTS ---")
    print(String(format: "• 128-Bit Event Codec Latency: %.3f µs / event (Target: < 100 µs)", res.eventCodecMicros))
    print(String(format: "• State Update P50 Latency:   %.3f ms", res.stateUpdateP50Ms))
    print(String(format: "• State Update P95 Latency:   %.3f ms", res.stateUpdateP95Ms))
    print(String(format: "• State Update P99 Latency:   %.3f ms", res.stateUpdateP99Ms))
    print(String(format: "• True TTFB (Neural + Sample): %.3f ms (Target: < 50 ms)", res.trueTtfbMs))
    print(String(format: "• Cached-Logit Sampling Time:  %.3f ms (Pure multinomial sampling)", res.cachedSamplingMs))
    print(String(format: "• Generation Throughput:       %.1f bytes / sec", res.throughputBytesPerSec))
    print(String(format: "• Model Parameter Count:       %d (%@)", res.modelParameterCount, profile.rawValue))
    print(String(format: "• Parameter Memory Footprint:  %.2f KB", Float(res.modelMemoryBytes) / 1024.0))
    print(String(format: "• Persistent State Footprint:  %.2f KB (O(1) Bounded)", Float(res.persistentStateBytes) / 1024.0))
    print(String(format: "• MLX GPU Memory:              Active: %.2f MB | Peak: %.2f MB", Float(res.mlxActiveMemoryBytes) / (1024.0 * 1024.0), Float(res.mlxPeakMemoryBytes) / (1024.0 * 1024.0)))
    print(String(format: "• OS Physical Memory (RSS):    Current: %.2f MB | Peak: %.2f MB", Float(res.kernelRssBytes) / (1024.0 * 1024.0), Float(res.peakRssBytes) / (1024.0 * 1024.0)))
    print("--------------------------\n")

case "compare-baseline":
    printBanner()
    var datasetPath = "Datasets/controlled_10kb.txt"
    var i = 2
    while i < args.count {
        if args[i] == "--dataset" && i + 1 < args.count {
            datasetPath = args[i + 1]
            i += 2
        } else {
            i += 1
        }
    }

    print("Loading multi-domain dataset from \(datasetPath)...")
    let engine = DatasetEngine(chunkLength: 32)
    try! engine.loadFile(atPath: datasetPath, valSplit: 0.20)
    engine.finalizeSplits(trainRatio: 0.80, valRatio: 0.10, testRatio: 0.10, enforceNearDuplicateFilter: true)

    let stats = engine.statistics()
    print("Corpus Loaded:")
    print("• Total Documents:   \(stats.totalDocuments)")
    print("• Total Bytes:       \(stats.totalBytes)")
    print("• Train Bytes:       \(stats.trainBytes)")
    print("• Validation Bytes:  \(stats.valBytes)")
    print("• Test Bytes:        \(stats.testBytes)")
    print("• Near-Duplicates:   \(stats.nearDuplicatesFiltered) filtered")
    print("• Dataset Hash:      \(stats.datasetHash)\n")

    print("Fitting Byte-Level N-Gram Baselines on Train Split...")
    let ngram3 = ByteNGramBaseline(n: 3, vocabSize: 264)
    let ngram4 = ByteNGramBaseline(n: 4, vocabSize: 264)
    ngram3.train(tokens: engine.trainTokens)
    ngram4.train(tokens: engine.trainTokens)

    let testTokens = engine.testTokens
    let eval3 = ngram3.evaluate(tokens: testTokens)
    let eval4 = ngram4.evaluate(tokens: testTokens)

    print("--- N-GRAM BASELINE TEST EVALUATION ---")
    print(String(format: "• 3-Gram: Loss = %.4f | BPC = %.4f | Accuracy = %.2f%%", eval3.loss, eval3.bpc, eval3.accuracy * 100.0))
    print(String(format: "• 4-Gram: Loss = %.4f | BPC = %.4f | Accuracy = %.2f%%", eval4.loss, eval4.bpc, eval4.accuracy * 100.0))
    print("---------------------------------------\n")

case "scaling-report":
    printBanner()
    print("--- MODEL SCALING & RESOURCE PROFILES ---")
    print("Profile      | Target     | Actual Params | Diff %  | Master RAM | Grads RAM  | AdamW RAM  | Act RAM (K=64) | State / Snapshots  | Peak RAM    | Train FLOPs/tok")
    print("-------------+------------+---------------+---------+------------+------------+------------+----------------+--------------------+-------------+-----------------")
    let targetMap: [ModelProfile: Double] = [
        .micro: 117_000, .pfrt1M: 1_000_000, .pfrt10M: 10_000_000, .pfrt50M: 50_000_000,
        .pfrt124M: 124_000_000, .pfrt500M: 500_000_000, .pfrt1B: 1_000_000_000
    ]
    let profiles = ScalingCalculator.generateFullReport(temporalEnabled: false, chunkLength: 64, snapshotCapacity: 256)
    for p in profiles {
        let tgt = targetMap[ModelProfile(rawValue: p.profileName)!] ?? Double(p.totalParameters)
        let diffPct = (Double(p.totalParameters) - tgt) / tgt * 100.0
        let masterMB = Double(p.parameterMemoryBytes) / (1024.0 * 1024.0)
        let gradMB = Double(p.gradientMemoryBytes) / (1024.0 * 1024.0)
        let adamwMB = Double(p.adamwOptimizerMemoryBytes) / (1024.0 * 1024.0)
        let actMB = Double(p.activationMemoryBytes) / (1024.0 * 1024.0)
        let stateKB = Double(p.persistentStateBytes) / 1024.0
        let snapKB = Double(p.rollbackSnapshotBytes) / 1024.0
        let peakMB = Double(p.peakUnifiedMemoryBytes) / (1024.0 * 1024.0)

        print(String(
            format: "%-12@ | %10.0f | %13d | %+6.2f%% | %8.2f MB | %8.2f MB | %8.2f MB | %12.2f MB | %5.1fK / %6.1fK | %9.2f MB | %15lld",
            p.profileName, tgt, p.totalParameters, diffPct, masterMB, gradMB, adamwMB, actMB, stateKB, snapKB, peakMB, p.trainingFlopsPerToken
        ))
    }
    print("------------------------------------------------------------------------------------------------------------------------------------------------------\n")

case "train":
    print("The legacy 'pfcli train' command has been removed. Use 'pfcli train-sustained' instead.")
    print("For the historical PFRT-Micro runner, use: swift run --package-path Experiments pfresearch train")
    exit(1)

case "interactive":
    print("The legacy 'pfcli interactive' command has been removed. Use 'pfcli chat' instead.")
    print("For the historical PFRT-Micro REPL, use: swift run --package-path Experiments pfresearch interactive")
    exit(1)

case "audit", "experiments", "verify-generations",
     "eval-phase28", "eval-phase26-completion",
     "eval-post-training", "evaluate-post-training":
    print("'\(command)' moved to the standalone Experiments package. Run:")
    print("  swift run --package-path Experiments pfresearch \(command)")
    exit(1)

case _ where command.hasPrefix("phase"):
    print("'\(command)' moved to the standalone Experiments package. Run:")
    print("  swift run --package-path Experiments pfresearch \(command)")
    exit(1)

default:
    print("Unknown command: \(command)")
    printUsage()
    exit(1)
}
