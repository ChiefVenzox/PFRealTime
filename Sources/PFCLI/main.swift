import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFRuntime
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
    Commands:
      pfcli benchmark [--profile <micro|1m|10m>]
          Run event codec, state update latency, and throughput benchmarks.

      pfcli overfit [--epochs <N>] [--text <string>]
          Run single-batch overfitting scientific verification.

      pfcli interactive [--profile <micro|1m>]
          Start interactive real-time REPL with persistent neural state.
          Special commands in REPL:
            :reset        - Reset persistent neural state to zero
            :rollback <n> - Rollback neural state by <n> tokens (simulate backspaces)
            :stats        - Display model parameter and state memory footprint
            :quit         - Exit REPL

      pfcli help
          Show this help message.
    """)
}

let args = CommandLine.arguments

if args.count < 2 || args[1] == "help" {
    printUsage()
    exit(0)
}

let command = args[1].lowercased()

switch command {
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
    print(String(format: "• Time to First Byte (TTFB):   %.3f ms (Target: < 50 ms)", res.ttfbMs))
    print(String(format: "• Generation Throughput:       %.1f bytes / sec", res.throughputBytesPerSec))
    print(String(format: "• Model Parameter Count:       %d (%@)", res.modelParameterCount, profile.rawValue))
    print(String(format: "• Parameter Memory Footprint:  %.2f KB", Float(res.modelMemoryBytes) / 1024.0))
    print(String(format: "• Persistent State Footprint:  %.2f KB (O(1) Bounded)", Float(res.persistentStateBytes) / 1024.0))
    print("--------------------------\n")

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

case "interactive":
    printBanner()
    let profile: ModelProfile = (args.count > 3 && args[3].lowercased() == "1m") ? .pfrt1M : .micro
    print("Initializing persistent neural model (\(profile.rawValue))...")

    let model = PFRealTimeModel(profile: profile, temporalEnabled: true)
    let engine = InferenceEngine(model: model)

    print("Model initialized: \(model.trainableParameterCount) parameters.")
    print("Stateful REPL ready. Type your prompt and press Enter. Special commands: :reset, :rollback <n>, :stats, :quit\n")

    while true {
        print("PFRT> ", terminator: "")
        fflush(nil)
        guard let line = readLine() else { break }
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)

        if trimmed == ":quit" || trimmed == ":exit" {
            print("Exiting PFRealTime.")
            break
        } else if trimmed == ":reset" {
            engine.reset()
            print("[Neural state reset to zero]\n")
            continue
        } else if trimmed.hasPrefix(":rollback") {
            let parts = trimmed.split(separator: " ")
            let count = (parts.count > 1 ? Int(parts[1]) : nil) ?? 1
            engine.stateManager.rollback(count: count)
            print("[State rolled back by \(count) tokens]\n")
            continue
        } else if trimmed == ":stats" {
            print("""
            [Model Stats]
            Profile:        \(profile.rawValue)
            Parameters:     \(model.trainableParameterCount)
            State Memory:   \(model.createInitialState().memoryFootprintBytes) bytes
            Tokens Ingested:\(engine.stateManager.tokenHistory.count)
            """)
            continue
        }

        guard !trimmed.isEmpty else { continue }

        // Ingest input incrementally
        let count = engine.ingest(text: trimmed + "\n")
        print("[Ingested \(count) bytes into persistent state]")

        // Stream output
        print("PFRealTime: ", terminator: "")
        fflush(nil)

        _ = engine.generate(config: InferenceConfiguration(maxOutputBytes: 128)) { char in
            print(char, terminator: "")
            fflush(nil)
            return true
        }
        print("\n")
    }

default:
    print("Unknown command: \(command)")
    printUsage()
    exit(1)
}
