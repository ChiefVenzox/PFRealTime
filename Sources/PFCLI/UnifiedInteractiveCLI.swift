import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

/// Upgraded Phase 25 Interactive Neural Inference CLI (`pfcli chat`).
/// Resolves:
/// 1. Double-last-byte prompt ingestion defect (processes final prompt byte once and samples byte 0 from its logits).
/// 2. Multi-byte UTF-8 Turkish character dropping (`StreamingByteDecoder` decodes incremental UTF-8 cleanly).
/// 3. Automatic architecture detection (`PFUnifiedNeuralArchitectureV1` vs `PFUnifiedNeuralArchitectureV2-10M`)
///    across both Phase 25 complete checkpoint directories (`latest/`, `best_validation/`) and legacy Phase 24 dirs.
/// 4. Explicit inference modes (`completion`, `persistent`, `dialogue`, `user_input_only`), `topK`, `seed`,
///    generation cancellation on SIGINT, and real TTFB / throughput telemetry.
public func runUnifiedInteractiveCLI(args: [String]) {
    printBanner()
    print("===================================================================")
    print(" PFRealTime — Phase 25 Interactive Neural Inference REPL")
    print(" Pure Swift 6 & MLX-Swift | Native Apple Silicon M5 Metal GPU")
    print("===================================================================\n")

    var checkpointDir = "Checkpoints/phase25_improved_874k"
    if !FileManager.default.fileExists(atPath: checkpointDir) {
        checkpointDir = "Checkpoints/phase24_sustained_production"
    }
    var temp: Float = 0.70
    var topK: Int = 40
    var topP: Float = 0.90
    var maxOutputBytes: Int = 160
    var seed: UInt64 = 42
    var useFixedSeed: Bool = false
    var mode: UnifiedInferenceMode = .independentCompletion
    var singlePromptExit: String? = nil

    var idx = 2
    while idx < args.count {
        let a = args[idx]
        if a == "--checkpoint-dir" && idx + 1 < args.count {
            checkpointDir = args[idx + 1]; idx += 2
        } else if (a == "--temp" || a == "--temperature") && idx + 1 < args.count {
            temp = Float(args[idx + 1]) ?? 0.70; idx += 2
        } else if a == "--topk" && idx + 1 < args.count {
            topK = Int(args[idx + 1]) ?? 40; idx += 2
        } else if a == "--topp" && idx + 1 < args.count {
            topP = Float(args[idx + 1]) ?? 0.90; idx += 2
        } else if a == "--max-bytes" && idx + 1 < args.count {
            maxOutputBytes = Int(args[idx + 1]) ?? 160; idx += 2
        } else if a == "--seed" && idx + 1 < args.count {
            seed = UInt64(args[idx + 1]) ?? 42
            useFixedSeed = true
            idx += 2
        } else if a == "--mode" && idx + 1 < args.count {
            if let m = UnifiedInferenceMode(rawValue: args[idx + 1]) { mode = m }
            idx += 2
        } else if a == "--prompt" && idx + 1 < args.count {
            singlePromptExit = args[idx + 1]; idx += 2
        } else {
            idx += 1
        }
    }

    let loaded = loadUnifiedModelForInference(from: URL(fileURLWithPath: checkpointDir))
    let model = loaded.model
    print("✓ Loaded Architecture: \(model.architectureIdentifier) (\(model.parameterCount) parameters)")
    print("✓ Checkpoint Source:   \(loaded.resolvedPath)")
    print("✓ Verified Step:       \(loaded.step) | Supervised Exposure: \(loaded.supervisedBytes) bytes\n")

    let shutdown = PFGracefulShutdownController()
    shutdown.installSignalHandlers()

    var persistentState: [String: MLXArray]? = nil
    var turnCount = 0

    func runSingleTurn(_ rawInput: String) {
        let lang = PFNativeCorpusReconstructor.classifyLanguage(text: rawInput)
        let startState: [String: MLXArray]?
        switch mode {
        case .independentCompletion, .resetAfterResponse:
            startState = nil
        case .persistentContinuation, .userInputOnly, .experimentalDialogue:
            startState = persistentState
        }

        let promptTokens: [Int32]
        let stopEOS: Bool
        if mode == .experimentalDialogue {
            promptTokens = PFDialogueLearningPipeline.encodeInferenceDialoguePrompt(
                userPrompt: rawInput,
                language: lang,
                isFirstTurn: (startState == nil)
            )
            stopEOS = true
        } else {
            promptTokens = Array(rawInput.utf8).map { Int32($0) }
            stopEOS = false
        }

        let activeSeed = useFixedSeed ? seed : UInt64.random(in: 1...UInt64.max)
        let decoder = StreamingByteDecoder()

        let t0 = DispatchTime.now()
        var curState = startState
        var curLogits: MLXArray? = nil
        for tok in promptTokens {
            let (z, nSt, _, _, _) = model.forwardStepOpaque(tokenID: tok, state: curState, allowEarlyExit: false)
            curState = nSt
            curLogits = z
        }
        if curLogits == nil {
            let (z, nSt, _, _, _) = model.forwardStepOpaque(tokenID: Int32(ByteEncoder.resetTokenId), state: curState, allowEarlyExit: false)
            curState = nSt
            curLogits = z
        }
        eval(curLogits!)
        let promptEndState = curState

        print("Response: ", terminator: "")
        fflush(stdout)

        var rng = SplitMix64(seed: activeSeed)
        var stepLogits = curLogits!
        var ttfbMs = 0.0
        var generatedCount = 0

        for stepIdx in 0..<maxOutputBytes {
            if shutdown.isShutdownRequested {
                print(" [Cancelled]", terminator: "")
                shutdown.reset()
                break
            }
            let chosen = PFPromptConditioningInvestigator.sampleToken(
                logits: stepLogits,
                greedy: temp <= 0.01,
                temperature: temp,
                topK: topK,
                topP: topP,
                allowEOS: stopEOS,
                rng: &rng
            )
            if stepIdx == 0 {
                ttfbMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
            }
            if stopEOS && chosen == PFDialogueControlTokens.eosToken {
                break
            }
            let b = UInt8(clamping: max(0, min(255, chosen)))
            generatedCount += 1
            if let str = decoder.feed(b) {
                print(str, terminator: "")
                fflush(stdout)
            }

            if stepIdx + 1 < maxOutputBytes {
                let (nz, nst, _, _, _) = model.forwardStepOpaque(tokenID: chosen, state: curState, allowEarlyExit: false)
                eval(nz)
                curState = nst
                stepLogits = nz
            }
        }
        let tail = decoder.flush()
        if !tail.isEmpty && tail != "\u{FFFD}" {
            print(tail, terminator: "")
        }

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9
        let bps = elapsed > 0 ? Double(generatedCount) / elapsed : 0.0

        switch mode {
        case .independentCompletion, .resetAfterResponse:
            persistentState = nil
        case .userInputOnly:
            persistentState = promptEndState
        case .persistentContinuation, .experimentalDialogue:
            persistentState = curState
        }
        turnCount += 1
        print(String(format: "\n[Metrics: %d bytes | TTFB: %.2f ms | Throughput: %.1f B/s | Mode: %@ | Seed: %llu]\n",
                     generatedCount, ttfbMs, bps, mode.rawValue, activeSeed))
    }

    if let oneShot = singlePromptExit {
        runSingleTurn(oneShot)
        return
    }

    print("""
    Interactive REPL Ready (Mode: \(mode.rawValue)).
    Commands:
      :mode <completion|persistent|dialogue|user_input_only>
      :temp <val>      - Sampling temperature (current: \(temp))
      :topk <val>      - Top-K cutoff (current: \(topK))
      :topp <val>      - Nucleus Top-P cutoff (current: \(topP))
      :maxbytes <val>  - Maximum generated bytes (current: \(maxOutputBytes))
      :seed <val|auto> - Fixed deterministic seed or random per turn
      :info / :stats   - Display model, memory, and checkpoint diagnostics
      :reset           - Reset recurrent neural state to zero (preserves weights)
      :quit / :exit    - Exit REPL
    """)

    while true {
        if shutdown.isShutdownRequested {
            print("\nExiting PFRealTime interactive runtime.")
            break
        }
        print("PFRT[\(mode.rawValue)]> ", terminator: "")
        fflush(stdout)
        guard let line = readLine() else { break }
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)

        if trimmed == ":quit" || trimmed == ":exit" {
            print("Exiting PFRealTime interactive runtime.")
            break
        } else if trimmed == ":reset" {
            persistentState = nil
            print("[Recurrent neural state reset to zero; learned weights untouched]\n")
        } else if trimmed == ":info" || trimmed == ":stats" {
            let rssMB = Double(MemoryTracker.currentResidentMemoryBytes()) / 1_048_576.0
            print("""
            --- [PFRealTime Runtime Diagnostics] ---
            • Architecture: \(model.architectureIdentifier)
            • Parameters:   \(model.parameterCount)
            • Checkpoint:   \(loaded.resolvedPath) (Step \(loaded.step))
            • Mode:         \(mode.rawValue) (Turns in session: \(turnCount))
            • Sampling:     temp=\(temp), topK=\(topK), topP=\(topP), maxBytes=\(maxOutputBytes)
            • Resident RAM: \(String(format: "%.2f MB", rssMB))
            ----------------------------------------
            """)
        } else if trimmed.hasPrefix(":temp ") {
            if let v = Float(trimmed.dropFirst(6).trimmingCharacters(in: .whitespaces)) {
                temp = v; print("[Temperature = \(temp)]\n")
            }
        } else if trimmed.hasPrefix(":topk ") {
            if let v = Int(trimmed.dropFirst(6).trimmingCharacters(in: .whitespaces)) {
                topK = max(0, v); print("[Top-K = \(topK)]\n")
            }
        } else if trimmed.hasPrefix(":topp ") {
            if let v = Float(trimmed.dropFirst(6).trimmingCharacters(in: .whitespaces)) {
                topP = min(1.0, max(0.05, v)); print("[Top-P = \(topP)]\n")
            }
        } else if trimmed.hasPrefix(":maxbytes ") {
            if let v = Int(trimmed.dropFirst(10).trimmingCharacters(in: .whitespaces)) {
                maxOutputBytes = max(1, v); print("[Max bytes = \(maxOutputBytes)]\n")
            }
        } else if trimmed.hasPrefix(":seed ") {
            let arg = trimmed.dropFirst(6).trimmingCharacters(in: .whitespaces)
            if arg == "auto" {
                useFixedSeed = false; print("[Seed set to auto-random]\n")
            } else if let s = UInt64(arg) {
                seed = s; useFixedSeed = true; print("[Fixed seed = \(seed)]\n")
            }
        } else if trimmed.hasPrefix(":mode ") {
            let arg = String(trimmed.dropFirst(6)).trimmingCharacters(in: .whitespaces)
            if let m = UnifiedInferenceMode(rawValue: arg) {
                mode = m
                if m == .independentCompletion { persistentState = nil }
                print("[Inference mode = \(mode.rawValue)]\n")
            } else {
                print("[Valid modes: completion, persistent, dialogue, user_input_only]\n")
            }
        } else if !trimmed.isEmpty {
            runSingleTurn(trimmed)
        }
    }
}

public func loadUnifiedModelForInference(from dir: URL) -> (model: PFUnifiedArchitectureModeling, resolvedPath: String, step: Int, supervisedBytes: Int) {
    let fm = FileManager.default
    let candidates = [
        dir.appendingPathComponent("best_validation"),
        dir.appendingPathComponent("latest"),
        dir.appendingPathComponent("graceful_shutdown"),
        dir
    ]

    for c in candidates {
        let mURL = c.appendingPathComponent("metadata.json")
        let wURL = c.appendingPathComponent("weights.bin")
        if fm.fileExists(atPath: mURL.path) && fm.fileExists(atPath: wURL.path),
           let mData = try? Data(contentsOf: mURL),
           let meta = try? JSONDecoder().decode(Phase25CompleteCheckpointMetadata.self, from: mData),
           let wData = try? Data(contentsOf: wURL),
           let pDict = try? PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] {
            let model: PFUnifiedArchitectureModeling = (meta.architecture == "PFUnifiedNeuralArchitectureV2-10M")
                ? PFUnifiedNeuralArchitectureV2_10M()
                : PFUnifiedNeuralArchitectureV1()
            var newP = model.parameters
            for (k, arr) in pDict {
                if let ex = newP[k], ex.size == arr.count {
                    newP[k] = MLXArray(arr).reshaped(ex.shape)
                }
            }
            eval(Array(newP.values))
            model.parameters = newP
            return (model, c.path, meta.step, meta.cumulativeSupervisedBytes)
        }
    }

    // Legacy Phase 24 checkpoint fallback
    for pfx in ["phase24", "phase23", "phase22", "phase21"] {
        let mURL = dir.appendingPathComponent("\(pfx)_metadata.json")
        let wURL = dir.appendingPathComponent("\(pfx)_weights.bin")
        if fm.fileExists(atPath: mURL.path) && fm.fileExists(atPath: wURL.path),
           let mData = try? Data(contentsOf: mURL),
           let json = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
           let wData = try? Data(contentsOf: wURL),
           let pDict = try? PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] {
            let model = PFUnifiedNeuralArchitectureV1()
            var newP = model.parameters
            for (k, arr) in pDict {
                if let ex = newP[k], ex.size == arr.count {
                    newP[k] = MLXArray(arr).reshaped(ex.shape)
                }
            }
            eval(Array(newP.values))
            model.parameters = newP
            let step = json["step"] as? Int ?? 0
            let bytes = json["processedBytes"] as? Int ?? 0
            return (model, dir.path, step, bytes)
        }
    }

    print("FATAL ERROR: Could not find valid unified checkpoint at \(dir.path)")
    exit(1)
}
