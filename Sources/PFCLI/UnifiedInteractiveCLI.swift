import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

/// Upgraded Phase 26 Interactive Neural Inference CLI (`pfcli chat`).
/// Supports:
/// - Phase 26 (`Phase26CheckpointMetadata`), Phase 25 (`Phase25CompleteCheckpointMetadata`), and Phase 24 checkpoints.
/// - Automatic architecture detection (`PFUnifiedNeuralArchitectureV2-10M` and `PFUnifiedNeuralArchitectureV1`).
/// - Explicit inference modes (`completion`, `persistent`, `dialogue`, `user_input_only`).
/// - Validated native 264-symbol language conditioning (`--lang auto|en|tr|none` via `<SYSTEM_CONTEXT>LANG=EN|TR\n`, zero character filtering).
/// - Temperature, Top-K, Top-P, deterministic/auto seeds, `<EOS>` termination, incremental UTF-8 streaming, and SIGINT cancellation.
public func runUnifiedInteractiveCLI(args: [String]) throws {
    printBanner()
    print("===================================================================")
    print(" PFRealTime — Phase 26 Interactive Neural Inference REPL")
    print(" Pure Swift 6 & MLX-Swift | Native Apple Silicon M5 Metal GPU")
    print("===================================================================\n")

    var settings = ChatSettings()
    var checkpointDir: String?
    var singlePromptExit: String?
    var idx = 2
    while idx < args.count {
        let name = args[idx]
        if name == "--reset-each-turn" {
            settings.resetEachTurn = true
            idx += 1
            continue
        }
        let value = try optionValue(args, at: idx)
        switch name {
        case "--checkpoint-dir": checkpointDir = value
        case "--prompt": singlePromptExit = value
        default: try settings.apply(name, value: value)
        }
        idx += 2
    }

    let loaded = try loadChatCheckpoint(directory: checkpointDir)
    let model = loaded.model
    print("✓ Loaded Architecture: \(model.architectureIdentifier) (\(model.parameterCount) parameters)")
    print("✓ Checkpoint Source:   \(loaded.resolvedPath)")
    print("✓ Verified Step:       \(loaded.step) | Supervised Exposure: \(loaded.supervisedBytes) bytes")
    print("✓ Language Context:    \(settings.language.rawValue)\n")

    let shutdown = PFGracefulShutdownController()
    shutdown.installSignalHandlers()

    var persistentState: [String: MLXArray]? = nil
    var turnCount = 0

    func resolveConditionedLanguage(for input: String) -> String? {
        switch settings.language {
        case .unconditioned: return nil
        case .english: return "en"
        case .turkish: return "tr"
        case .autoDetect: return PFLanguageConditioningEngine.inferPromptLanguage(input)
        }
    }

    func runSingleTurn(_ rawInput: String) {
        let startState: [String: MLXArray]?
        if settings.resetEachTurn {
            startState = nil
        } else {
            switch settings.mode {
            case .independentCompletion, .resetAfterResponse:
                startState = nil
            case .persistentContinuation, .userInputOnly, .experimentalDialogue:
                startState = persistentState
            }
        }

        let condLang = resolveConditionedLanguage(for: rawInput)
        var promptTokens: [Int32] = []
        let stopEOS: Bool
        if settings.mode == .experimentalDialogue {
            promptTokens = PFPhase27DialogueFormatter.encodeInferencePrompt(
                userPrompt: rawInput,
                language: condLang,
                isFreshConversation: startState == nil
            )
            stopEOS = true
        } else {
            if startState == nil {
                promptTokens.append(Int32(ByteEncoder.resetTokenId))
            }
            if let cl = condLang, startState == nil {
                promptTokens.append(contentsOf: PFLanguageConditioningEngine.prefixTokens(for: cl))
            }
            promptTokens.append(contentsOf: Array(rawInput.utf8).map { Int32($0) })
            stopEOS = true
        }

        let activeSeed = settings.seed ?? UInt64.random(in: 1...UInt64.max)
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

        for stepIdx in 0..<settings.sampling.maxOutputBytes {
            if shutdown.isShutdownRequested {
                print(" [Cancelled]", terminator: "")
                shutdown.reset()
                break
            }
            let chosen = PFPromptConditioningInvestigator.sampleToken(
                logits: stepLogits,
                greedy: settings.sampling.temperature <= 0.01,
                temperature: settings.sampling.temperature,
                topK: settings.sampling.topK,
                topP: settings.sampling.topP,
                allowEOS: stopEOS,
                rng: &rng
            )
            if stepIdx == 0 {
                ttfbMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
            }
            if stopEOS && chosen == PFDialogueControlTokens.eosToken {
                // Feed <EOS=257> into recurrent state so multi-turn dialogue state matches training!
                let (_, nst, _, _, _) = model.forwardStepOpaque(tokenID: chosen, state: curState, allowEarlyExit: false)
                curState = nst
                break
            }
            if chosen >= 256 {
                if stepIdx + 1 < settings.sampling.maxOutputBytes {
                    let (nz, nst, _, _, _) = model.forwardStepOpaque(tokenID: chosen, state: curState, allowEarlyExit: false)
                    eval(nz)
                    curState = nst
                    stepLogits = nz
                }
                continue
            }
            let b = UInt8(clamping: max(0, min(255, chosen)))
            generatedCount += 1
            if let str = decoder.feed(b) {
                print(str, terminator: "")
                fflush(stdout)
            }

            if stepIdx + 1 < settings.sampling.maxOutputBytes {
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

        if settings.resetEachTurn {
            persistentState = nil
        } else {
            switch settings.mode {
            case .independentCompletion, .resetAfterResponse:
                persistentState = nil
            case .userInputOnly:
                persistentState = promptEndState
            case .persistentContinuation, .experimentalDialogue:
                persistentState = curState
            }
        }
        turnCount += 1
        print(String(format: "\n[Metrics: %d bytes | TTFB: %.2f ms | Throughput: %.1f B/s | Mode: %@ | Lang: %@ | Seed: %llu]\n",
                     generatedCount, ttfbMs, bps, settings.mode.rawValue, condLang ?? "none", activeSeed))
    }

    if let oneShot = singlePromptExit {
        runSingleTurn(oneShot)
        return
    }

    func printHelp() {
        print("""
        Interactive REPL Ready (Mode: \(settings.mode.rawValue) | Lang: \(settings.language.rawValue)).
        Commands:
          :mode <completion|persistent|dialogue|user_input_only>
          :lang <auto|en|tr|none> - Native <SYSTEM_CONTEXT> language conditioning (current: \(settings.language.rawValue))
          :temp <val>      - Sampling temperature (current: \(settings.sampling.temperature))
          :topk <val>      - Top-K cutoff (current: \(settings.sampling.topK))
          :topp <val>      - Nucleus Top-P cutoff (current: \(settings.sampling.topP))
          :maxbytes <val>  - Maximum generated bytes (current: \(settings.sampling.maxOutputBytes))
          :seed <val|auto> - Fixed deterministic seed or random per turn
          :info / :stats   - Display model, memory, and checkpoint diagnostics
          :reset           - Reset recurrent neural state to zero (preserves weights)
          :help            - Show commands and current settings
          :quit / :exit    - Exit REPL
        """)
    }
    printHelp()

    while true {
        if shutdown.isShutdownRequested {
            print("\nExiting PFRealTime interactive runtime.")
            break
        }
        print("PFRT[\(settings.mode.rawValue):\(settings.language.rawValue)]> ", terminator: "")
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
            let mem = PFHardwareResourceMonitor.captureSnapshot()
            print("""
            --- [PFRealTime Runtime Diagnostics] ---
            • Architecture: \(model.architectureIdentifier)
            • Parameters:   \(model.parameterCount)
            • Checkpoint:   \(loaded.resolvedPath) (Step \(loaded.step))
            • Mode / Lang:  \(settings.mode.rawValue) / \(settings.language.rawValue) (Turns in session: \(turnCount))
            • Sampling:     temp=\(settings.sampling.temperature), topK=\(settings.sampling.topK), topP=\(settings.sampling.topP), maxBytes=\(settings.sampling.maxOutputBytes)
            • Memory:       RSS \(String(format: "%.1f MB", mem.processRSS_MB)) | MLX Active \(String(format: "%.1f MB", mem.mlxActiveMemory_MB))
            ----------------------------------------
            """)
        } else if trimmed == ":help" {
            printHelp()
        } else if trimmed.hasPrefix(":") {
            let (name, value) = splitREPLCommand(trimmed)
            do {
                let message = try settings.apply(name, value: value)
                if name == ":mode" && settings.mode == .independentCompletion { persistentState = nil }
                print("[\(message)]\n")
            } catch {
                reportCLIError(error, command: "chat")
            }
        } else if !trimmed.isEmpty {
            runSingleTurn(trimmed)
        }
    }
}
