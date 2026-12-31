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

    let defaultCandidates = [
        "Checkpoints/phase28_production_delta_10m",
        "Checkpoints/phase27_dialogue_consolidation",
        "Checkpoints/phase26_production_10m",
        "Checkpoints/phase25_unified_10m",
        "Checkpoints/phase25_improved_874k",
        "Checkpoints/phase24_sustained_production"
    ]
    var explicitCheckpointDir: String? = nil

    var temp: Float = 0.65
    var topK: Int = 40
    var topP: Float = 0.90
    var maxOutputBytes: Int = 160
    var seed: UInt64 = 42
    var useFixedSeed: Bool = false
    var resetEachTurn: Bool = false
    var mode: UnifiedInferenceMode = .independentCompletion
    var langMode: LanguageConditioningMode = .autoDetect
    var singlePromptExit: String? = nil

    var idx = 2
    while idx < args.count {
        let a = args[idx]
        if a == "--checkpoint-dir" {
            guard idx + 1 < args.count else {
                throw PFCLIError.invalidArgument(
                    flag: "--checkpoint-dir",
                    usage: "pfcli chat --checkpoint-dir <path>"
                )
            }
            explicitCheckpointDir = args[idx + 1]
            idx += 2
        } else if (a == "--temp" || a == "--temperature") && idx + 1 < args.count {
            temp = Float(args[idx + 1]) ?? 0.65; idx += 2
        } else if (a == "--topk" || a == "--top-k") && idx + 1 < args.count {
            topK = Int(args[idx + 1]) ?? 40; idx += 2
        } else if (a == "--topp" || a == "--top-p") && idx + 1 < args.count {
            topP = Float(args[idx + 1]) ?? 0.90; idx += 2
        } else if a == "--max-bytes" && idx + 1 < args.count {
            maxOutputBytes = Int(args[idx + 1]) ?? 160; idx += 2
        } else if a == "--seed" && idx + 1 < args.count {
            seed = UInt64(args[idx + 1]) ?? 42
            useFixedSeed = true
            idx += 2
        } else if a == "--reset-each-turn" {
            resetEachTurn = true
            idx += 1
        } else if a == "--mode" && idx + 1 < args.count {
            let mv = args[idx + 1]
            if mv == "dialogue_isolated" || mv == "qa" {
                mode = .experimentalDialogue
                resetEachTurn = true
            } else if let m = UnifiedInferenceMode(rawValue: mv) {
                mode = m
            }
            idx += 2
        } else if a == "--lang" && idx + 1 < args.count {
            let v = args[idx + 1].lowercased()
            if v == "none" || v == "unconditioned" { langMode = .unconditioned }
            else if v == "en" || v == "english" { langMode = .english }
            else if v == "tr" || v == "turkish" { langMode = .turkish }
            else { langMode = .autoDetect }
            idx += 2
        } else if a == "--prompt" && idx + 1 < args.count {
            singlePromptExit = args[idx + 1]; idx += 2
        } else {
            idx += 1
        }
    }

    let loaded: (model: PFUnifiedArchitectureModeling, resolvedPath: String, step: Int, supervisedBytes: Int)
    if let explicitDir = explicitCheckpointDir {
        loaded = try tryLoadUnifiedModelForInference(from: URL(fileURLWithPath: explicitDir))
    } else {
        var foundLoaded: (model: PFUnifiedArchitectureModeling, resolvedPath: String, step: Int, supervisedBytes: Int)? = nil
        for candidatePath in defaultCandidates where FileManager.default.fileExists(atPath: candidatePath) {
            if let attempt = try? tryLoadUnifiedModelForInference(from: URL(fileURLWithPath: candidatePath)) {
                foundLoaded = attempt
                break
            }
        }
        guard let resolved = foundLoaded else {
            throw PFCLIError.checkpointNotFound(
                context: "pfcli chat",
                checkedPaths: defaultCandidates,
                recoveryHints: [
                    "Pass a local checkpoint directory with: pfcli chat --checkpoint-dir <path>",
                    "Train a local sustained checkpoint with: pfcli train-sustained --checkpoint-dir Checkpoints/phase26_production_10m",
                    "Run a quick local training run with: pfcli train --dataset Datasets/controlled_10kb.txt",
                    "Or start the micro REPL without a pretrained checkpoint: pfcli interactive --profile micro"
                ]
            )
        }
        loaded = resolved
    }
    let model = loaded.model
    print("✓ Loaded Architecture: \(model.architectureIdentifier) (\(model.parameterCount) parameters)")
    print("✓ Checkpoint Source:   \(loaded.resolvedPath)")
    print("✓ Verified Step:       \(loaded.step) | Supervised Exposure: \(loaded.supervisedBytes) bytes")
    print("✓ Language Context:    \(langMode.rawValue)\n")

    let shutdown = PFGracefulShutdownController()
    shutdown.installSignalHandlers()

    var persistentState: [String: MLXArray]? = nil
    var turnCount = 0

    func resolveConditionedLanguage(for input: String) -> String? {
        switch langMode {
        case .unconditioned: return nil
        case .english: return "en"
        case .turkish: return "tr"
        case .autoDetect: return PFLanguageConditioningEngine.inferPromptLanguage(input)
        }
    }

    func runSingleTurn(_ rawInput: String) {
        let startState: [String: MLXArray]?
        if resetEachTurn {
            startState = nil
        } else {
            switch mode {
            case .independentCompletion, .resetAfterResponse:
                startState = nil
            case .persistentContinuation, .userInputOnly, .experimentalDialogue:
                startState = persistentState
            }
        }

        let condLang = resolveConditionedLanguage(for: rawInput)
        var promptTokens: [Int32] = []
        let stopEOS: Bool
        if mode == .experimentalDialogue {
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
                // Feed <EOS=257> into recurrent state so multi-turn dialogue state matches training!
                let (_, nst, _, _, _) = model.forwardStepOpaque(tokenID: chosen, state: curState, allowEarlyExit: false)
                curState = nst
                break
            }
            if chosen >= 256 {
                if stepIdx + 1 < maxOutputBytes {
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

        if resetEachTurn {
            persistentState = nil
        } else {
            switch mode {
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
                     generatedCount, ttfbMs, bps, mode.rawValue, condLang ?? "none", activeSeed))
    }

    if let oneShot = singlePromptExit {
        runSingleTurn(oneShot)
        return
    }

    print("""
    Interactive REPL Ready (Mode: \(mode.rawValue) | Lang: \(langMode.rawValue)).
    Commands:
      :mode <completion|persistent|dialogue|user_input_only>
      :lang <auto|en|tr|none> - Native <SYSTEM_CONTEXT> language conditioning (current: \(langMode.rawValue))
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
        print("PFRT[\(mode.rawValue):\(langMode.rawValue)]> ", terminator: "")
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
            • Mode / Lang:  \(mode.rawValue) / \(langMode.rawValue) (Turns in session: \(turnCount))
            • Sampling:     temp=\(temp), topK=\(topK), topP=\(topP), maxBytes=\(maxOutputBytes)
            • Memory:       RSS \(String(format: "%.1f MB", mem.processRSS_MB)) | MLX Active \(String(format: "%.1f MB", mem.mlxActiveMemory_MB))
            ----------------------------------------
            """)
        } else if trimmed.hasPrefix(":lang ") {
            let arg = String(trimmed.dropFirst(6)).trimmingCharacters(in: .whitespaces).lowercased()
            if arg == "none" || arg == "unconditioned" { langMode = .unconditioned }
            else if arg == "en" || arg == "english" { langMode = .english }
            else if arg == "tr" || arg == "turkish" { langMode = .turkish }
            else { langMode = .autoDetect }
            print("[Language conditioning = \(langMode.rawValue)]\n")
        } else if let arg = PFCLIREPLCommandValidator.extractArgument(from: trimmed, command: ":temp") {
            switch PFCLIREPLCommandValidator.parseTemperature(arg) {
            case .valid(let v):
                temp = v
                print("[Temperature = \(temp)]\n")
            case .invalid(let message):
                PFCLIREPLCommandValidator.reportError(message)
            }
        } else if let arg = PFCLIREPLCommandValidator.extractArgument(from: trimmed, command: ":topk") {
            switch PFCLIREPLCommandValidator.parseTopK(arg) {
            case .valid(let v):
                topK = v
                print("[Top-K = \(topK)]\n")
            case .invalid(let message):
                PFCLIREPLCommandValidator.reportError(message)
            }
        } else if let arg = PFCLIREPLCommandValidator.extractArgument(from: trimmed, command: ":topp") {
            switch PFCLIREPLCommandValidator.parseTopP(arg) {
            case .valid(let v):
                topP = v
                print("[Top-P = \(topP)]\n")
            case .invalid(let message):
                PFCLIREPLCommandValidator.reportError(message)
            }
        } else if let arg = PFCLIREPLCommandValidator.extractArgument(from: trimmed, command: ":maxbytes") {
            switch PFCLIREPLCommandValidator.parseMaxBytes(arg) {
            case .valid(let v):
                maxOutputBytes = v
                print("[Max bytes = \(maxOutputBytes)]\n")
            case .invalid(let message):
                PFCLIREPLCommandValidator.reportError(message)
            }
        } else if let arg = PFCLIREPLCommandValidator.extractArgument(from: trimmed, command: ":seed") {
            switch PFCLIREPLCommandValidator.parseSeed(arg) {
            case .valid(.auto):
                useFixedSeed = false
                print("[Seed set to auto-random]\n")
            case .valid(.fixed(let s)):
                seed = s
                useFixedSeed = true
                print("[Fixed seed = \(seed)]\n")
            case .invalid(let message):
                PFCLIREPLCommandValidator.reportError(message)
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
    do {
        return try tryLoadUnifiedModelForInference(from: dir)
    } catch {
        PFCLIErrorBoundary.fail(error)
    }
}

public func tryLoadUnifiedModelForInference(from dir: URL) throws -> (model: PFUnifiedArchitectureModeling, resolvedPath: String, step: Int, supervisedBytes: Int) {
    let fm = FileManager.default
    let candidates = [
        dir.appendingPathComponent("best_combined_validation"),
        dir.appendingPathComponent("best_factual_validation"),
        dir.appendingPathComponent("best_dialogue_validation"),
        dir.appendingPathComponent("best_validation"),
        dir.appendingPathComponent("best_general_validation"),
        dir.appendingPathComponent("latest"),
        dir.appendingPathComponent("graceful_shutdown"),
        dir
    ]

    for c in candidates {
        let mURL = c.appendingPathComponent("metadata.json")
        let wURL = c.appendingPathComponent("weights.bin")
        if fm.fileExists(atPath: mURL.path) && fm.fileExists(atPath: wURL.path),
           let mData = try? Data(contentsOf: mURL),
           let jsonMeta = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
           let archStr = jsonMeta["architecture"] as? String,
           archStr == "PFUnifiedNeuralArchitectureV3-10M-Delta" {
            let v3 = PFUnifiedNeuralArchitectureV3_10M_Delta()
            if let loaded = v3.loadCheckpointBundle(from: c) {
                return (v3, c.path, loaded.step, loaded.cumulativeBytes)
            }
        }
        if fm.fileExists(atPath: mURL.path) && fm.fileExists(atPath: wURL.path),
           let mData = try? Data(contentsOf: mURL),
           let wData = try? Data(contentsOf: wURL),
           let pDict = try? PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] {
            if let meta26 = try? JSONDecoder().decode(Phase26CheckpointMetadata.self, from: mData) {
                let model: PFUnifiedArchitectureModeling = (meta26.architecture == "PFUnifiedNeuralArchitectureV2-10M")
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
                return (model, c.path, meta26.globalStep, meta26.cumulativeSupervisedBytes)
            }
            if let json27 = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
               let arch = json27["architecture"] as? String {
                let model: PFUnifiedArchitectureModeling
                if arch == "PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental" {
                    model = PFUnifiedNeuralArchitectureV2_DeltaExperimental()
                } else if arch == "PFUnifiedNeuralArchitectureV2-10M" {
                    model = PFUnifiedNeuralArchitectureV2_10M()
                } else {
                    model = PFUnifiedNeuralArchitectureV1()
                }
                var newP = model.parameters
                for (k, arr) in pDict {
                    if let ex = newP[k], ex.size == arr.count {
                        newP[k] = MLXArray(arr).reshaped(ex.shape)
                    }
                }
                eval(Array(newP.values))
                model.parameters = newP
                let step = json27["globalStep"] as? Int ?? (json27["step"] as? Int ?? 0)
                let supB = json27["cumulativeSupervisedBytes"] as? Int ?? 0
                return (model, c.path, step, supB)
            }
            if let meta25 = try? JSONDecoder().decode(Phase25CompleteCheckpointMetadata.self, from: mData) {
                let model: PFUnifiedArchitectureModeling = (meta25.architecture == "PFUnifiedNeuralArchitectureV2-10M")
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
                return (model, c.path, meta25.step, meta25.cumulativeSupervisedBytes)
            }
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

    throw PFCLIError.checkpointNotFound(
        context: "unified checkpoint inference",
        checkedPaths: candidates.map(\.path),
        recoveryHints: [
            "Pass a valid checkpoint directory with: pfcli chat --checkpoint-dir <path>",
            "Train a local sustained checkpoint with: pfcli train-sustained --checkpoint-dir Checkpoints/phase26_production_10m",
            "Or run a quick local training run with: pfcli train --dataset Datasets/controlled_10kb.txt"
        ]
    )
}
