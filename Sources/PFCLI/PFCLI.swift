import Foundation
import ArgumentParser
import MLX
import PFCore
import PFTraining

func printBanner() {
    print("""
    ===================================================================
     PFRealTime — Real-Time Stateful Neural Engine
     Pure Swift 6 & MLX-Swift | 128-Bit Event Protocol | Tokenizer-Free
    ===================================================================
    """)
}

func configureDefaultDeviceIfNeeded() {
    #if os(Linux)
    Device.setDefault(device: .cpu)
    #endif
}

// MARK: - ExpressibleByArgument Conformances for Existing Domain Enums

extension ModelProfile: @retroactive ExpressibleByArgument {
    public init?(argument: String) {
        switch argument.lowercased() {
        case "micro", "pfrt-micro":
            self = .micro
        case "1m", "pfrt-1m":
            self = .pfrt1M
        case "10m", "pfrt-10m":
            self = .pfrt10M
        case "50m", "pfrt-50m":
            self = .pfrt50M
        case "124m", "pfrt-124m":
            self = .pfrt124M
        case "500m", "pfrt-500m":
            self = .pfrt500M
        case "1b", "pfrt-1b":
            self = .pfrt1B
        default:
            return nil
        }
    }

    public static var allValueStrings: [String] {
        ["micro", "1m", "10m", "50m", "124m", "500m", "1b"]
    }

    public var defaultValueDescription: String {
        switch self {
        case .micro: return "micro"
        case .pfrt1M: return "1m"
        case .pfrt10M: return "10m"
        case .pfrt50M: return "50m"
        case .pfrt124M: return "124m"
        case .pfrt500M: return "500m"
        case .pfrt1B: return "1b"
        }
    }
}

extension UnifiedInferenceMode: @retroactive ExpressibleByArgument {
    public init?(argument: String) {
        self.init(rawValue: argument.lowercased())
    }

    public static var allValueStrings: [String] {
        Self.allCases.map(\.rawValue)
    }

    public var defaultValueDescription: String {
        rawValue
    }
}

extension LanguageConditioningMode: @retroactive ExpressibleByArgument {
    public init?(argument: String) {
        switch argument.lowercased() {
        case "auto":
            self = .autoDetect
        case "en", "english":
            self = .english
        case "tr", "turkish":
            self = .turkish
        case "none", "unconditioned":
            self = .unconditioned
        default:
            return nil
        }
    }

    public static var allValueStrings: [String] {
        ["auto", "en", "tr", "none"]
    }

    public var defaultValueDescription: String {
        self == .unconditioned ? "none" : rawValue
    }
}

// MARK: - CLI-Specific Discrete Option Enums

public enum ChatInferenceMode: String, ExpressibleByArgument, CaseIterable, Sendable {
    case completion = "completion"
    case persistent = "persistent"
    case resetAfterResponse = "reset_after_response"
    case userInputOnly = "user_input_only"
    case dialogue = "dialogue"
    case dialogueIsolated = "dialogue_isolated"
    case qa = "qa"

    public init?(argument: String) {
        self.init(rawValue: argument.lowercased())
    }

    public var unifiedMode: UnifiedInferenceMode {
        switch self {
        case .completion:
            return .independentCompletion
        case .persistent:
            return .persistentContinuation
        case .resetAfterResponse:
            return .resetAfterResponse
        case .userInputOnly:
            return .userInputOnly
        case .dialogue, .dialogueIsolated, .qa:
            return .experimentalDialogue
        }
    }

    public var forcesResetEachTurn: Bool {
        self == .dialogueIsolated || self == .qa
    }
}

public enum SustainedModelArchitecture: String, ExpressibleByArgument, CaseIterable, Sendable {
    case v1 = "PFUnifiedNeuralArchitectureV1"
    case v2_10M = "PFUnifiedNeuralArchitectureV2-10M"
    case v3_10M_Delta = "PFUnifiedNeuralArchitectureV3-10M-Delta"

    public init?(argument: String) {
        switch argument.lowercased() {
        case "pfunifiedneuralarchitecturev1", "v1", "874k":
            self = .v1
        case "pfunifiedneuralarchitecturev2-10m", "v2-10m", "10m":
            self = .v2_10M
        case "pfunifiedneuralarchitecturev3-10m-delta", "v3-10m-delta", "delta-10m":
            self = .v3_10M_Delta
        default:
            return nil
        }
    }
}

public enum SustainedOptimizerKind: String, ExpressibleByArgument, CaseIterable, Sendable {
    case metal8Bit = "metal-8bit"
    case fp32 = "fp32"
    case fp32Uncapped = "fp32-uncapped"
    case mixedFP16 = "mixed-fp16"
    case errorFeedback8Bit = "error-feedback-8bit"

    public init?(argument: String) {
        switch argument.lowercased() {
        case "metal-8bit":
            self = .metal8Bit
        case "fp32", "adamw", "adamw-fp32", "fp32-capped20":
            self = .fp32
        case "fp32-uncapped":
            self = .fp32Uncapped
        case "mixed-fp16", "fp16":
            self = .mixedFP16
        case "error-feedback-8bit", "ef-8bit":
            self = .errorFeedback8Bit
        default:
            return nil
        }
    }
}

public enum SustainedCurriculumStage: String, ExpressibleByArgument, CaseIterable, Sendable {
    case balanced = "balanced"
    case stageA = "stage_a"
    case stageB = "stage_b"
    case stageC = "stage_c"
    case stageD = "stage_d"

    public init?(argument: String) {
        switch argument.lowercased() {
        case "balanced":
            self = .balanced
        case "stage_a", "a":
            self = .stageA
        case "stage_b", "b":
            self = .stageB
        case "stage_c", "c":
            self = .stageC
        case "stage_d", "d":
            self = .stageD
        default:
            return nil
        }
    }
}

public enum SustainedExecutionMode: String, ExpressibleByArgument, CaseIterable, Sendable {
    case metalParallel = "metal-parallel"
    case sequentialFallback = "sequential-fallback"

    public init?(argument: String) {
        switch argument.lowercased() {
        case "metal-parallel":
            self = .metalParallel
        case "sequential-fallback", "sequential":
            self = .sequentialFallback
        default:
            return nil
        }
    }

    public var useAcceleratedMetalKernels: Bool {
        self == .metalParallel
    }
}

public enum SustainedValidationMode: String, ExpressibleByArgument, CaseIterable, Sendable {
    case combined = "combined"
    case dialogue = "dialogue"
    case general = "general"

    public init?(argument: String) {
        self.init(rawValue: argument.lowercased())
    }
}

// MARK: - Root Command

@main
public struct PFCLI: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "pfcli",
        abstract: "PFRealTime — Real-Time Stateful Neural Engine (Pure Swift 6 & MLX-Swift).",
        subcommands: [
            BenchmarkCommand.self,
            OverfitCommand.self,
            TrainCommand.self,
            CompareBaselineCommand.self,
            ScalingReportCommand.self,
            AuditCommand.self,
            ExperimentsCommand.self,
            InteractiveCommand.self,
            ChatCommand.self,
            TrainSustainedCommand.self,
            EvalPhase28Command.self,
            EvalPhase26CompletionCommand.self,
            EvalPostTrainingCommand.self,
            VerifyGenerationsCommand.self,
            Phase5Command.self,
            Phase6Command.self,
            Phase7Command.self,
            Phase8Command.self,
            Phase9Command.self,
            Phase10Command.self,
            Phase11Command.self,
            Phase12Command.self,
            Phase13Command.self,
            Phase14Command.self,
            Phase15Command.self,
            Phase16Command.self,
            Phase17Command.self,
            Phase18Command.self,
            Phase19Command.self,
            Phase20Command.self,
            Phase21Command.self,
            Phase21SampleCommand.self,
            Phase22Command.self,
            Phase22SampleCommand.self,
            Phase23Command.self,
            Phase23SampleCommand.self,
            Phase24Command.self,
            Phase25Command.self,
            Phase26Command.self,
            Phase27Command.self,
            Phase28Command.self,
        ]
    )

    public init() {}
}

// MARK: - Core Subcommands

public struct BenchmarkCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "benchmark",
        abstract: "Run event codec, state update latency, and throughput benchmarks."
    )

    @Option(name: .long, help: "Model profile to benchmark (micro, 1m, 10m).")
    public var profile: ModelProfile = .micro

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runBenchmarkCommand(profile: profile)
    }
}

public struct OverfitCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "overfit",
        abstract: "Run single-batch overfitting scientific verification."
    )

    @Option(name: .long, help: "Model profile to use for single-batch overfitting (micro, 1m, 10m).")
    public var profile: ModelProfile = .micro

    @Option(name: .long, help: "Maximum number of training epochs.")
    public var epochs: Int = 150

    @Option(name: .long, help: "Target text sequence to overfit.")
    public var text: String = "PFRealTime Stateful Engine"

    public init() {}

    public func validate() throws {
        guard epochs > 0 else {
            throw ValidationError("--epochs must be greater than 0.")
        }
        guard !text.isEmpty else {
            throw ValidationError("--text must not be empty.")
        }
    }

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runOverfitCommand(profile: profile, epochs: epochs, text: text)
    }
}

public struct TrainCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "train",
        abstract: "Train PFRT-Micro on multi-domain corpus with TBPTT and validation tracking."
    )

    @Option(name: .long, help: "Path to the dataset text file.")
    public var dataset: String = "Datasets/controlled_10kb.txt"

    @Option(name: .long, help: "Number of training epochs.")
    public var epochs: Int = 5

    @Option(name: .long, help: "TBPTT chunk length in bytes.")
    public var chunk: Int = 32

    @Option(name: .long, help: "Learning rate.")
    public var lr: Float = 0.005

    public init() {}

    public func validate() throws {
        guard epochs > 0 else {
            throw ValidationError("--epochs must be greater than 0.")
        }
        guard chunk > 0 else {
            throw ValidationError("--chunk must be greater than 0.")
        }
        guard lr > 0 && lr.isFinite else {
            throw ValidationError("--lr must be a positive finite number.")
        }
    }

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runTrainCommand(datasetPath: dataset, epochs: epochs, chunk: chunk, lr: lr)
    }
}

public struct CompareBaselineCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "compare-baseline",
        abstract: "Compare PFRealTime against Byte-Level N-Gram baseline on identical unseen documents."
    )

    @Option(name: .long, help: "Path to the dataset text file.")
    public var dataset: String = "Datasets/controlled_10kb.txt"

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runCompareBaselineCommand(datasetPath: dataset)
    }
}

public struct ScalingReportCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "scaling-report",
        abstract: "Display exact parameter, memory, and FLOP scaling across all profiles."
    )

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runScalingReportCommand()
    }
}

public struct AuditCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "audit",
        abstract: "Run Phase 4.1 scientific audit and architecture verification."
    )

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runAuditCommand()
    }
}

public struct ExperimentsCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "experiments",
        abstract: "Run Phase 4 controlled scientific verification experiments."
    )

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runExperimentsCommand()
    }
}

public struct InteractiveCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "interactive",
        abstract: "Start interactive real-time REPL with persistent neural state.",
        discussion: """
        Special commands in REPL:
          :reset        - Reset persistent neural state to zero
          :rollback <n> - Rollback neural state by <n> tokens (simulate backspaces)
          :stats        - Display model parameter and state memory footprint
          :quit         - Exit REPL
        """
    )

    @Option(name: .long, help: "Model profile to load (micro, 1m, 10m, 50m, 124m, 500m, 1b).")
    public var profile: ModelProfile = .pfrt1M

    @Option(name: [.short, .long], help: "Checkpoint name under Checkpoints/ to restore.")
    public var checkpoint: String?

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runInteractiveCommand(profile: profile, checkpointName: checkpoint)
    }
}

public struct ChatCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "chat",
        abstract: "Start native interactive neural chat REPL with automatic unified architecture detection.",
        aliases: ["interactive-unified"]
    )

    @Option(name: .long, help: "Path to checkpoint directory (auto-detects latest available checkpoint if omitted).")
    public var checkpointDir: String?

    @Option(name: [.customLong("temp"), .customLong("temperature")], help: "Sampling temperature.")
    public var temperature: Float = 0.65

    @Option(name: [.customLong("topk"), .customLong("top-k")], help: "Top-K sampling cutoff.")
    public var topK: Int = 40

    @Option(name: [.customLong("topp"), .customLong("top-p")], help: "Top-P nucleus sampling threshold in (0, 1].")
    public var topP: Float = 0.90

    @Option(name: .long, help: "Maximum number of output bytes to generate per turn.")
    public var maxBytes: Int = 160

    @Option(name: .long, help: "Fixed RNG seed for deterministic sampling.")
    public var seed: UInt64?

    @Flag(name: .long, help: "Reset recurrent neural state before every turn.")
    public var resetEachTurn: Bool = false

    @Option(name: .long, help: "Inference state progression mode.")
    public var mode: ChatInferenceMode = .completion

    @Option(name: .long, help: "Native 264-symbol language conditioning mode.")
    public var lang: LanguageConditioningMode = .autoDetect

    @Option(name: .long, help: "Run a single prompt non-interactively and exit.")
    public var prompt: String?

    public init() {}

    public var resolvedUnifiedMode: UnifiedInferenceMode {
        mode.unifiedMode
    }

    public var effectiveResetEachTurn: Bool {
        resetEachTurn || mode.forcesResetEachTurn
    }

    public func validate() throws {
        guard temperature >= 0 && temperature.isFinite else {
            throw ValidationError("--temperature must be a non-negative finite number.")
        }
        guard topK > 0 else {
            throw ValidationError("--top-k must be greater than 0.")
        }
        guard topP > 0 && topP <= 1 && topP.isFinite else {
            throw ValidationError("--top-p must be in (0, 1].")
        }
        guard maxBytes > 0 else {
            throw ValidationError("--max-bytes must be greater than 0.")
        }
    }

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runUnifiedInteractiveCLI(options: self)
    }
}

public struct TrainSustainedCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "train-sustained",
        abstract: "Run extended foundation model sustained pretraining on Apple Silicon Metal GPU.",
        discussion: """
        For V2-10M, fp32 uses a normalized-step cap of 20; fp32-uncapped is diagnostic only.
        V3-10M-Delta defaults to FP32 AdamW; V1/V2 retain their existing optimizer defaults.
        V3 repository learning: --repo-qa-index <Phase 28 QA JSON> [--repo-qa-share <0..1>].
        """
    )

    @Option(name: [.customLong("model"), .customLong("architecture")], help: "Unified model architecture.")
    public var model: SustainedModelArchitecture = .v2_10M

    @Option(name: .long, help: "Directory containing the training corpus shards.")
    public var corpusDir: String = "Datasets/corpus_phase26"

    @Option(name: .long, help: "Directory for Phase 28 factual knowledge corpus.")
    public var knowledgeCorpusDir: String?

    @Option(name: .customLong("repo-qa-index"), help: "Path to Phase 28 source-linked repository QA JSON index.")
    public var repoQAIndex: String?

    @Option(name: .customLong("repo-qa-share"), help: "Share of factual QA rows allocated to repository QA (0..1).")
    public var repoQAShare: Double = 0.50

    @Option(name: .customLong("factual-qa-ratio"), help: "Mixture ratio for factual QA rows (0..1).")
    public var factualQARatio: Double?

    @Option(name: .long, help: "Mixture ratio for contextual reasoning task rows (0..1).")
    public var contextTaskRatio: Double?

    @Option(name: .long, help: "Directory for supervised dialogue corpus.")
    public var dialogueCorpusDir: String?

    @Option(name: .long, help: "Mixture ratio for dialogue rows (0..1).")
    public var dialogueRatio: Double?

    @Option(name: .long, help: "Mixture ratio for general language replay rows (0..1).")
    public var replayRatio: Double?

    @Option(name: .long, help: "Validation metric selection for dialogue consolidation.")
    public var validationMode: SustainedValidationMode = .combined

    @Flag(name: .long, help: "Freeze non-selected parameter groups during consolidation.")
    public var selectiveFreeze: Bool = false

    @Option(name: .long, help: "Anchor regularization weight during dialogue consolidation.")
    public var anchorLambda: Float = 0.01

    @Option(name: .long, help: "Target wall-clock training duration in hours.")
    public var durationHours: Double = 8.0

    @Option(name: .long, help: "Override wall-clock training duration in seconds.")
    public var durationSeconds: Double?

    @Option(name: .long, help: "Maximum number of optimizer steps to run.")
    public var maxSteps: Int = 500_000

    @Option(name: .long, help: "Optimizer backend (V3-10M-Delta defaults to fp32; V1/V2 default to metal-8bit).")
    public var optimizer: SustainedOptimizerKind?

    @Option(name: [.customLong("learning-rate"), .customLong("lr")], help: "Peak learning rate.")
    public var learningRate: Float = 2.5e-4

    @Option(name: .customLong("min-lr"), help: "Minimum cosine decay learning rate.")
    public var minLR: Float?

    @Option(name: .long, help: "Number of linear warmup steps.")
    public var warmupSteps: Int = 200

    @Option(name: .long, help: "Training batch size (defaults to architecture-specific value).")
    public var batchSize: Int?

    @Option(name: .long, help: "TBPTT chunk size in bytes.")
    public var chunkSize: Int = 256

    @Option(name: .long, help: "Run validation every N steps.")
    public var validationEverySteps: Int = 200

    @Option(name: .long, help: "Checkpoint save interval in minutes.")
    public var checkpointIntervalMins: Int = 15

    @Option(name: .long, help: "Override checkpoint save interval in steps.")
    public var checkpointEverySteps: Int?

    @Option(name: .long, help: "Output checkpoint directory.")
    public var checkpointDir: String = "Checkpoints/phase26_production_10m"

    @Option(name: [.customLong("initial-checkpoint"), .customLong("init-from")], help: "Initial checkpoint directory to load weights from.")
    public var initialCheckpoint: String?

    @Option(name: .long, help: "Checkpoint directory to migrate from across dataset versions.")
    public var migrateFrom: String?

    @Option(name: .long, help: "V1 checkpoint directory to expand knowledge-preservingly into V2-10M.")
    public var expandFrom: String?

    @Option(name: .long, help: "Phase 26 curriculum stage mixture.")
    public var curriculumStage: SustainedCurriculumStage = .balanced

    @Option(name: .long, help: "Execution backend mode.")
    public var executionMode: SustainedExecutionMode = .metalParallel

    @Option(name: .long, help: "Probability of prepending native language conditioning prefix (0..1).")
    public var langPrefixProb: Double = 0.85

    @Flag(name: .long, help: "Resume full training state from an existing checkpoint in --checkpoint-dir.")
    public var resume: Bool = false

    @Flag(name: .long, help: "Disable network corpus acquisition and use only local data.")
    public var offline: Bool = false

    public init() {}

    public func validate() throws {
        guard (0.0...1.0).contains(repoQAShare) else {
            throw ValidationError("--repo-qa-share must be between 0 and 1.")
        }
        if let ratio = factualQARatio {
            guard (0.0...1.0).contains(ratio) else {
                throw ValidationError("--factual-qa-ratio must be between 0 and 1.")
            }
        }
        if let ratio = contextTaskRatio {
            guard (0.0...1.0).contains(ratio) else {
                throw ValidationError("--context-task-ratio must be between 0 and 1.")
            }
        }
        if let ratio = dialogueRatio {
            guard (0.0...1.0).contains(ratio) else {
                throw ValidationError("--dialogue-ratio must be between 0 and 1.")
            }
        }
        if let ratio = replayRatio {
            guard (0.0...1.0).contains(ratio) else {
                throw ValidationError("--replay-ratio must be between 0 and 1.")
            }
        }
        guard (0.0...1.0).contains(langPrefixProb) else {
            throw ValidationError("--lang-prefix-prob must be between 0 and 1.")
        }
        guard anchorLambda >= 0 && anchorLambda.isFinite else {
            throw ValidationError("--anchor-lambda must be a non-negative finite number.")
        }
        guard durationHours > 0 && durationHours.isFinite else {
            throw ValidationError("--duration-hours must be greater than 0.")
        }
        if let ds = durationSeconds {
            guard ds > 0 && ds.isFinite else {
                throw ValidationError("--duration-seconds must be greater than 0.")
            }
        }
        guard maxSteps > 0 else {
            throw ValidationError("--max-steps must be greater than 0.")
        }
        guard learningRate > 0 && learningRate.isFinite else {
            throw ValidationError("--learning-rate must be a positive finite number.")
        }
        if let minLR {
            guard minLR >= 0 && minLR.isFinite else {
                throw ValidationError("--min-lr must be a non-negative finite number.")
            }
        }
        guard warmupSteps >= 0 else {
            throw ValidationError("--warmup-steps must be greater than or equal to 0.")
        }
        if let batchSize {
            guard batchSize > 0 else {
                throw ValidationError("--batch-size must be greater than 0.")
            }
        }
        guard chunkSize > 0 else {
            throw ValidationError("--chunk-size must be greater than 0.")
        }
        guard validationEverySteps > 0 else {
            throw ValidationError("--validation-every-steps must be greater than 0.")
        }
        guard checkpointIntervalMins > 0 else {
            throw ValidationError("--checkpoint-interval-mins must be greater than 0.")
        }
        if let checkpointEverySteps {
            guard checkpointEverySteps > 0 else {
                throw ValidationError("--checkpoint-every-steps must be greater than 0.")
            }
        }
    }

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runSustainedTrainingCLI(options: self)
    }
}

// MARK: - Evaluation Subcommands

public struct EvalPhase28Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "eval-phase28",
        abstract: "Run Phase 28 post-training intelligence, factual generalization, and bilingual conversational evaluation."
    )

    @Option(name: .long, help: "Path to the Phase 28 checkpoint directory.")
    public var checkpointDir: String = "Checkpoints/phase28_production_delta_10m"

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runPhase28PostTrainingEval(checkpointDir: checkpointDir)
    }
}

public struct EvalPhase26CompletionCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "eval-phase26-completion",
        abstract: "Measure held-out Phase 26 BPB using the same 256-byte window method as the sustained-training audit."
    )

    @Option(name: .long, help: "Path to the Phase 26 checkpoint directory.")
    public var checkpointDir: String

    @Option(name: .long, help: "Optional path to write JSON evaluation metrics.")
    public var outputFile: String?

    @Option(name: .long, help: "Maximum test bytes per split to evaluate.")
    public var maxTestBytes: Int = 24_576

    public init() {}

    public func validate() throws {
        guard maxTestBytes > 0 else {
            throw ValidationError("--max-test-bytes must be greater than 0.")
        }
    }

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        runPhase26CompletionEvaluation(
            checkpointDir: checkpointDir,
            outputFile: outputFile,
            maxTestBytes: maxTestBytes
        )
    }
}

public struct EvalPostTrainingCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "eval-post-training",
        abstract: "Run comprehensive Post-Training Intelligence and Language Evaluation on the production checkpoint.",
        aliases: ["evaluate-post-training"]
    )

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        _ = PostTrainingEvaluator().executePostTrainingEvaluation()
    }
}

public struct VerifyGenerationsCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "verify-generations",
        abstract: "Run standalone independent generation authenticity verification against checkpoints."
    )

    public init() {}

    public func run() throws {
        configureDefaultDeviceIfNeeded()
        VerifyGenerationsRunner().runVerification()
    }
}

// MARK: - Phase Research Runner Subcommands

public struct Phase5Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase5",
        abstract: "Run Phase 5 Multi-Timescale Memory research verification suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase5() }
}

public struct Phase6Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase6",
        abstract: "Run Phase 6 Controlled 1M Scaling and Language Acquisition verification suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase6() }
}

public struct Phase7Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase7",
        abstract: "Run Phase 7 Coherent Language Generation and Native Metal Optimization suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase7() }
}

public struct Phase8Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase8",
        abstract: "Run Phase 8 Neural Convergence and Parallel State Computation suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase8() }
}

public struct Phase9Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase9",
        abstract: "Run Phase 9 Native Apple Silicon, Adaptive Neural Architecture and Intelligent Scaling suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase9() }
}

public struct Phase10Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase10",
        abstract: "Run Phase 10 Unified Adaptive Neural Architecture, Sustained Learning and Intelligent Scaling suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase10() }
}

public struct Phase11Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase11",
        abstract: "Run Phase 11 Sustained Intelligence Acquisition, Architectural Acceleration and Model Scaling suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase11() }
}

public struct Phase12Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase12",
        abstract: "Run Phase 12 Deep Language Acquisition, Parallel Scaling and Memory-Efficient Neural Architecture suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase12() }
}

public struct Phase13Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase13",
        abstract: "Run Phase 13 Genuine Language Acquisition, 124M Parallel Scaling and Mathematical Architecture Evolution suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase13() }
}

public struct Phase14Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase14",
        abstract: "Run Phase 14 Adaptive Matrix Memory, Genuine Generalization and 500M Neural Scaling suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase14() }
}

public struct Phase15Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase15",
        abstract: "Run Phase 15 Billion-Parameter Neural Architecture, Genuine Intelligence Acquisition and Computational Evolution suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase15() }
}

public struct Phase16Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase16",
        abstract: "Run Phase 16 Sustained Foundation Model Pretraining, Computational Efficiency and Neural Architecture Evolution suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase16() }
}

public struct Phase17Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase17",
        abstract: "Run Phase 17 Neural Learning Advancement, Computational Architecture Evolution and Genuine Language Acquisition suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase17() }
}

public struct Phase18Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase18",
        abstract: "Run Phase 18 Genuine Neural Learning, Hierarchical Computation and Sustained Pretraining suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase18() }
}

public struct Phase19Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase19",
        abstract: "Run Phase 19 Sustained Neural Learning, Adaptive Computational Intelligence and Long-Duration Pretraining suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase19() }
}

public struct Phase20Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase20",
        abstract: "Run Phase 20 Advanced Neural Intelligence, Mathematical Learning & Cognitive Efficiency suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase20() }
}

public struct Phase21Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase21",
        abstract: "Run Phase 21 Unified Neural Architecture, Sustained Learning & Emergent Language Intelligence suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase21() }
}

public struct Phase21SampleCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase21-sample",
        abstract: "Run Phase 21 native checkpoint-restored natural language generation sampling battery (10 EN + 10 TR)."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase21Sampling() }
}

public struct Phase22Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase22",
        abstract: "Run Phase 22 Neural Learning Recovery, Native Metal Acceleration & Genuine Language Acquisition suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase22() }
}

public struct Phase22SampleCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase22-sample",
        abstract: "Run Phase 22 native clean-checkpoint generation sampling battery (10 EN + 10 TR)."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase22Sampling() }
}

public struct Phase23Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase23",
        abstract: "Run Phase 23 Sustained Neural Learning, Linguistic Emergence & Knowledge Acquisition suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase23() }
}

public struct Phase23SampleCommand: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase23-sample",
        abstract: "Run Phase 23 native checkpoint linguistic emergence sampling battery (10 EN + 10 TR)."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase23Sampling() }
}

public struct Phase24Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase24",
        abstract: "Run Phase 24 Production Neural Pretraining, Linguistic Generalization & Learning Efficiency suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase24() }
}

public struct Phase25Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase25",
        abstract: "Run Phase 25 Genuine Language Acquisition, Balanced Neural Learning, Knowledge Retention & 10M Unified Scaling suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase25Suite() }
}

public struct Phase26Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase26",
        abstract: "Run Phase 26 Large-Scale Knowledge Acquisition, Native Parallel Learning & Genuine Language Intelligence suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase26Suite() }
}

public struct Phase27Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase27",
        abstract: "Run Phase 27 Semantic Conditioning, Relational Neural Memory, Supervised Dialogue Learning & Contextual Intelligence suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase27Suite() }
}

public struct Phase28Command: ParsableCommand {
    public static let configuration = CommandConfiguration(
        commandName: "phase28",
        abstract: "Run Phase 28 Delta-Rule Unified Intelligence, Factual Knowledge Acquisition & Semantic Generalization suite."
    )
    public init() {}
    public func run() throws { configureDefaultDeviceIfNeeded(); runPhase28Suite() }
}
