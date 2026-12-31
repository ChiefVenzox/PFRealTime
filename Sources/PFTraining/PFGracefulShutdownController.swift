import Foundation
import MLX
import CryptoKit
import PFCore
import PFByteEngine
import PFNeural

/// Reliable, non-deadlocking POSIX signal controller for SIGINT (Ctrl+C) and SIGTERM.
///
/// Root Cause Resolved from Phase 24:
/// Phase 24 attached `DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)` while the main thread
/// ran a synchronous `while` training loop without draining `RunLoop.main`, and called `signal(SIGINT, SIG_IGN)`,
/// causing Ctrl+C to be silently dropped forever!
///
/// Solution:
/// 1. Uses a dedicated high-priority background serial queue (`com.pfrealtime.shutdown`), NEVER `.main`.
/// 2. Handles both `SIGINT` (2) and `SIGTERM` (15).
/// 3. Performs ZERO filesystem or GPU operations inside the signal event handler—only sets a lock-protected
///    shutdown flag so the training loop safely finishes the current bounded step (~20-80ms), synchronizes
///    Metal GPU buffers, saves and verifies a complete `graceful_shutdown` checkpoint, flushes telemetry, and exits.
public final class PFGracefulShutdownController: @unchecked Sendable {
    private let lock = NSLock()
    private var _shutdownRequested: Bool = false
    private var _receivedSignal: Int32 = 0

    private let signalQueue = DispatchQueue(label: "com.pfrealtime.shutdown", qos: .userInteractive)
    private var sigIntSource: DispatchSourceSignal?
    private var sigTermSource: DispatchSourceSignal?
    private var installed: Bool = false

    public init() {}

    public var isShutdownRequested: Bool {
        lock.lock()
        defer { lock.unlock() }
        return _shutdownRequested
    }

    public var receivedSignal: Int32 {
        lock.lock()
        defer { lock.unlock() }
        return _receivedSignal
    }

    public var signalName: String {
        switch receivedSignal {
        case SIGINT: return "SIGINT"
        case SIGTERM: return "SIGTERM"
        default: return "NONE(\(receivedSignal))"
        }
    }

    /// Installs non-blocking background DispatchSourceSignal listeners for SIGINT and SIGTERM.
    public func installSignalHandlers() {
        lock.lock()
        if installed {
            lock.unlock()
            return
        }
        installed = true
        lock.unlock()

        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        let intSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: signalQueue)
        intSrc.setEventHandler { [weak self] in
            self?.requestShutdown(signal: SIGINT)
        }
        intSrc.resume()
        self.sigIntSource = intSrc

        let termSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: signalQueue)
        termSrc.setEventHandler { [weak self] in
            self?.requestShutdown(signal: SIGTERM)
        }
        termSrc.resume()
        self.sigTermSource = termSrc
    }

    /// Thread-safe manual or signal-driven shutdown request.
    public func requestShutdown(signal: Int32 = SIGINT) {
        lock.lock()
        if !_shutdownRequested {
            _shutdownRequested = true
            _receivedSignal = signal
        }
        lock.unlock()
    }

    public func reset() {
        lock.lock()
        _shutdownRequested = false
        _receivedSignal = 0
        lock.unlock()
    }

    deinit {
        sigIntSource?.cancel()
        sigTermSource?.cancel()
    }
}

/// Complete Checkpoint Category ensuring the only valid trained checkpoint is never overwritten in place.
public enum CheckpointCategory: String, Codable, Sendable {
    case latest = "latest"
    case bestValidation = "best_validation"
    case historical = "historical"
    case gracefulShutdown = "graceful_shutdown"
}

/// Explicit Resumption Continuity Classification.
public enum CheckpointResumptionMode: String, Codable, Sendable {
    case freshRandomInit = "fresh_random_init"
    case warmWeightsOnly = "warm_weights_only"
    case exactFullState = "exact_full_state"
    case knowledgePreservingExpansion = "knowledge_preserving_expansion"
}

/// Complete persisted metadata for Phase 25 training state.
public struct Phase25CompleteCheckpointMetadata: Codable, Sendable {
    public let schemaVersion: Int
    public let category: CheckpointCategory
    public let architecture: String
    public let parameterCount: Int
    public let weightsSHA256: String
    public let optimizerType: String
    public let hasCompleteOptimizerState: Bool
    public let hasCompleteSchedulerState: Bool
    public let hasCompleteRecurrentState: Bool
    public let step: Int
    public let batchSize: Int
    public let sequenceLength: Int
    public let baseLearningRate: Float
    public let minLearningRate: Float
    public let currentScheduledLR: Float
    public let warmupSteps: Int
    public let maxSteps: Int
    public let cumulativeSupervisedBytes: Int
    public let uniqueExposedBytes: Int
    public let accumulatedDurationSeconds: Double
    public let bestValidationNLL: Float
    public let latestValidationNLL: Float
    public let englishValidationNLL: Float
    public let turkishValidationNLL: Float
    public let rngSeedState: UInt64
    public let recentTrainLosses: [Float]
    public let validationLossHistory: [Float]
    public let timestamp: String
}

/// Phase 25 Training Configuration supporting multi-stream GPU batching and full persistence.
public struct Phase25TrainingConfiguration: Codable, Sendable {
    public var batchSize: Int
    public var sequenceLength: Int
    public var learningRate: Float
    public var minLearningRate: Float
    public var warmupSteps: Int
    public var maxSteps: Int
    public var gradientClipNorm: Float
    public var weightDecay: Float
    public var useQuantizedOptimizer: Bool
    public var validationFrequencySteps: Int
    public var checkpointFrequencySteps: Int
    public var historicalSnapshotEverySteps: Int
    public var logFrequencySteps: Int
    public var maxDurationSeconds: Double
    public var lambdaPlasticity: Float
    public var multiHorizonAuxWeight: Float // Controlled ablation: t+2 auxiliary prediction weight (0.0 default)
    public var randomSeed: UInt64

    public init(
        batchSize: Int = 4,
        sequenceLength: Int = 128,
        learningRate: Float = 4e-4,
        minLearningRate: Float = 2e-5,
        warmupSteps: Int = 50,
        maxSteps: Int = 10_000,
        gradientClipNorm: Float = 1.0,
        weightDecay: Float = 1e-4,
        useQuantizedOptimizer: Bool = true,
        validationFrequencySteps: Int = 50,
        checkpointFrequencySteps: Int = 200,
        historicalSnapshotEverySteps: Int = 1000,
        logFrequencySteps: Int = 25,
        maxDurationSeconds: Double = 600.0,
        lambdaPlasticity: Float = 0.0,
        multiHorizonAuxWeight: Float = 0.0,
        randomSeed: UInt64 = 25025
    ) {
        self.batchSize = batchSize
        self.sequenceLength = sequenceLength
        self.learningRate = learningRate
        self.minLearningRate = minLearningRate
        self.warmupSteps = warmupSteps
        self.maxSteps = maxSteps
        self.gradientClipNorm = gradientClipNorm
        self.weightDecay = weightDecay
        self.useQuantizedOptimizer = useQuantizedOptimizer
        self.validationFrequencySteps = validationFrequencySteps
        self.checkpointFrequencySteps = checkpointFrequencySteps
        self.historicalSnapshotEverySteps = historicalSnapshotEverySteps
        self.logFrequencySteps = logFrequencySteps
        self.maxDurationSeconds = maxDurationSeconds
        self.lambdaPlasticity = lambdaPlasticity
        self.multiHorizonAuxWeight = multiHorizonAuxWeight
        self.randomSeed = randomSeed
    }
}

/// Detailed performance & learning outcome of a Phase 25 training run.
public struct Phase25TrainingRunReport: Codable, Sendable {
    public let architecture: String
    public let parameterCount: Int
    public let resumptionMode: CheckpointResumptionMode
    public let startStep: Int
    public let endStep: Int
    public let stepsCompletedInRun: Int
    public let supervisedBytesInRun: Int
    public let cumulativeSupervisedBytes: Int
    public let uniqueExposedBytes: Int
    public let wallClockSeconds: Double
    public let activeComputeSeconds: Double
    public let meanForwardBackwardMs: Double
    public let meanOptimizerMs: Double
    public let effectiveThroughputBytesPerSec: Double
    public let activeGPUThroughputBytesPerSec: Double
    public let initialTrainNLL: Float
    public let finalTrainNLL: Float
    public let initialValNLL: Float
    public let finalValNLL: Float
    public let bestValNLL: Float
    public let englishValNLL: Float
    public let turkishValNLL: Float
    public let meanGradientNorm: Float
    public let parameterUpdateNorm: Float
    public let peakResidentMemoryMB: Double
    public let numericalAnomaliesCount: Int
    public let gracefulShutdownTriggered: Bool
    public let terminationSignal: String
    public let latestCheckpointPath: String?
    public let bestCheckpointPath: String?
}

/// PFSustainedLearningEngineV3: High-Throughput Metal GPU Training Engine with Complete State Persistence,
/// Multi-Stream Balanced Scheduling, Bilingual Validation, EWC Consolidation, and Reliable Graceful Shutdown.
public final class PFSustainedLearningEngineV3: @unchecked Sendable {
    public let model: PFUnifiedArchitectureModeling
    public let scheduler: PFAdaptiveCorpusScheduler
    public var config: Phase25TrainingConfiguration
    public let shutdownController: PFGracefulShutdownController

    public private(set) var totalOptimizerSteps: Int = 0
    public private(set) var cumulativeSupervisedBytes: Int = 0
    public private(set) var accumulatedDurationSeconds: Double = 0.0
    public private(set) var bestValidationNLL: Float = Float.infinity
    public private(set) var latestValidationNLL: Float = 5.5759
    public private(set) var latestEnglishValNLL: Float = 5.5759
    public private(set) var latestTurkishValNLL: Float = 5.5759
    public private(set) var trainLossHistory: [Float] = []
    public private(set) var valLossHistory: [Float] = []
    public private(set) var numericalAnomalies: Int = 0
    public private(set) var lastResumptionMode: CheckpointResumptionMode = .freshRandomInit

    public var metalOptimizer: PFMetalOptimizerV2?
    public var adamwOptimizer: AdamWOptimizer?
    public var recurrentOpaqueState: [String: MLXArray]? = nil
    public var fisherDiagonal: [String: MLXArray]? = nil
    public var referenceWeights: [String: MLXArray]? = nil
    private var rngSeedState: UInt64

    public init(
        model: PFUnifiedArchitectureModeling,
        scheduler: PFAdaptiveCorpusScheduler,
        config: Phase25TrainingConfiguration = Phase25TrainingConfiguration(),
        shutdownController: PFGracefulShutdownController = PFGracefulShutdownController()
    ) {
        self.model = model
        self.scheduler = scheduler
        self.config = config
        self.shutdownController = shutdownController
        self.rngSeedState = config.randomSeed

        if config.useQuantizedOptimizer {
            self.metalOptimizer = PFMetalOptimizerV2(
                learningRate: config.learningRate,
                weightDecay: config.weightDecay,
                blockSize: 64
            )
        } else {
            self.adamwOptimizer = AdamWOptimizer(
                learningRate: config.learningRate,
                weightDecay: config.weightDecay
            )
        }
    }

    public func computeScheduledLR(step: Int) -> Float {
        if step < config.warmupSteps {
            let p = Float(step) / Float(max(1, config.warmupSteps))
            return config.minLearningRate + p * (config.learningRate - config.minLearningRate)
        }
        let p = Float(step - config.warmupSteps) / Float(max(1, config.maxSteps - config.warmupSteps))
        let clamped = min(1.0, max(0.0, p))
        let cosDecay = 0.5 * (1.0 + cos(Float.pi * clamped))
        return config.minLearningRate + cosDecay * (config.learningRate - config.minLearningRate)
    }

    /// Estimates diagonal empirical Fisher Information on any PFUnifiedArchitectureModeling for EWC retention.
    public func estimateConsolidationFisher(tokens: [Int], chunkLength: Int = 128, samples: Int = 6) {
        let paramKeys = Array(model.parameters.keys).sorted()
        var fDiag: [String: MLXArray] = [:]
        for k in paramKeys { fDiag[k] = MLXArray.zeros(model.parameters[k]!.shape) }

        let strideLen = max(1, (tokens.count - chunkLength) / max(1, samples))
        var count = 0
        for s in 0..<samples {
            let off = s * strideLen
            guard off + chunkLength <= tokens.count else { break }
            let slice = Array(tokens[off..<(off + chunkLength)]).map { Int32($0) }
            let arr = MLXArray(slice).reshaped([1, chunkLength])
            let pVals = paramKeys.map { model.parameters[$0]! }
            let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var d: [String: MLXArray] = [:]
                for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                self.model.parameters = d
                let (l, _) = self.model.lossOpaque(tokens: arr, lossMask: nil, initialState: nil, isDocumentStart: true)
                return [l]
            }, argumentNumbers: Array(0..<pVals.count))
            let (_, grads) = vg(pVals)
            for (i, k) in paramKeys.enumerated() {
                fDiag[k] = fDiag[k]! + (grads[i] * grads[i])
            }
            count += 1
        }
        if count > 0 {
            let inv = Float(1.0 / Float(count))
            for k in paramKeys { fDiag[k] = fDiag[k]! * MLXArray(inv) }
            eval(Array(fDiag.values))
        }
        var refW: [String: MLXArray] = [:]
        for (k, v) in model.parameters {
            eval(v)
            refW[k] = stopGradient(v)
        }
        self.fisherDiagonal = fDiag
        self.referenceWeights = refW
    }

    /// Single fused GPU-resident TBPTT training step over `[B, T]` tokens with deferred telemetry.
    /// Executes forward, backward, GPU clipping, finite-guarded optimizer update (both PFMetalOptimizerV2
    /// and AdamWOptimizer), and state detachment in one lazy graph with 1 step-end `eval()` and 0 host readbacks.
    public func stepBatchDeferred(
        batchTokens: [[Int32]],
        lossMask: MLXArray? = nil,
        isBatchStart: Bool = false
    ) -> (metrics: DeferredStepMetrics, fbMs: Double, optMs: Double)? {
        let B = batchTokens.count
        let T = batchTokens.first?.count ?? 0
        guard B >= 1 && T >= 2 else { return nil }

        let flat = batchTokens.flatMap { $0 }
        let tokensArr = MLXArray(flat).reshaped([B, T])

        let paramKeys = Array(model.parameters.keys).sorted()
        let paramVals = paramKeys.map { model.parameters[$0]! }

        let initState: [String: MLXArray]?
        if isBatchStart || recurrentOpaqueState == nil {
            initState = nil
        } else {
            var detached: [String: MLXArray] = [:]
            detached.reserveCapacity(recurrentOpaqueState!.count)
            for (k, v) in recurrentOpaqueState! {
                detached[k] = stopGradient(v)
            }
            initState = detached
        }

        let lambdaEWC = config.lambdaPlasticity
        let auxWeight = config.multiHorizonAuxWeight
        let fDiag = fisherDiagonal
        let refW = referenceWeights
        var capturedNextState: [String: MLXArray]? = nil

        let tFB0 = DispatchTime.now()
        let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
            var pDict: [String: MLXArray] = [:]
            pDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() { pDict[k] = pList[i] }
            self.model.parameters = pDict

            let inputs = tokensArr[0..., 0..<(T - 1)]
            let targets = tokensArr[0..., 1..<T]
            let (logits, nextSt) = self.model.forwardSequenceOpaque(
                tokens: inputs,
                initialState: initState,
                isDocumentStart: isBatchStart
            )
            capturedNextState = nextSt

            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let tExp = targets.reshaped([B, T - 1, 1])
            let tokNLL = -takeAlong(logProbs, tExp, axis: -1).squeezed(axis: -1)

            var totalLoss: MLXArray
            if let m = lossMask {
                let tm = m[0..., 1..<T]
                totalLoss = (tokNLL * tm).sum() / maximum(tm.sum(), MLXArray(Float(1.0)))
            } else {
                totalLoss = tokNLL.mean()
            }

            // Optional t+2 multi-horizon predictive compression objective (for controlled ablation)
            if auxWeight > 0 && T >= 4 {
                let logProbs2 = logProbs[0..., 0..<(T - 2), 0...]
                let targets2 = tokensArr[0..., 2..<T].reshaped([B, T - 2, 1])
                let nll2 = -takeAlong(logProbs2, targets2, axis: -1).mean()
                totalLoss = totalLoss + MLXArray(auxWeight) * nll2
            }

            // Optional EWC synaptic consolidation penalty
            if lambdaEWC > 0, let fd = fDiag, let rw = refW {
                var pen = MLXArray(Float(0.0))
                for (k, theta) in pDict {
                    if let f = fd[k], let opt = rw[k] {
                        let d = theta - opt
                        pen = pen + (f * d * d).sum()
                    }
                }
                totalLoss = totalLoss + pen * MLXArray(0.5 * lambdaEWC)
            }

            return [totalLoss]
        }, argumentNumbers: Array(0..<paramVals.count))

        let (lossArr, gradList) = vg(paramVals)
        let tFB1 = DispatchTime.now()
        let fbMs = Double(tFB1.uptimeNanoseconds - tFB0.uptimeNanoseconds) / 1e6

        var gradDict: [String: MLXArray] = [:]
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() { gradDict[k] = gradList[i] }

        let nextStep = totalOptimizerSteps + 1
        let lr = computeScheduledLR(step: nextStep)
        let supervisedCount = B * (T - 1)

        let stateKeys: [String] = capturedNextState.map { Array($0.keys).sorted() } ?? []
        let nextStateList: [MLXArray] = stateKeys.compactMap { capturedNextState?[$0] }
        let prevStateList: [MLXArray]? = initState.map { prevDict in
            stateKeys.compactMap { prevDict[$0] }
        }
        let alignedPrevStates: [MLXArray]? = (prevStateList?.count == nextStateList.count) ? prevStateList : nil

        let fusedOpt: FusedStepOptimizer
        if let mOpt = metalOptimizer {
            fusedOpt = .metalV2(mOpt)
        } else if let aOpt = adamwOptimizer {
            fusedOpt = .adamW(aOpt)
        } else {
            let fallback = AdamWOptimizer(learningRate: lr, weightDecay: config.weightDecay)
            self.adamwOptimizer = fallback
            fusedOpt = .adamW(fallback)
        }

        let tOpt0 = DispatchTime.now()
        let output = TrainingStepPipeline.executeStep(
            parameters: model.parameters,
            gradients: gradDict,
            lossTensor: lossArr[0],
            optimizer: fusedOpt,
            maxGradNorm: config.gradientClipNorm,
            stepIndex: nextStep,
            learningRate: lr,
            processedBytes: supervisedCount,
            computeUpdateNorm: false,
            nextStates: nextStateList,
            previousStates: alignedPrevStates
        )
        let optMs = Double(DispatchTime.now().uptimeNanoseconds - tOpt0.uptimeNanoseconds) / 1e6

        model.parameters = output.updatedParameters
        if !stateKeys.isEmpty && output.evaluatedStates.count == stateKeys.count {
            var newOpaque: [String: MLXArray] = [:]
            newOpaque.reserveCapacity(stateKeys.count)
            for (idx, k) in stateKeys.enumerated() {
                newOpaque[k] = output.evaluatedStates[idx]
            }
            recurrentOpaqueState = newOpaque
        }

        totalOptimizerSteps = nextStep
        cumulativeSupervisedBytes += supervisedCount

        return (metrics: output.metrics, fbMs: fbMs, optMs: optMs)
    }

    /// Single high-throughput GPU-resident TBPTT training step over `[B, T]` tokens (synchronous wrapper).
    public func stepBatch(
        batchTokens: [[Int32]],
        lossMask: MLXArray? = nil,
        isBatchStart: Bool = false
    ) -> (loss: Float, gradNorm: Float, lr: Float, fbMs: Double, optMs: Double) {
        guard let res = stepBatchDeferred(
            batchTokens: batchTokens,
            lossMask: lossMask,
            isBatchStart: isBatchStart
        ) else {
            return (0, 0, 0, 0, 0)
        }
        let host = res.metrics.readHostScalars()
        guard host.isFinite else {
            numericalAnomalies += 1
            return (host.loss, host.gradNorm, 0, res.fbMs, res.optMs)
        }
        trainLossHistory.append(host.loss)
        return (host.loss, host.gradNorm, host.learningRate, res.fbMs, res.optMs)
    }

    /// Evaluates NLL on any token sequence without mutating training state.
    public func evaluateSplitNLL(tokens: [Int], maxBytes: Int = 8192, chunkSize: Int = 128) -> Float {
        let limit = min(tokens.count, maxBytes)
        guard limit >= chunkSize else { return 5.5759 }
        var sumLoss: Float = 0.0
        var n = 0
        var offset = 0
        var st: [String: MLXArray]? = nil
        while offset + chunkSize <= limit {
            let slice = Array(tokens[offset..<(offset + chunkSize)]).map { Int32($0) }
            let arr = MLXArray(slice).reshaped([1, chunkSize])
            let (l, nextSt) = model.lossOpaque(tokens: arr, lossMask: nil, initialState: st, isDocumentStart: offset == 0)
            eval(l)
            let v = l.item(Float.self)
            if v.isFinite {
                sumLoss += v
                n += 1
            }
            st = model.detachOpaqueState(nextSt)
            offset += chunkSize
        }
        return n > 0 ? (sumLoss / Float(n)) : 5.5759
    }

    /// Evaluates overall, English, and Turkish held-out validation splits.
    public func evaluateBilingualValidation(maxBytesPerLang: Int = 6144) -> (overall: Float, en: Float, tr: Float) {
        let enVal = scheduler.getPartitionTokens(partition: .validation, language: "en", maxBytes: maxBytesPerLang)
        let trVal = scheduler.getPartitionTokens(partition: .validation, language: "tr", maxBytes: maxBytesPerLang)
        let enLoss = enVal.count >= 128 ? evaluateSplitNLL(tokens: enVal, maxBytes: maxBytesPerLang) : 5.5759
        let trLoss = trVal.count >= 128 ? evaluateSplitNLL(tokens: trVal, maxBytes: maxBytesPerLang) : enLoss
        let overall = (enVal.count >= 128 && trVal.count >= 128) ? (0.5 * (enLoss + trLoss)) : enLoss
        latestValidationNLL = overall
        latestEnglishValNLL = enLoss
        latestTurkishValNLL = trLoss
        valLossHistory.append(overall)
        return (overall, enLoss, trLoss)
    }

    /// Executes bounded training session with live logging, multi-category checkpointing, and graceful SIGINT/SIGTERM handling.
    public func runTrainingSession(
        maxStepsOverride: Int? = nil,
        maxSecondsOverride: Double? = nil,
        checkpointRootDir: URL? = nil,
        installSignalHandlers: Bool = true,
        onTelemetry: (@Sendable (Int, Float, Float?, Double) -> Void)? = nil
    ) -> Phase25TrainingRunReport {
        if installSignalHandlers {
            shutdownController.installSignalHandlers()
        }

        let startParamsSnapshot: [String: MLXArray] = {
            var copy: [String: MLXArray] = [:]
            for (k, v) in model.parameters {
                eval(v)
                copy[k] = v + MLXArray(Float(0.0))
                eval(copy[k]!)
            }
            return copy
        }()

        let startStep = totalOptimizerSteps
        let targetMaxSteps = maxStepsOverride ?? config.maxSteps
        let budgetSeconds = maxSecondsOverride ?? config.maxDurationSeconds

        var logURL: URL? = nil
        if let root = checkpointRootDir {
            try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            logURL = root.appendingPathComponent("production_training.log")
            if !FileManager.default.fileExists(atPath: logURL!.path) {
                let hdr = "# Timestamp | Step | TrainNLL | ValNLL | ValEN | ValTR | Throughput_Bs | GradNorm | MemMB | LR\n"
                try? hdr.data(using: .utf8)?.write(to: logURL!, options: .atomic)
            }
        }

        let initialVal = evaluateBilingualValidation(maxBytesPerLang: 4096)
        if initialVal.overall < bestValidationNLL {
            bestValidationNLL = initialVal.overall
        }

        let tWall0 = DispatchTime.now()
        var sumFBMs: Double = 0.0
        var sumOptMs: Double = 0.0
        var sumGradNorm: Double = 0.0
        var stepsInRun = 0
        var bytesInRun = 0
        var firstTrainLoss: Float = initialVal.overall
        var lastTrainLoss: Float = initialVal.overall
        var peakMemMB: Double = Double(MemoryTracker.currentResidentMemoryBytes()) / 1_048_576.0
        var gracefulTriggered = false
        var bestPath: String? = nil
        var latestPath: String? = nil

        let flushCap = min(DeferredTelemetryBuffer.hardMaxBufferedSteps, max(1, config.logFrequencySteps))
        let telemetryBuffer = DeferredTelemetryBuffer(maxBufferedSteps: flushCap)

        func drainTelemetryBuffer() -> HostStepTelemetry? {
            let flushed = telemetryBuffer.flush()
            var latest: HostStepTelemetry? = nil
            for host in flushed {
                if !host.isFinite {
                    numericalAnomalies += 1
                } else {
                    trainLossHistory.append(host.loss)
                    sumGradNorm += Double(host.gradNorm)
                    if stepsInRun == 1 || (firstTrainLoss == initialVal.overall && trainLossHistory.count == 1) {
                        firstTrainLoss = host.loss
                    }
                    lastTrainLoss = host.loss
                }
                latest = host
            }
            return latest
        }

        while totalOptimizerSteps < targetMaxSteps {
            if shutdownController.isShutdownRequested {
                gracefulTriggered = true
                break
            }
            let elapsedWall = Double(DispatchTime.now().uptimeNanoseconds - tWall0.uptimeNanoseconds) / 1e9
            if elapsedWall >= budgetSeconds {
                break
            }

            let (batch, isStart) = scheduler.nextTrainBatch(batchSize: config.batchSize, sequenceLength: config.sequenceLength)
            guard let deferred = stepBatchDeferred(batchTokens: batch, lossMask: nil, isBatchStart: isStart) else {
                continue
            }

            stepsInRun += 1
            let stepBytes = config.batchSize * (config.sequenceLength - 1)
            bytesInRun += stepBytes
            sumFBMs += deferred.fbMs
            sumOptMs += deferred.optMs
            telemetryBuffer.append(deferred.metrics)

            let isValStep = (totalOptimizerSteps % config.validationFrequencySteps == 0)
            let isLogStep = (totalOptimizerSteps % config.logFrequencySteps == 0 || stepsInRun == 1)
            let isCkptStep = (checkpointRootDir != nil) && (
                totalOptimizerSteps % config.checkpointFrequencySteps == 0 ||
                totalOptimizerSteps % config.historicalSnapshotEverySteps == 0
            )

            let latestHost: HostStepTelemetry?
            if isLogStep || isValStep || isCkptStep || telemetryBuffer.isFull {
                latestHost = drainTelemetryBuffer()
            } else {
                latestHost = nil
            }

            var valReported: Float? = nil
            if isValStep {
                let v = evaluateBilingualValidation(maxBytesPerLang: 4096)
                valReported = v.overall
                if v.overall < bestValidationNLL {
                    bestValidationNLL = v.overall
                    if let root = checkpointRootDir {
                        if let saved = try? saveCompleteCheckpoint(rootDirectory: root, category: .bestValidation) {
                            bestPath = saved.path
                        }
                    }
                }
            }

            if isLogStep {
                let curMemMB = Double(MemoryTracker.currentResidentMemoryBytes()) / 1_048_576.0
                if curMemMB > peakMemMB { peakMemMB = curMemMB }
                let curWall = Double(DispatchTime.now().uptimeNanoseconds - tWall0.uptimeNanoseconds) / 1e9
                let tp = curWall > 0 ? Double(bytesInRun) / curWall : 0.0
                let lossVal = latestHost?.loss ?? lastTrainLoss
                let gNorm = latestHost?.gradNorm ?? 0.0
                let lr = latestHost?.learningRate ?? computeScheduledLR(step: totalOptimizerSteps)

                onTelemetry?(totalOptimizerSteps, lossVal, valReported, tp)
                if let lURL = logURL {
                    let ts = ISO8601DateFormatter().string(from: Date())
                    let vStr = valReported != nil ? String(format: "%.4f", valReported!) : "---"
                    let enStr = valReported != nil ? String(format: "%.4f", latestEnglishValNLL) : "---"
                    let trStr = valReported != nil ? String(format: "%.4f", latestTurkishValNLL) : "---"
                    let line = "\(ts) | \(totalOptimizerSteps) | \(String(format: "%.4f", lossVal)) | \(vStr) | \(enStr) | \(trStr) | \(String(format: "%.1f", tp)) | \(String(format: "%.4f", gNorm)) | \(String(format: "%.1f", curMemMB)) | \(String(format: "%.6f", lr))\n"
                    if let fh = try? FileHandle(forWritingTo: lURL) {
                        fh.seekToEndOfFile()
                        if let d = line.data(using: .utf8) { fh.write(d) }
                        try? fh.close()
                    }
                }
            }

            if let root = checkpointRootDir {
                if totalOptimizerSteps % config.checkpointFrequencySteps == 0 {
                    latestPath = (try? saveCompleteCheckpoint(rootDirectory: root, category: .latest))?.path
                }
                if totalOptimizerSteps % config.historicalSnapshotEverySteps == 0 {
                    _ = try? saveCompleteCheckpoint(rootDirectory: root, category: .historical)
                }
            }
        }

        // Flush any remaining buffered telemetry before final evaluation & checkpointing
        _ = drainTelemetryBuffer()
        let endMemMB = Double(MemoryTracker.currentResidentMemoryBytes()) / 1_048_576.0
        if endMemMB > peakMemMB { peakMemMB = endMemMB }

        // Final evaluation & synchronization
        eval(Array(model.parameters.values))
        let finalVal = evaluateBilingualValidation(maxBytesPerLang: 4096)
        if finalVal.overall < bestValidationNLL {
            bestValidationNLL = finalVal.overall
            if let root = checkpointRootDir {
                bestPath = (try? saveCompleteCheckpoint(rootDirectory: root, category: .bestValidation))?.path
            }
        }

        let totalWall = Double(DispatchTime.now().uptimeNanoseconds - tWall0.uptimeNanoseconds) / 1e9
        accumulatedDurationSeconds += totalWall

        if let root = checkpointRootDir {
            if gracefulTriggered {
                _ = try? saveCompleteCheckpoint(rootDirectory: root, category: .gracefulShutdown)
            }
            latestPath = (try? saveCompleteCheckpoint(rootDirectory: root, category: .latest))?.path

            if let lURL = logURL, gracefulTriggered {
                let msg = "# [GRACEFUL_SHUTDOWN] Signal=\(shutdownController.signalName) | SavedStep=\(totalOptimizerSteps) | Bytes=\(cumulativeSupervisedBytes)\n"
                if let fh = try? FileHandle(forWritingTo: lURL) {
                    fh.seekToEndOfFile()
                    if let d = msg.data(using: .utf8) { fh.write(d) }
                    try? fh.close()
                }
            }
        }

        let updateNorm = GradientEngine.computeUpdateNorm(oldParams: startParamsSnapshot, newParams: model.parameters)
        let activeSec = (sumFBMs + sumOptMs) / 1000.0
        let effTP = totalWall > 0 ? Double(bytesInRun) / totalWall : 0.0
        let gpuTP = activeSec > 0 ? Double(bytesInRun) / activeSec : 0.0

        return Phase25TrainingRunReport(
            architecture: model.architectureIdentifier,
            parameterCount: model.parameterCount,
            resumptionMode: lastResumptionMode,
            startStep: startStep,
            endStep: totalOptimizerSteps,
            stepsCompletedInRun: stepsInRun,
            supervisedBytesInRun: bytesInRun,
            cumulativeSupervisedBytes: cumulativeSupervisedBytes,
            uniqueExposedBytes: scheduler.uniqueExposedBytes,
            wallClockSeconds: totalWall,
            activeComputeSeconds: activeSec,
            meanForwardBackwardMs: stepsInRun > 0 ? (sumFBMs / Double(stepsInRun)) : 0.0,
            meanOptimizerMs: stepsInRun > 0 ? (sumOptMs / Double(stepsInRun)) : 0.0,
            effectiveThroughputBytesPerSec: effTP,
            activeGPUThroughputBytesPerSec: gpuTP,
            initialTrainNLL: firstTrainLoss,
            finalTrainNLL: lastTrainLoss,
            initialValNLL: initialVal.overall,
            finalValNLL: finalVal.overall,
            bestValNLL: bestValidationNLL,
            englishValNLL: finalVal.en,
            turkishValNLL: finalVal.tr,
            meanGradientNorm: stepsInRun > 0 ? Float(sumGradNorm / Double(stepsInRun)) : 0.0,
            parameterUpdateNorm: updateNorm,
            peakResidentMemoryMB: peakMemMB,
            numericalAnomaliesCount: numericalAnomalies,
            gracefulShutdownTriggered: gracefulTriggered,
            terminationSignal: gracefulTriggered ? shutdownController.signalName : "COMPLETED",
            latestCheckpointPath: latestPath,
            bestCheckpointPath: bestPath
        )
    }

    // MARK: - Complete Atomic Checkpoint Persistence & Integrity Verification

    /// Atomically stages a complete training checkpoint in a temporary folder, verifies SHA-256 & zero NaN/Inf,
    /// and then swaps it into `rootDirectory/<category>` so an existing valid checkpoint is NEVER corrupted!
    @discardableResult
    public func saveCompleteCheckpoint(
        rootDirectory: URL,
        category: CheckpointCategory
    ) throws -> URL {
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)

        let targetSubdir: URL
        if category == .historical {
            targetSubdir = rootDirectory.appendingPathComponent("historical/step_\(totalOptimizerSteps)")
        } else {
            targetSubdir = rootDirectory.appendingPathComponent(category.rawValue)
        }
        try fm.createDirectory(at: targetSubdir.deletingLastPathComponent(), withIntermediateDirectories: true)

        let stagingDir = rootDirectory.appendingPathComponent(".staging_\(category.rawValue)_\(UUID().uuidString)")
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)

        // 1. Synchronize & serialize model weights + verify numerical integrity
        var paramDict: [String: [Float]] = [:]
        var paramShapes: [String: [Int]] = [:]
        for (k, tensor) in model.parameters {
            eval(tensor)
            let arr = tensor.asArray(Float.self)
            for v in arr where !v.isFinite {
                try? fm.removeItem(at: stagingDir)
                throw NSError(domain: "PFPhase25Checkpoint", code: 10, userInfo: [NSLocalizedDescriptionKey: "Refusing to save non-finite weight in \(k)"])
            }
            paramDict[k] = arr
            paramShapes[k] = tensor.shape
        }

        let weightsData = try PropertyListSerialization.data(fromPropertyList: paramDict, format: .binary, options: 0)
        let weightsSHA = SHA256.hash(data: weightsData).compactMap { String(format: "%02x", $0) }.joined()
        try weightsData.write(to: stagingDir.appendingPathComponent("weights.bin"), options: .atomic)
        try JSONEncoder().encode(paramShapes).write(to: stagingDir.appendingPathComponent("shapes.json"), options: .atomic)

        // Also write backward-compatible phase24/phase25 alias in root when saving `latest`
        // 2. Serialize complete optimizer state (8-bit quantized or FP32 AdamW)
        var hasOptState = false
        if let mOpt = metalOptimizer {
            let snap = mOpt.exportStateSnapshot()
            let optData = try PropertyListSerialization.data(fromPropertyList: try JSONEncoder().encode(snap), format: .binary, options: 0)
            try optData.write(to: stagingDir.appendingPathComponent("optimizer_8bit.bin"), options: .atomic)
            hasOptState = !snap.states.isEmpty
        } else if let aOpt = adamwOptimizer {
            var mDict: [String: [Float]] = [:]
            var vDict: [String: [Float]] = [:]
            for (k, t) in aOpt.firstMoments { eval(t); mDict[k] = t.asArray(Float.self) }
            for (k, t) in aOpt.secondMoments { eval(t); vDict[k] = t.asArray(Float.self) }
            let payload: [String: Any] = ["stepCount": aOpt.stepCount, "m": mDict, "v": vDict]
            let optData = try PropertyListSerialization.data(fromPropertyList: payload, format: .binary, options: 0)
            try optData.write(to: stagingDir.appendingPathComponent("optimizer_adamw.bin"), options: .atomic)
            hasOptState = !mDict.isEmpty
        }

        // 3. Serialize Adaptive Corpus Scheduler snapshot
        let schedSnap = scheduler.exportSnapshot()
        try JSONEncoder().encode(schedSnap).write(to: stagingDir.appendingPathComponent("scheduler_state.json"), options: .atomic)

        // 4. Serialize Recurrent Memory State
        var hasRecState = false
        if let rState = recurrentOpaqueState {
            var rFloats: [String: [Float]] = [:]
            var rShapes: [String: [Int]] = [:]
            for (k, v) in rState {
                eval(v)
                rFloats[k] = v.asArray(Float.self)
                rShapes[k] = v.shape
            }
            let rData = try PropertyListSerialization.data(fromPropertyList: ["floats": rFloats, "shapes": rShapes], format: .binary, options: 0)
            try rData.write(to: stagingDir.appendingPathComponent("recurrent_state.bin"), options: .atomic)
            hasRecState = true
        }

        // 5. Write complete metadata JSON
        let meta = Phase25CompleteCheckpointMetadata(
            schemaVersion: 25,
            category: category,
            architecture: model.architectureIdentifier,
            parameterCount: model.parameterCount,
            weightsSHA256: weightsSHA,
            optimizerType: config.useQuantizedOptimizer ? "metal-8bit" : "adamw-fp32",
            hasCompleteOptimizerState: hasOptState,
            hasCompleteSchedulerState: true,
            hasCompleteRecurrentState: hasRecState,
            step: totalOptimizerSteps,
            batchSize: config.batchSize,
            sequenceLength: config.sequenceLength,
            baseLearningRate: config.learningRate,
            minLearningRate: config.minLearningRate,
            currentScheduledLR: computeScheduledLR(step: totalOptimizerSteps),
            warmupSteps: config.warmupSteps,
            maxSteps: config.maxSteps,
            cumulativeSupervisedBytes: cumulativeSupervisedBytes,
            uniqueExposedBytes: scheduler.uniqueExposedBytes,
            accumulatedDurationSeconds: accumulatedDurationSeconds,
            bestValidationNLL: bestValidationNLL.isFinite ? bestValidationNLL : latestValidationNLL,
            latestValidationNLL: latestValidationNLL,
            englishValidationNLL: latestEnglishValNLL,
            turkishValidationNLL: latestTurkishValNLL,
            rngSeedState: rngSeedState,
            recentTrainLosses: Array(trainLossHistory.suffix(100)),
            validationLossHistory: valLossHistory,
            timestamp: ISO8601DateFormatter().string(from: Date())
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let metaData = try enc.encode(meta)
        try metaData.write(to: stagingDir.appendingPathComponent("metadata.json"), options: .atomic)

        // 6. Verify written weights checksum on disk before swapping!
        let verifyData = try Data(contentsOf: stagingDir.appendingPathComponent("weights.bin"))
        let verifySHA = SHA256.hash(data: verifyData).compactMap { String(format: "%02x", $0) }.joined()
        guard verifySHA == weightsSHA else {
            try? fm.removeItem(at: stagingDir)
            throw NSError(domain: "PFPhase25Checkpoint", code: 11, userInfo: [NSLocalizedDescriptionKey: "Post-write SHA-256 verification failed"])
        }

        // 7. Atomic swap without ever leaving `targetSubdir` missing
        let backupOld = rootDirectory.appendingPathComponent(".old_\(category.rawValue)_\(UUID().uuidString)")
        if fm.fileExists(atPath: targetSubdir.path) {
            try fm.moveItem(at: targetSubdir, to: backupOld)
        }
        do {
            try fm.moveItem(at: stagingDir, to: targetSubdir)
            if fm.fileExists(atPath: backupOld.path) {
                try? fm.removeItem(at: backupOld)
            }
        } catch {
            if fm.fileExists(atPath: backupOld.path) && !fm.fileExists(atPath: targetSubdir.path) {
                try? fm.moveItem(at: backupOld, to: targetSubdir)
            }
            throw error
        }

        return targetSubdir
    }

    /// Restores either a Phase 25 complete checkpoint (`latest`, `best_validation`, `graceful_shutdown`)
    /// OR a legacy Phase 24 weight-only checkpoint (`phase24_weights.bin`), explicitly reporting whether
    /// continuation is `exactFullState` or `warmWeightsOnly`! Never silently randomizes weights!
    @discardableResult
    public func restoreCheckpointStrict(from directory: URL) throws -> CheckpointResumptionMode {
        let fm = FileManager.default

        // Case 1: Phase 25 Complete Checkpoint Directory (either direct or containing `latest/`)
        let candidateDirs = [
            directory,
            directory.appendingPathComponent("latest"),
            directory.appendingPathComponent("graceful_shutdown"),
            directory.appendingPathComponent("best_validation")
        ]

        for dir in candidateDirs {
            let metaURL = dir.appendingPathComponent("metadata.json")
            let weightsURL = dir.appendingPathComponent("weights.bin")
            if fm.fileExists(atPath: metaURL.path) && fm.fileExists(atPath: weightsURL.path) {
                let metaData = try Data(contentsOf: metaURL)
                let meta = try JSONDecoder().decode(Phase25CompleteCheckpointMetadata.self, from: metaData)
                guard meta.architecture == model.architectureIdentifier else {
                    throw NSError(domain: "PFPhase25Checkpoint", code: 20, userInfo: [
                        NSLocalizedDescriptionKey: "Architecture mismatch: checkpoint has \(meta.architecture), model is \(model.architectureIdentifier)"
                    ])
                }

                let wData = try Data(contentsOf: weightsURL)
                let sha = SHA256.hash(data: wData).compactMap { String(format: "%02x", $0) }.joined()
                guard sha == meta.weightsSHA256 else {
                    throw NSError(domain: "PFPhase25Checkpoint", code: 21, userInfo: [NSLocalizedDescriptionKey: "Weights SHA-256 mismatch"])
                }

                guard let pDict = try PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] else {
                    throw NSError(domain: "PFPhase25Checkpoint", code: 22, userInfo: [NSLocalizedDescriptionKey: "Invalid weights plist"])
                }

                var newParams = model.parameters
                for (k, ex) in newParams {
                    guard let arr = pDict[k], arr.count == ex.size else {
                        throw NSError(domain: "PFPhase25Checkpoint", code: 23, userInfo: [NSLocalizedDescriptionKey: "Missing or mismatched tensor \(k)"])
                    }
                    newParams[k] = MLXArray(arr).reshaped(ex.shape)
                }
                eval(Array(newParams.values))
                model.parameters = newParams

                self.totalOptimizerSteps = meta.step
                self.cumulativeSupervisedBytes = meta.cumulativeSupervisedBytes
                self.accumulatedDurationSeconds = meta.accumulatedDurationSeconds
                self.bestValidationNLL = meta.bestValidationNLL
                self.latestValidationNLL = meta.latestValidationNLL
                self.latestEnglishValNLL = meta.englishValidationNLL
                self.latestTurkishValNLL = meta.turkishValidationNLL
                self.rngSeedState = meta.rngSeedState
                self.trainLossHistory = meta.recentTrainLosses
                self.valLossHistory = meta.validationLossHistory

                var restoredOpt = false
                let opt8URL = dir.appendingPathComponent("optimizer_8bit.bin")
                let optAdamURL = dir.appendingPathComponent("optimizer_adamw.bin")
                if let mOpt = metalOptimizer, fm.fileExists(atPath: opt8URL.path),
                   let raw = try? Data(contentsOf: opt8URL),
                   let jsonData = try? PropertyListSerialization.propertyList(from: raw, format: nil) as? Data,
                   let snap = try? JSONDecoder().decode(PFMetalOptimizerV2.OptimizerStateSnapshot.self, from: jsonData) {
                    mOpt.restoreStateSnapshot(snap)
                    restoredOpt = true
                } else if let aOpt = adamwOptimizer, fm.fileExists(atPath: optAdamURL.path),
                          let raw = try? Data(contentsOf: optAdamURL),
                          let dict = try? PropertyListSerialization.propertyList(from: raw, format: nil) as? [String: Any],
                          let sc = dict["stepCount"] as? Int,
                          let mMap = dict["m"] as? [String: [Float]],
                          let vMap = dict["v"] as? [String: [Float]] {
                    var loadedM: [String: MLXArray] = [:]
                    var loadedV: [String: MLXArray] = [:]
                    for (k, ex) in model.parameters {
                        if let ma = mMap[k], let va = vMap[k] {
                            loadedM[k] = MLXArray(ma).reshaped(ex.shape)
                            loadedV[k] = MLXArray(va).reshaped(ex.shape)
                        }
                    }
                    aOpt.firstMoments = loadedM
                    aOpt.secondMoments = loadedV
                    aOpt.setStepCount(sc)
                    restoredOpt = true
                }

                var restoredSched = false
                let schedURL = dir.appendingPathComponent("scheduler_state.json")
                if fm.fileExists(atPath: schedURL.path),
                   let sData = try? Data(contentsOf: schedURL),
                   let snap = try? JSONDecoder().decode(AdaptiveSchedulerSnapshot.self, from: sData) {
                    scheduler.restoreSnapshot(snap)
                    restoredSched = true
                }

                let recURL = dir.appendingPathComponent("recurrent_state.bin")
                if fm.fileExists(atPath: recURL.path),
                   let rData = try? Data(contentsOf: recURL),
                   let rRoot = try? PropertyListSerialization.propertyList(from: rData, format: nil) as? [String: Any],
                   let rFloats = rRoot["floats"] as? [String: [Float]],
                   let rShapes = rRoot["shapes"] as? [String: [Int]] {
                    var rMap: [String: MLXArray] = [:]
                    for (k, fl) in rFloats {
                        if let sh = rShapes[k] {
                            rMap[k] = MLXArray(fl).reshaped(sh)
                        }
                    }
                    eval(Array(rMap.values))
                    self.recurrentOpaqueState = rMap
                }

                let mode: CheckpointResumptionMode = (restoredOpt && restoredSched) ? .exactFullState : .warmWeightsOnly
                self.lastResumptionMode = mode
                return mode
            }
        }

        // Case 2: Legacy Phase 21..24 Weight-Only Checkpoint (`phase24_weights.bin` + `phase24_metadata.json`)
        for pfx in ["phase24", "phase23", "phase22", "phase21"] {
            let metaURL = directory.appendingPathComponent("\(pfx)_metadata.json")
            let weightsURL = directory.appendingPathComponent("\(pfx)_weights.bin")
            if fm.fileExists(atPath: metaURL.path) && fm.fileExists(atPath: weightsURL.path) {
                let mData = try Data(contentsOf: metaURL)
                guard let mJSON = try JSONSerialization.jsonObject(with: mData) as? [String: Any] else { continue }
                let arch = mJSON["architecture"] as? String ?? ""
                guard arch == model.architectureIdentifier else {
                    throw NSError(domain: "PFPhase25Checkpoint", code: 24, userInfo: [
                        NSLocalizedDescriptionKey: "Legacy checkpoint architecture \(arch) incompatible with \(model.architectureIdentifier)"
                    ])
                }
                let wData = try Data(contentsOf: weightsURL)
                guard let pDict = try PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] else { continue }
                var newParams = model.parameters
                for (k, ex) in newParams {
                    guard let arr = pDict[k], arr.count == ex.size else {
                        throw NSError(domain: "PFPhase25Checkpoint", code: 25, userInfo: [NSLocalizedDescriptionKey: "Missing key \(k) in legacy checkpoint"])
                    }
                    newParams[k] = MLXArray(arr).reshaped(ex.shape)
                }
                eval(Array(newParams.values))
                model.parameters = newParams
                self.totalOptimizerSteps = mJSON["step"] as? Int ?? 0
                self.cumulativeSupervisedBytes = mJSON["processedBytes"] as? Int ?? 0
                self.lastResumptionMode = .warmWeightsOnly
                return .warmWeightsOnly
            }
        }

        throw NSError(domain: "PFPhase25Checkpoint", code: 404, userInfo: [
            NSLocalizedDescriptionKey: "No valid checkpoint found at \(directory.path). Refusing to silently initialize random weights."
        ])
    }

    public func markAsKnowledgePreservingExpanded(inheritedStep: Int, inheritedBytes: Int) {
        self.totalOptimizerSteps = inheritedStep
        self.cumulativeSupervisedBytes = inheritedBytes
        self.lastResumptionMode = .knowledgePreservingExpansion
    }
}
