import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// Unified model protocol allowing PFPretrainingEngine to operate across all scales (1M, 10M, 50M, 124M, 500M, 1B).
public protocol PretrainableModel: AnyObject, Sendable {
    var parameters: [String: MLXArray] { get set }
    var configID: PFRTConfigID { get }
    func forwardTokens(tokens: MLXArray) -> MLXArray
}

// Conformances for existing models:
extension PFParallelState: PretrainableModel {
    public var configID: PFRTConfigID {
        if stateDim == 512 { return .pfrt1M_parallel_wide }
        if stateDim == 1024 { return .pfrt3M_parallel_dense }
        if stateDim == 1792 { return .pfrt10M_parallel_single }
        if stateDim == 4096 { return .pfrt50M_parallel_single }
        return .pfrt1M_parallel_wide
    }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

extension PFParallelState124M: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt124M_parallel }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

extension PFParallelState500M: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt500M_parallel }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forward(tokens: tokens).logits
    }
}

extension PFParallelState1B: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt1B_parallel_dense }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

extension PFAdaptiveState: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt1M_adaptive_state }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

extension PFHierarchicalCompute: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt1M_hierarchical_compute }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

extension PFAdaptiveStateV2: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt1M_adaptive_v2 }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

extension PFAdaptiveStateV3: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt1M_adaptive_v3 }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

extension PFHierarchicalComputeV2: PretrainableModel {
    public var configID: PFRTConfigID { .pfrt1M_hierarchical_v2 }
    public func forwardTokens(tokens: MLXArray) -> MLXArray {
        return self.forwardParallelScan(tokens: tokens).logits
    }
}

/// Pretraining stop conditions for flexible multi-hour and production pretraining.
public enum PretrainingStopCondition: Sendable {
    case steps(Int)
    case duration(TimeInterval)
    case processedBytes(Int)
    case epochs(Double)
}

/// Telemetry reported on pretraining steps.
public struct PretrainingStepInfo: Sendable {
    public let step: Int
    public let loss: Float
    public let learningRate: Float
    public let processedBytes: Int
    public let elapsedSeconds: Double
    public let throughputBytesPerSec: Double
}

/// Pretraining configuration and scheduler settings.
public struct PretrainingConfiguration: Sendable {
    public var batchSize: Int
    public var sequenceLength: Int
    public var learningRate: Float
    public var minLearningRate: Float
    public var warmupSteps: Int
    public var maxSteps: Int
    public var targetTotalSteps: Int?
    public var gradientAccumulationSteps: Int
    public var gradientClipNorm: Float
    public var weightDecay: Float
    public var useQuantizedOptimizer: Bool
    public var checkpointFrequencySteps: Int
    public var logFrequencySteps: Int

    public init(
        batchSize: Int = 1,
        sequenceLength: Int = 64,
        learningRate: Float = 1e-3,
        minLearningRate: Float = 1e-5,
        warmupSteps: Int = 20,
        maxSteps: Int = 100,
        targetTotalSteps: Int? = nil,
        gradientAccumulationSteps: Int = 1,
        gradientClipNorm: Float = 1.0,
        weightDecay: Float = 1e-4,
        useQuantizedOptimizer: Bool = false,
        checkpointFrequencySteps: Int = 50,
        logFrequencySteps: Int = 10
    ) {
        self.batchSize = batchSize
        self.sequenceLength = sequenceLength
        self.learningRate = learningRate
        self.minLearningRate = minLearningRate
        self.warmupSteps = warmupSteps
        self.maxSteps = maxSteps
        self.targetTotalSteps = targetTotalSteps
        self.gradientAccumulationSteps = gradientAccumulationSteps
        self.gradientClipNorm = gradientClipNorm
        self.weightDecay = weightDecay
        self.useQuantizedOptimizer = useQuantizedOptimizer
        self.checkpointFrequencySteps = checkpointFrequencySteps
        self.logFrequencySteps = logFrequencySteps
    }
}

/// Checkpoint bundle preserving complete state for deterministic resumption.
public struct PretrainingCheckpoint: Codable, Sendable {
    public let configIDRaw: String
    public let step: Int
    public let epoch: Double
    public let learningRate: Float
    public let processedInputBytes: Int
    public let supervisedTargetBytes: Int
    public let bestValidationLoss: Float?
    public let datasetSHA256: String
    public let timestamp: String
}

/// Unified, architecture-aware pretraining engine for PFRealTime.
public final class PFPretrainingEngine: @unchecked Sendable {
    public let model: PretrainableModel
    public var config: PretrainingConfiguration
    public let adamwOptimizer: AdamWOptimizer?
    public let memoryOptimizer: PFMemoryOptimizer?

    // Exposure Tracking
    public private(set) var uniqueCorpusBytes: Int = 0
    public private(set) var processedInputBytes: Int = 0
    public private(set) var supervisedTargetBytes: Int = 0
    public private(set) var totalOptimizerSteps: Int = 0
    public private(set) var completedEpochs: Double = 0.0
    public private(set) var bestValidationLoss: Float = Float.infinity
    public private(set) var trainingLossHistory: [Float] = []

    private var accumulatedGradients: [String: MLXArray] = [:]
    private var accumulationCounter: Int = 0

    public init(model: PretrainableModel, config: PretrainingConfiguration = PretrainingConfiguration()) {
        self.model = model
        self.config = config

        if config.useQuantizedOptimizer {
            self.memoryOptimizer = PFMemoryOptimizer(
                learningRate: config.learningRate,
                weightDecay: config.weightDecay
            )
            self.adamwOptimizer = nil
        } else {
            self.adamwOptimizer = AdamWOptimizer(
                learningRate: config.learningRate,
                weightDecay: config.weightDecay
            )
            self.memoryOptimizer = nil
        }
    }

    /// Compute scheduled learning rate with linear warmup and cosine decay over configured horizon.
    public func computeScheduledLR(step: Int) -> Float {
        let totalSteps = config.targetTotalSteps ?? config.maxSteps
        if step < config.warmupSteps {
            let factor = Float(step + 1) / Float(max(1, config.warmupSteps))
            return config.minLearningRate + factor * (config.learningRate - config.minLearningRate)
        }
        let progress = Float(step - config.warmupSteps) / Float(max(1, totalSteps - config.warmupSteps))
        let clamped = min(1.0, max(0.0, progress))
        let cosineDecay = 0.5 * (1.0 + cos(Float.pi * clamped))
        return config.minLearningRate + (config.learningRate - config.minLearningRate) * cosineDecay
    }

    /// Continuous training loop supporting duration, byte, step, and epoch stop conditions.
    public func trainContinuous(
        corpusTokens: [Int],
        stopCondition: PretrainingStopCondition,
        validationTokens: [Int]? = nil,
        checkpointDirectory: URL? = nil,
        datasetSHA256: String = "",
        onStep: ((PretrainingStepInfo) -> Void)? = nil
    ) -> (totalDuration: Double, finalLoss: Float, processedBytes: Int, totalSteps: Int) {
        let t0 = DispatchTime.now()
        let seqLen = config.sequenceLength
        let batchSize = config.batchSize
        let stride = seqLen * batchSize

        guard corpusTokens.count > stride + 1 else {
            return (0.0, 0.0, 0, 0)
        }

        var offset = 0
        var lastLoss: Float = 0.0
        var stepInRun = 0
        let flushCap = min(DeferredTelemetryBuffer.hardMaxBufferedSteps, max(1, config.logFrequencySteps))
        let telemetryBuffer = DeferredTelemetryBuffer(maxBufferedSteps: flushCap)

        func flushBufferedMetrics(elapsedSec: Double) {
            let flushed = telemetryBuffer.flush()
            for host in flushed {
                if host.isFinite {
                    lastLoss = host.loss
                    trainingLossHistory.append(host.loss)
                }
            }
        }

        while true {
            let now = DispatchTime.now()
            let elapsedSec = Double(now.uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9

            // Check stopping condition
            var shouldStop = false
            switch stopCondition {
            case .steps(let maxS):
                if totalOptimizerSteps >= maxS { shouldStop = true }
            case .duration(let maxD):
                if elapsedSec >= maxD { shouldStop = true }
            case .processedBytes(let maxB):
                if supervisedTargetBytes >= maxB { shouldStop = true }
            case .epochs(let maxE):
                if completedEpochs >= maxE { shouldStop = true }
            }

            if shouldStop { break }

            if offset + stride + 1 > corpusTokens.count {
                offset = 0
                completedEpochs += 1.0
            }

            let inSlice = Array(corpusTokens[offset..<(offset + stride)]).map { Int32($0) }
            let tgtSlice = Array(corpusTokens[(offset + 1)..<(offset + stride + 1)]).map { Int32($0) }
            let inArr = MLXArray(inSlice).reshaped([batchSize, seqLen])
            let tgtArr = MLXArray(tgtSlice).reshaped([batchSize, seqLen])

            let res = trainBatchDeferred(inputs: inArr, targets: tgtArr)
            offset += stride
            stepInRun += 1

            let currentThroughput = elapsedSec > 0 ? (Double(supervisedTargetBytes) / elapsedSec) : 0.0

            if res.didUpdate {
                telemetryBuffer.append(res.metrics)

                let isCheckpointStep = (checkpointDirectory != nil) && (totalOptimizerSteps % config.checkpointFrequencySteps == 0)
                let isLogStep = (totalOptimizerSteps % max(1, config.logFrequencySteps) == 0) || (totalOptimizerSteps == 1)
                let needsImmediateHostMetrics = (onStep != nil) || isCheckpointStep || isLogStep || telemetryBuffer.isFull

                if needsImmediateHostMetrics {
                    let flushed = telemetryBuffer.flush()
                    for host in flushed {
                        if host.isFinite {
                            lastLoss = host.loss
                            trainingLossHistory.append(host.loss)
                        }
                    }
                    if let latest = flushed.last, let stepCallback = onStep {
                        let info = PretrainingStepInfo(
                            step: totalOptimizerSteps,
                            loss: latest.loss,
                            learningRate: latest.learningRate,
                            processedBytes: supervisedTargetBytes,
                            elapsedSeconds: elapsedSec,
                            throughputBytesPerSec: currentThroughput
                        )
                        stepCallback(info)
                    }
                }

                // Periodic checkpoint
                if let ckptDir = checkpointDirectory, isCheckpointStep {
                    try? saveCheckpoint(to: ckptDir, datasetSHA256: datasetSHA256)
                }
            }
        }

        let totalDuration = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9
        flushBufferedMetrics(elapsedSec: totalDuration)

        // Final save
        if let ckptDir = checkpointDirectory {
            try? saveCheckpoint(to: ckptDir, datasetSHA256: datasetSHA256)
        }

        return (totalDuration, lastLoss, supervisedTargetBytes, totalOptimizerSteps)
    }

    /// Fused deferred-telemetry training iteration over batch inputs and targets.
    /// Avoids per-step `.item(Float.self)` host readbacks and uses `TrainingStepPipeline` for AdamW updates.
    public func trainBatchDeferred(inputs: MLXArray, targets: MLXArray) -> (metrics: DeferredStepMetrics, didUpdate: Bool) {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            pDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                pDict[k] = params[i]
            }
            self.model.parameters = pDict

            let logits = self.model.forwardTokens(tokens: inputs)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(targets, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let ceLoss = -mean(targetLogProbs)
            return [ceLoss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (lossArr, gradArr) = lossAndGradFn(paramValues)
        let lossTensor = lossArr[0]
        let lossFinite = GradientEngine.isFiniteScalar(lossTensor)

        // Accumulate gradients on GPU with finite-guarding so a non-finite micro-batch does not poison accumulation
        for (i, k) in paramKeys.enumerated() {
            let g = gradArr[i]
            let prev = accumulatedGradients[k] ?? MLXArray.zeros(g.shape)
            accumulatedGradients[k] = MLX.where(lossFinite, prev + g, prev)
        }
        accumulationCounter += 1

        let batchTokens = inputs.dim(0) * inputs.dim(1)
        processedInputBytes += batchTokens
        supervisedTargetBytes += batchTokens

        if accumulationCounter < config.gradientAccumulationSteps {
            var toEval = Array(accumulatedGradients.values)
            toEval.append(lossTensor)
            toEval.append(lossFinite)
            eval(toEval)
            let metrics = DeferredStepMetrics(
                step: totalOptimizerSteps,
                learningRate: config.learningRate,
                processedBytes: batchTokens,
                lossTensor: lossTensor,
                gradNormTensor: MLXArray(Float(0.0)),
                updateNormTensor: nil,
                finiteMaskTensor: lossFinite
            )
            return (metrics: metrics, didUpdate: false)
        }

        let scale = Float(1.0 / Float(accumulationCounter))
        var scaledGrads = [String: MLXArray]()
        scaledGrads.reserveCapacity(accumulatedGradients.count)
        for (k, g) in accumulatedGradients {
            scaledGrads[k] = g * MLXArray(scale)
        }

        totalOptimizerSteps += 1
        let currentLR = computeScheduledLR(step: totalOptimizerSteps)

        let stepMetrics: DeferredStepMetrics
        if let opt = adamwOptimizer {
            let output = TrainingStepPipeline.executeStep(
                parameters: model.parameters,
                gradients: scaledGrads,
                lossTensor: lossTensor,
                optimizer: .adamW(opt),
                maxGradNorm: config.gradientClipNorm,
                stepIndex: totalOptimizerSteps,
                learningRate: currentLR,
                processedBytes: batchTokens,
                computeUpdateNorm: false
            )
            model.parameters = output.updatedParameters
            stepMetrics = output.metrics
        } else if let memOpt = memoryOptimizer {
            let (clippedGrads, globalNormTensor) = GradientEngine.clipGradientsGPU(
                scaledGrads,
                maxNorm: config.gradientClipNorm,
                finiteGuard: true
            )
            let finiteMask = GradientEngine.finiteMask(loss: lossTensor, globalNorm: globalNormTensor)
            var currentParams = model.parameters
            memOpt.learningRate = currentLR
            memOpt.update(parameters: &currentParams, gradients: clippedGrads)
            model.parameters = currentParams
            eval(lossTensor, globalNormTensor, finiteMask)
            stepMetrics = DeferredStepMetrics(
                step: totalOptimizerSteps,
                learningRate: currentLR,
                processedBytes: batchTokens,
                lossTensor: lossTensor,
                gradNormTensor: globalNormTensor,
                updateNormTensor: nil,
                finiteMaskTensor: finiteMask
            )
        } else {
            let globalNormTensor = GradientEngine.computeGlobalNormGPU(scaledGrads)
            let finiteMask = GradientEngine.finiteMask(loss: lossTensor, globalNorm: globalNormTensor)
            eval(lossTensor, globalNormTensor, finiteMask)
            stepMetrics = DeferredStepMetrics(
                step: totalOptimizerSteps,
                learningRate: currentLR,
                processedBytes: batchTokens,
                lossTensor: lossTensor,
                gradNormTensor: globalNormTensor,
                updateNormTensor: nil,
                finiteMaskTensor: finiteMask
            )
        }

        accumulatedGradients.removeAll(keepingCapacity: true)
        accumulationCounter = 0

        return (metrics: stepMetrics, didUpdate: true)
    }

    /// Single training iteration over batch inputs and targets (synchronous compatibility wrapper).
    public func trainBatch(inputs: MLXArray, targets: MLXArray) -> (loss: Float, lr: Float, didUpdate: Bool) {
        let (metrics, didUpdate) = trainBatchDeferred(inputs: inputs, targets: targets)
        let host = metrics.readHostScalars()
        if !host.isFinite {
            return (loss: host.loss, lr: 0.0, didUpdate: false)
        }
        if didUpdate {
            trainingLossHistory.append(host.loss)
        }
        return (loss: host.loss, lr: host.learningRate, didUpdate: didUpdate)
    }

    /// Unified evaluation across unseen token sequences.
    public func evaluate(tokens: [Int], chunkLength: Int = 64) -> (loss: Float, bpc: Float, perplexity: Float, accuracy: Float) {
        guard tokens.count > chunkLength + 1 else {
            return (0.0, 0.0, 0.0, 0.0)
        }

        let numChunks = (tokens.count - 1) / chunkLength
        var totalLoss: Float = 0.0
        var correctTokens = 0
        var evaluatedTokens = 0

        for i in 0..<numChunks {
            let start = i * chunkLength
            let inSlice = Array(tokens[start..<(start + chunkLength)])
            let tgtSlice = Array(tokens[(start + 1)..<(start + chunkLength + 1)])

            let inArr = MLXArray(inSlice.map { Int32($0) }).reshaped([1, chunkLength])
            let tgtArr = MLXArray(tgtSlice.map { Int32($0) }).reshaped([1, chunkLength])

            let logits = model.forwardTokens(tokens: inArr)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(tgtArr, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let chunkLoss = -mean(targetLogProbs).item(Float.self)

            let predictions = argMax(logits, axis: -1)
            eval(predictions)
            let predVals = predictions.asArray(Int32.self)

            for t in 0..<chunkLength {
                if Int(predVals[t]) == tgtSlice[t] {
                    correctTokens += 1
                }
            }

            totalLoss += chunkLoss
            evaluatedTokens += chunkLength
        }

        let avgLoss = numChunks > 0 ? (totalLoss / Float(numChunks)) : 0.0
        let bpc = avgLoss / Float(log(2.0))
        let ppl = exp(avgLoss)
        let acc = evaluatedTokens > 0 ? Float(correctTokens) / Float(evaluatedTokens) : 0.0

        return (avgLoss, bpc, ppl, acc)
    }

    /// Save atomic checkpoint to directory.
    public func saveCheckpoint(to directory: URL, datasetSHA256: String = "") throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let parentDir = directory.deletingLastPathComponent().path
        let folderName = directory.lastPathComponent
        let ckptManager = CheckpointManager(directoryPath: parentDir)
        let valLossSafe = bestValidationLoss.isFinite ? bestValidationLoss : nil
        let metadata = CheckpointMetadata(
            profileName: model.configID.rawValue,
            step: totalOptimizerSteps,
            epoch: Int(completedEpochs),
            trainLoss: trainingLossHistory.last ?? 0.0,
            valLoss: valLossSafe
        )
        try ckptManager.saveParameters(parameters: model.parameters, metadata: metadata, filename: folderName)

        // Save optimizer state for exact resumption
        if let opt = adamwOptimizer {
            var optParams = [String: MLXArray]()
            for (k, v) in opt.firstMoments { optParams["m.\(k)"] = v }
            for (k, v) in opt.secondMoments { optParams["v.\(k)"] = v }
            let optMeta = CheckpointMetadata(profileName: "adamw", step: opt.stepCount, epoch: 0, trainLoss: 0.0)
            let optMgr = CheckpointManager(directoryPath: directory.path)
            try? optMgr.saveParameters(parameters: optParams, metadata: optMeta, filename: "optimizer_state")
        }

        let meta = PretrainingCheckpoint(
            configIDRaw: model.configID.rawValue,
            step: totalOptimizerSteps,
            epoch: completedEpochs,
            learningRate: computeScheduledLR(step: totalOptimizerSteps),
            processedInputBytes: processedInputBytes,
            supervisedTargetBytes: supervisedTargetBytes,
            bestValidationLoss: valLossSafe,
            datasetSHA256: datasetSHA256,
            timestamp: ISO8601DateFormatter().string(from: Date())
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(meta)
        let metaURL = directory.appendingPathComponent("pretraining_checkpoint.json")
        try data.write(to: metaURL, options: .atomic)
    }

    /// Load atomic checkpoint and resume training counters and optimizer moments.
    public func loadCheckpoint(from directory: URL) throws {
        let parentDir = directory.deletingLastPathComponent().path
        let folderName = directory.lastPathComponent
        let ckptManager = CheckpointManager(directoryPath: parentDir)
        var p = model.parameters
        _ = try ckptManager.loadParameters(into: &p, filename: folderName)
        model.parameters = p

        // Load optimizer state if available
        if let opt = adamwOptimizer {
            let optMgr = CheckpointManager(directoryPath: directory.path)
            let optDir = directory.appendingPathComponent("optimizer_state")
            if FileManager.default.fileExists(atPath: optDir.path) {
                var optParams = [String: MLXArray]()
                for k in model.parameters.keys {
                    optParams["m.\(k)"] = MLXArray.zeros(like: model.parameters[k]!)
                    optParams["v.\(k)"] = MLXArray.zeros(like: model.parameters[k]!)
                }
                if let meta = try? optMgr.loadParameters(into: &optParams, filename: "optimizer_state") {
                    var mDict = [String: MLXArray]()
                    var vDict = [String: MLXArray]()
                    for (k, arr) in optParams {
                        if k.hasPrefix("m.") { mDict[String(k.dropFirst(2))] = arr }
                        else if k.hasPrefix("v.") { vDict[String(k.dropFirst(2))] = arr }
                    }
                    opt.firstMoments = mDict
                    opt.secondMoments = vDict
                    opt.setStepCount(meta.step)
                }
            }
        }

        let metaURL = directory.appendingPathComponent("pretraining_checkpoint.json")
        if let data = try? Data(contentsOf: metaURL),
           let meta = try? JSONDecoder().decode(PretrainingCheckpoint.self, from: data) {
            self.totalOptimizerSteps = meta.step
            self.completedEpochs = meta.epoch
            self.processedInputBytes = meta.processedInputBytes
            self.supervisedTargetBytes = meta.supervisedTargetBytes
            if let bVal = meta.bestValidationLoss {
                self.bestValidationLoss = bVal
            }
        }
    }

    public func setUniqueCorpusBytes(_ count: Int) {
        self.uniqueCorpusBytes = count
    }

    public func setCompletedEpochs(_ epochs: Double) {
        self.completedEpochs = epochs
    }

    public func updateBestValidationLoss(_ val: Float) {
        if val < bestValidationLoss {
            bestValidationLoss = val
        }
    }
}
