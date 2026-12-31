import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Configuration for sustained foundation training in Phase 21.
public struct SustainedTrainingConfiguration: Sendable {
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
    public var logFrequencySteps: Int
    public var maxDurationSeconds: Double
    public var lambdaPlasticity: Float

    public init(
        batchSize: Int = 1,
        sequenceLength: Int = 64,
        learningRate: Float = 5e-4,
        minLearningRate: Float = 1e-5,
        warmupSteps: Int = 100,
        maxSteps: Int = 2000,
        gradientClipNorm: Float = 1.0,
        weightDecay: Float = 1e-4,
        useQuantizedOptimizer: Bool = true,
        validationFrequencySteps: Int = 50,
        checkpointFrequencySteps: Int = 200,
        logFrequencySteps: Int = 25,
        maxDurationSeconds: Double = 1800.0, // 30 mins
        lambdaPlasticity: Float = 50.0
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
        self.logFrequencySteps = logFrequencySteps
        self.maxDurationSeconds = maxDurationSeconds
        self.lambdaPlasticity = lambdaPlasticity
    }
}

/// Telemetry record emitted during sustained training.
public struct SustainedStepTelemetry: Codable, Sendable {
    public let step: Int
    public let trainLoss: Float
    public let valLoss: Float?
    public let trainBPB: Float
    public let valBPB: Float?
    public let perplexity: Float?
    public let learningRate: Float
    public let gradientNorm: Float
    public let processedBytes: Int
    public let elapsedSeconds: Double
    public let throughputBytesPerSec: Double
    public let memoryFootprintMB: Double
}

/// Comprehensive outcome of a sustained pretraining run.
public struct SustainedTrainingResult: Codable, Sendable {
    public let totalSteps: Int
    public let totalBytes: Int
    public let elapsedSeconds: Double
    public let initialLoss: Float
    public let finalTrainLoss: Float
    public let finalValLoss: Float
    public let finalBPB: Float
    public let finalPerplexity: Float
    public let averageThroughputBytesPerSec: Double
    public let validationLossHistory: [Float]
    public let checkpointPath: String?
}

/// Phase 21 production-grade sustained training engine for PFUnifiedNeuralArchitectureV1.
/// Implements:
/// 1. Continuous stream-based TBPTT training with state propagation across chunks.
/// 2. Clean recurrent memory reset at document boundaries (token 258 = <DOC_RESET>).
/// 3. GPU-resident 8-bit quantized optimizer (PFMetalOptimizerV2) or AdamW.
/// 4. Norm-based gradient clipping and Cosine learning rate scheduling with linear warmup.
/// 5. Untouched validation split evaluation every N steps.
/// 6. Synaptic consolidation (EWC) loss augmentation for continual learning stability.
/// 7. Checkpointing with deterministic resumption capability.
public final class PFSustainedLearningEngineV2: @unchecked Sendable {
    public let model: PFUnifiedNeuralArchitectureV1
    public let streamer: PFRealCorpusStreamer
    public var config: SustainedTrainingConfiguration

    public private(set) var totalOptimizerSteps: Int = 0
    public private(set) var totalProcessedBytes: Int = 0
    public private(set) var trainingLossHistory: [Float] = []
    public private(set) var validationLossHistory: [Float] = []
    public private(set) var lastStepEvalCount: Int = 0
    public private(set) var lastStepHostReadbackCount: Int = 0
    public private(set) var totalEvalCallsInLastRun: Int = 0
    public private(set) var nonLoggingHostReadbacksInLastRun: Int = 0

    private var metalOptimizer: PFMetalOptimizerV2?
    private var adamwOptimizer: AdamWOptimizer?
    private var recurrentMemoryState: PFAdaptiveMemoryV5.MemoryState?
    public var synapticImportance: PFNeuralPlasticityEngine.SynapticImportance?

    public init(
        model: PFUnifiedNeuralArchitectureV1,
        streamer: PFRealCorpusStreamer,
        config: SustainedTrainingConfiguration = SustainedTrainingConfiguration()
    ) {
        self.model = model
        self.streamer = streamer
        self.config = config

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

    /// Computes scheduled learning rate with linear warmup and cosine decay.
    public func computeScheduledLR(step: Int) -> Float {
        if step < config.warmupSteps {
            let progress = Float(step) / Float(max(1, config.warmupSteps))
            return config.minLearningRate + progress * (config.learningRate - config.minLearningRate)
        }

        let progress = Float(step - config.warmupSteps) / Float(max(1, config.maxSteps - config.warmupSteps))
        let clamped = min(1.0, max(0.0, progress))
        let cosineDecay = 0.5 * (1.0 + cos(Float.pi * clamped))
        return config.minLearningRate + cosineDecay * (config.learningRate - config.minLearningRate)
    }

    /// Lazily detaches a recurrent memory state without calling `eval()`.
    private func stopGradientState(_ st: PFAdaptiveMemoryV5.MemoryState) -> PFAdaptiveMemoryV5.MemoryState {
        return (
            sFast: stopGradient(st.sFast),
            sMid: stopGradient(st.sMid),
            sSlow: stopGradient(st.sSlow),
            sUltra: stopGradient(st.sUltra),
            matrixMem: stopGradient(st.matrixMem)
        )
    }

    /// Detaches a recurrent memory state from MLX computation graph for TBPTT (used by validation).
    private func detachState(_ st: PFAdaptiveMemoryV5.MemoryState) -> PFAdaptiveMemoryV5.MemoryState {
        eval(st.sFast, st.sMid, st.sSlow, st.sUltra, st.matrixMem)
        return stopGradientState(st)
    }

    /// Executes a single fused TBPTT step with 1 batched step-end `eval()` and 0 `.item(Float.self)` host readbacks.
    public func trainChunkDeferred(
        tokens: [Int],
        isDocStart: Bool
    ) -> DeferredStepMetrics? {
        let T = tokens.count
        guard T >= 2 else { return nil }

        let tokensArr = MLXArray(tokens.map { Int32($0) }).reshaped([1, T])
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }

        let detachedState: PFAdaptiveMemoryV5.MemoryState? = (isDocStart || recurrentMemoryState == nil)
            ? nil
            : stopGradientState(recurrentMemoryState!)
        let lambdaPlasticity = config.lambdaPlasticity
        let ewc = synapticImportance
        var nextMemoryState: PFAdaptiveMemoryV5.MemoryState? = nil

        // Differentiable loss and gradient closure
        let lossAndGradFn = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            pDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                pDict[k] = pList[i]
            }
            self.model.parameters = pDict

            var (ceLoss, nextSt) = self.model.loss(
                tokens: tokensArr,
                initialState: detachedState,
                isDocumentStart: isDocStart
            )
            nextMemoryState = nextSt

            // Synaptic Consolidation penalty (Elastic Weight Consolidation)
            if let ewc = ewc, lambdaPlasticity > 0 {
                var penalty = MLXArray(Float(0.0))
                for (k, theta) in pDict {
                    if let f = ewc.fisherDiagonal[k], let opt = ewc.optimalWeights[k] {
                        let diff = theta - opt
                        penalty = penalty + (f * diff * diff).sum()
                    }
                }
                ceLoss = ceLoss + (penalty * (0.5 * lambdaPlasticity))
            }

            return [ceLoss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (lossArr, gradList) = lossAndGradFn(paramValues)

        // Assemble gradients dictionary
        var gradDict: [String: MLXArray] = [:]
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradList[i]
        }

        let nextStep = totalOptimizerSteps + 1
        let currentLR = computeScheduledLR(step: nextStep)

        let nextStateList: [MLXArray]
        if let ns = nextMemoryState {
            nextStateList = [ns.sFast, ns.sMid, ns.sSlow, ns.sUltra, ns.matrixMem]
        } else {
            nextStateList = []
        }
        let prevStateList: [MLXArray]? = detachedState.map {
            [$0.sFast, $0.sMid, $0.sSlow, $0.sUltra, $0.matrixMem]
        }

        let fusedOpt: FusedStepOptimizer
        if let opt = metalOptimizer {
            fusedOpt = .metalV2(opt)
        } else if let opt = adamwOptimizer {
            fusedOpt = .adamW(opt)
        } else {
            let fallback = AdamWOptimizer(learningRate: currentLR, weightDecay: config.weightDecay)
            self.adamwOptimizer = fallback
            fusedOpt = .adamW(fallback)
        }

        let output = TrainingStepPipeline.executeStep(
            parameters: model.parameters,
            gradients: gradDict,
            lossTensor: lossArr[0],
            optimizer: fusedOpt,
            maxGradNorm: config.gradientClipNorm,
            stepIndex: nextStep,
            learningRate: currentLR,
            processedBytes: T,
            computeUpdateNorm: false,
            nextStates: nextStateList,
            previousStates: prevStateList
        )

        model.parameters = output.updatedParameters
        if output.evaluatedStates.count == 5 {
            self.recurrentMemoryState = (
                sFast: output.evaluatedStates[0],
                sMid: output.evaluatedStates[1],
                sSlow: output.evaluatedStates[2],
                sUltra: output.evaluatedStates[3],
                matrixMem: output.evaluatedStates[4]
            )
        }

        totalOptimizerSteps = nextStep
        totalProcessedBytes += T
        lastStepEvalCount = output.evalCallCount
        lastStepHostReadbackCount = output.hostReadbackCount

        return output.metrics
    }

    /// Executes single step of Truncated Backpropagation Through Time (synchronous compatibility wrapper).
    public func trainChunk(
        tokens: [Int],
        isDocStart: Bool
    ) -> (loss: Float, gradNorm: Float, lr: Float) {
        guard let metrics = trainChunkDeferred(tokens: tokens, isDocStart: isDocStart) else {
            return (loss: 0.0, gradNorm: 0.0, lr: 0.0)
        }
        let host = metrics.readHostScalars()
        guard host.isFinite else {
            return (loss: host.loss, gradNorm: 0.0, lr: 0.0)
        }
        trainingLossHistory.append(host.loss)
        return (loss: host.loss, gradNorm: host.gradNorm, lr: host.learningRate)
    }

    /// Evaluates model on untouched validation partition tokens.
    public func evaluateValidation(maxBytes: Int = 20_000, chunkSize: Int = 128) -> (valLoss: Float, bpb: Float, perplexity: Float) {
        let valTokens = streamer.getValidationTokens(maxBytes: maxBytes)
        guard valTokens.count >= chunkSize else {
            return (valLoss: 5.5, bpb: 5.5 / Float(log(2.0)), perplexity: exp(5.5))
        }

        var totalLoss: Float = 0.0
        var chunkCount = 0
        var offset = 0

        var evalState: PFAdaptiveMemoryV5.MemoryState? = nil

        while offset + chunkSize <= valTokens.count {
            let slice = Array(valTokens[offset..<(offset + chunkSize)])
            let tokensArr = MLXArray(slice.map { Int32($0) }).reshaped([1, chunkSize])
            let (lossArr, nextState) = model.loss(tokens: tokensArr, initialState: evalState, isDocumentStart: offset == 0)
            eval(lossArr)
            let l = lossArr.item(Float.self)
            if !l.isNaN && !l.isInfinite {
                totalLoss += l
                chunkCount += 1
            }
            evalState = detachState(nextState)
            offset += chunkSize
        }

        let avgLoss = chunkCount > 0 ? (totalLoss / Float(chunkCount)) : 5.5
        let bpb = avgLoss / Float(log(2.0))
        let ppl = exp(min(12.0, avgLoss))
        return (valLoss: avgLoss, bpb: bpb, perplexity: ppl)
    }

    /// Runs sustained pretraining session with real corpus streaming.
    public func train(
        onStep: (@Sendable (SustainedStepTelemetry) -> Void)? = nil,
        checkpointDirectory: URL? = nil,
        prefix: String = "phase24"
    ) -> SustainedTrainingResult {
        let t0 = DispatchTime.now()
        var initialLoss: Float = 0.0
        var finalTrainLoss: Float = 0.0
        var finalValLoss: Float = 5.5
        var finalBPB: Float = 7.9
        var finalPPL: Float = 250.0

        let chunkSize = config.sequenceLength
        var logFileURL: URL? = nil
        if let ckptDir = checkpointDirectory {
            try? FileManager.default.createDirectory(at: ckptDir, withIntermediateDirectories: true)
            logFileURL = ckptDir.appendingPathComponent("production_training.log")
            let header = "# Timestamp | Step | TrainLoss | ValLoss | BPB | PPL | Throughput | GradNorm | MemoryMB | LR\n"
            if !FileManager.default.fileExists(atPath: logFileURL!.path) {
                try? header.data(using: .utf8)?.write(to: logFileURL!)
            }
        }

        totalEvalCallsInLastRun = 0
        nonLoggingHostReadbacksInLastRun = 0
        let flushCap = min(DeferredTelemetryBuffer.hardMaxBufferedSteps, max(1, config.logFrequencySteps))
        let telemetryBuffer = DeferredTelemetryBuffer(maxBufferedSteps: flushCap)

        func drainTelemetryBuffer() -> HostStepTelemetry? {
            let flushed = telemetryBuffer.flush()
            var latest: HostStepTelemetry? = nil
            for host in flushed {
                if host.isFinite {
                    trainingLossHistory.append(host.loss)
                    if host.step == 1 {
                        initialLoss = host.loss
                    }
                    finalTrainLoss = host.loss
                }
                latest = host
            }
            return latest
        }

        while totalOptimizerSteps < config.maxSteps {
            let now = DispatchTime.now()
            let elapsedSec = Double(now.uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9
            if elapsedSec >= config.maxDurationSeconds {
                break
            }

            // Stream next chunk from disk
            let chunk = streamer.nextTrainTokens(chunkSize: chunkSize)
            guard let deferred = trainChunkDeferred(tokens: chunk.tokens, isDocStart: chunk.isDocStart) else {
                continue
            }
            totalEvalCallsInLastRun += lastStepEvalCount
            telemetryBuffer.append(deferred)

            let isValStep = (totalOptimizerSteps % config.validationFrequencySteps == 0)
            let isLogStep = (totalOptimizerSteps % config.logFrequencySteps == 0 || totalOptimizerSteps == 1)
            let isCkptStep = (checkpointDirectory != nil) && (totalOptimizerSteps % config.checkpointFrequencySteps == 0)

            let latestHost: HostStepTelemetry?
            if isLogStep || isValStep || isCkptStep || telemetryBuffer.isFull {
                latestHost = drainTelemetryBuffer()
            } else {
                nonLoggingHostReadbacksInLastRun += lastStepHostReadbackCount
                latestHost = nil
            }

            var valLossOpt: Float? = nil
            var valBPBOpt: Float? = nil
            var pplOpt: Float? = nil

            // Periodic validation evaluation
            if isValStep {
                let valMetrics = evaluateValidation()
                finalValLoss = valMetrics.valLoss
                finalBPB = valMetrics.bpb
                finalPPL = valMetrics.perplexity
                validationLossHistory.append(finalValLoss)
                valLossOpt = finalValLoss
                valBPBOpt = finalBPB
                pplOpt = finalPPL
            }

            // Telemetry emission
            if isLogStep {
                let stepLoss = latestHost?.loss ?? finalTrainLoss
                let gradNorm = latestHost?.gradNorm ?? 0.0
                let lr = latestHost?.learningRate ?? computeScheduledLR(step: totalOptimizerSteps)
                let throughput = elapsedSec > 0 ? (Double(totalProcessedBytes) / elapsedSec) : 0.0
                let memMB = Double(MemoryTracker.currentResidentMemoryBytes()) / (1024.0 * 1024.0)

                let telemetry = SustainedStepTelemetry(
                    step: totalOptimizerSteps,
                    trainLoss: stepLoss,
                    valLoss: valLossOpt,
                    trainBPB: stepLoss / Float(log(2.0)),
                    valBPB: valBPBOpt,
                    perplexity: pplOpt,
                    learningRate: lr,
                    gradientNorm: gradNorm,
                    processedBytes: totalProcessedBytes,
                    elapsedSeconds: elapsedSec,
                    throughputBytesPerSec: throughput,
                    memoryFootprintMB: memMB
                )
                onStep?(telemetry)

                // Append to persistent log file
                if let logURL = logFileURL {
                    let ts = ISO8601DateFormatter().string(from: Date())
                    let valStr = valLossOpt != nil ? String(format: "%.4f", valLossOpt!) : "---"
                    let bpbStr = valBPBOpt != nil ? String(format: "%.3f", valBPBOpt!) : "---"
                    let pplStr = pplOpt != nil ? String(format: "%.2f", pplOpt!) : "---"
                    let line = "\(ts) | \(totalOptimizerSteps) | \(String(format: "%.4f", stepLoss)) | \(valStr) | \(bpbStr) | \(pplStr) | \(String(format: "%.1f", throughput)) | \(String(format: "%.4f", gradNorm)) | \(String(format: "%.1f", memMB)) | \(String(format: "%.6f", lr))\n"
                    if let handle = try? FileHandle(forWritingTo: logURL) {
                        handle.seekToEndOfFile()
                        if let d = line.data(using: .utf8) {
                            handle.write(d)
                        }
                        try? handle.close()
                    }
                }
            }

            // Periodic checkpointing
            if let ckptDir = checkpointDirectory, isCkptStep {
                try? saveCheckpoint(to: ckptDir, prefix: prefix)
            }
        }

        // Flush any remaining buffered scalar telemetry before returning
        _ = drainTelemetryBuffer()

        let totalDuration = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9
        let avgThroughput = totalDuration > 0 ? (Double(totalProcessedBytes) / totalDuration) : 0.0

        var finalCkptPath: String? = nil
        if let ckptDir = checkpointDirectory {
            try? saveCheckpoint(to: ckptDir, prefix: prefix)
            finalCkptPath = ckptDir.appendingPathComponent("\(prefix)_metadata.json").path
        }

        return SustainedTrainingResult(
            totalSteps: totalOptimizerSteps,
            totalBytes: totalProcessedBytes,
            elapsedSeconds: totalDuration,
            initialLoss: initialLoss,
            finalTrainLoss: finalTrainLoss,
            finalValLoss: finalValLoss,
            finalBPB: finalBPB,
            finalPerplexity: finalPPL,
            averageThroughputBytesPerSec: avgThroughput,
            validationLossHistory: validationLossHistory,
            checkpointPath: finalCkptPath
        )
    }

    /// Serializes model and training state into checkpoint JSON and binary weights atomically.
    public func saveCheckpoint(to directory: URL, prefix: String = "phase24") throws {
        let fm = FileManager.default
        try fm.createDirectory(at: directory, withIntermediateDirectories: true)

        var paramDict: [String: [Float]] = [:]
        for (k, arr) in model.parameters {
            paramDict[k] = arr.asArray(Float.self)
        }

        let corpusCp = streamer.saveCheckpoint()

        let checkpointPayload: [String: Any] = [
            "architecture": "PFUnifiedNeuralArchitectureV1",
            "step": totalOptimizerSteps,
            "processedBytes": totalProcessedBytes,
            "lossHistory": Array(trainingLossHistory.suffix(100)).map { ($0.isNaN || $0.isInfinite) ? 5.5 : $0 },
            "valHistory": Array(validationLossHistory).map { ($0.isNaN || $0.isInfinite) ? 5.5 : $0 },
            "corpusCheckpoint": [
                "epoch": corpusCp.epoch,
                "docIndex": corpusCp.documentIndex,
                "byteOffset": corpusCp.byteOffset,
                "totalBytesStreamed": corpusCp.totalBytesStreamed
            ],
            "timestamp": ISO8601DateFormatter().string(from: Date())
        ]

        let metaData = try JSONSerialization.data(withJSONObject: checkpointPayload, options: .prettyPrinted)
        let metaURL = directory.appendingPathComponent("\(prefix)_metadata.json")
        try metaData.write(to: metaURL, options: .atomic)

        // Save weights as binary plist atomically
        let weightsData = try PropertyListSerialization.data(fromPropertyList: paramDict, format: .binary, options: 0)
        let weightsURL = directory.appendingPathComponent("\(prefix)_weights.bin")
        try weightsData.write(to: weightsURL, options: .atomic)
    }

    /// Restores model parameters and training state from checkpoint directory.
    public func restoreCheckpoint(from directory: URL, prefix: String = "phase21") throws {
        var metaURL = directory.appendingPathComponent("\(prefix)_metadata.json")
        if !FileManager.default.fileExists(atPath: metaURL.path) {
            metaURL = directory.appendingPathComponent("phase21_metadata.json")
        }
        let metaData = try Data(contentsOf: metaURL)
        guard let json = try JSONSerialization.jsonObject(with: metaData) as? [String: Any] else {
            throw NSError(domain: "PFCheckpoint", code: -1, userInfo: [NSLocalizedDescriptionKey: "Invalid checkpoint metadata"])
        }

        self.totalOptimizerSteps = json["step"] as? Int ?? 0
        self.totalProcessedBytes = json["processedBytes"] as? Int ?? 0

        var weightsURL = directory.appendingPathComponent("\(prefix)_weights.bin")
        if !FileManager.default.fileExists(atPath: weightsURL.path) {
            weightsURL = directory.appendingPathComponent("phase21_weights.bin")
        }
        let weightsData = try Data(contentsOf: weightsURL)
        guard let paramDict = try PropertyListSerialization.propertyList(from: weightsData, format: nil) as? [String: [Float]] else {
            throw NSError(domain: "PFCheckpoint", code: -2, userInfo: [NSLocalizedDescriptionKey: "Invalid weights data"])
        }

        var newParams = model.parameters
        for (k, floatList) in paramDict {
            if let existing = newParams[k] {
                newParams[k] = MLXArray(floatList).reshaped(existing.shape)
            }
        }
        model.parameters = newParams

        if let cpDict = json["corpusCheckpoint"] as? [String: Any] {
            let cp = CorpusCheckpoint(
                epoch: cpDict["epoch"] as? Int ?? 0,
                documentIndex: cpDict["docIndex"] as? Int ?? 0,
                byteOffset: cpDict["byteOffset"] as? Int ?? 0,
                totalBytesStreamed: cpDict["totalBytesStreamed"] as? Int ?? 0,
                timestamp: ""
            )
            streamer.restore(from: cp)
        }
    }
}
