import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

/// Result record for a single synchronization strategy in the fused-step benchmark.
public struct FusedStepBenchmarkModeResult: Codable, Sendable {
    public let modelName: String
    public let modeName: String
    public let steps: Int
    public let sequenceLength: Int
    public let totalDurationSeconds: Double
    public let meanStepLatencyMs: Double
    public let throughputBytesPerSec: Double
    public let peakGPUMemoryMB: Double
    public let finalLoss: Float
}

/// Before-and-after benchmark comparing:
/// 1. Baseline O(P) per-tensor syncs (`computeGlobalNorm` + `clipGradients` + per-tensor `eval`),
/// 2. Batched per-step syncs (GPU clipping + batched AdamW + per-step `.item(Float.self)`), and
/// 3. Fused deferred-telemetry steps (`TrainingStepPipeline` + `DeferredTelemetryBuffer`, 1 eval/step, 0 non-logging host readbacks)
/// over 100 steps on `PFUnifiedNeuralArchitectureV1` and `PFParallelState50M`.
public struct FusedStepBenchmark: Sendable {
    public init() {}

    /// Runs the 3-mode comparison over `steps` iterations on `PFUnifiedNeuralArchitectureV1`.
    public static func benchmarkUnifiedArchitectureV1(
        steps: Int = 100,
        sequenceLength: Int = 64,
        logFrequencySteps: Int = 25,
        embeddingDim: Int = 256,
        stage1Dim: Int = 192,
        stage2Dim: Int = 288,
        stage3Dim: Int = 384
    ) -> [FusedStepBenchmarkModeResult] {
        let tokenIds: [Int32] = (0..<sequenceLength).map { Int32(($0 * 17 + 41) % 256) }
        let tokensArr = MLXArray(tokenIds).reshaped([1, sequenceLength])
        eval(tokensArr)

        var results: [FusedStepBenchmarkModeResult] = []

        // Mode 1: Baseline O(P) per-tensor syncs
        do {
            let model = PFUnifiedNeuralArchitectureV1(
                vocabSize: 264,
                embeddingDim: embeddingDim,
                stage1Dim: stage1Dim,
                stage2Dim: stage2Dim,
                stage3Dim: stage3Dim
            )
            let opt = AdamWOptimizer(learningRate: 5e-4, weightDecay: 1e-4)
            let t0 = DispatchTime.now().uptimeNanoseconds
            var lastLoss: Float = 0.0

            for _ in 0..<steps {
                let paramKeys = Array(model.parameters.keys).sorted()
                let paramValues = paramKeys.map { model.parameters[$0]! }
                let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                    var d: [String: MLXArray] = [:]
                    for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                    model.parameters = d
                    let (loss, _) = model.loss(tokens: tokensArr, initialState: nil, isDocumentStart: true)
                    return [loss]
                }, argumentNumbers: Array(0..<paramValues.count))
                let (lossArr, grads) = vg(paramValues)
                lastLoss = lossArr[0].item(Float.self)

                // Simulate legacy O(P) per-tensor syncs
                var normSq: Float = 0.0
                var gradDict: [String: MLXArray] = [:]
                for (i, k) in paramKeys.enumerated() {
                    let g = grads[i]
                    gradDict[k] = g
                    normSq += (g * g).sum().item(Float.self)
                }
                let gNorm = sqrt(normSq)
                let scale = gNorm > 1.0 ? (1.0 / gNorm) : 1.0
                var curP = model.parameters
                for (k, g) in gradDict {
                    gradDict[k] = g * MLXArray(scale)
                }
                opt.update(parameters: &curP, gradients: gradDict)
                for (_, v) in curP { eval(v) }
                model.parameters = curP
            }

            let elapsedSec = max(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9, 1e-6)
            let peakMB = Double(MLX.Memory.peakMemory) / (1024.0 * 1024.0)
            results.append(FusedStepBenchmarkModeResult(
                modelName: "PFUnifiedNeuralArchitectureV1",
                modeName: "baseline_O_P_syncs",
                steps: steps,
                sequenceLength: sequenceLength,
                totalDurationSeconds: elapsedSec,
                meanStepLatencyMs: (elapsedSec * 1000.0) / Double(max(1, steps)),
                throughputBytesPerSec: Double(steps * sequenceLength) / elapsedSec,
                peakGPUMemoryMB: peakMB,
                finalLoss: lastLoss
            ))
        }

        // Mode 2: Batched per-step syncs (1 eval + per-step host readback)
        do {
            let model = PFUnifiedNeuralArchitectureV1(
                vocabSize: 264,
                embeddingDim: embeddingDim,
                stage1Dim: stage1Dim,
                stage2Dim: stage2Dim,
                stage3Dim: stage3Dim
            )
            let opt = AdamWOptimizer(learningRate: 5e-4, weightDecay: 1e-4)
            let t0 = DispatchTime.now().uptimeNanoseconds
            var lastLoss: Float = 0.0

            for step in 1...steps {
                let paramKeys = Array(model.parameters.keys).sorted()
                let paramValues = paramKeys.map { model.parameters[$0]! }
                let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                    var d: [String: MLXArray] = [:]
                    for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                    model.parameters = d
                    let (loss, _) = model.loss(tokens: tokensArr, initialState: nil, isDocumentStart: true)
                    return [loss]
                }, argumentNumbers: Array(0..<paramValues.count))
                let (lossArr, grads) = vg(paramValues)
                var gradDict: [String: MLXArray] = [:]
                for (i, k) in paramKeys.enumerated() { gradDict[k] = grads[i] }

                let output = TrainingStepPipeline.executeStep(
                    parameters: model.parameters,
                    gradients: gradDict,
                    lossTensor: lossArr[0],
                    optimizer: .adamW(opt),
                    maxGradNorm: 1.0,
                    stepIndex: step,
                    learningRate: 5e-4,
                    processedBytes: sequenceLength
                )
                model.parameters = output.updatedParameters
                lastLoss = output.metrics.readHostScalars().loss
            }

            let elapsedSec = max(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9, 1e-6)
            let peakMB = Double(MLX.Memory.peakMemory) / (1024.0 * 1024.0)
            results.append(FusedStepBenchmarkModeResult(
                modelName: "PFUnifiedNeuralArchitectureV1",
                modeName: "batched_per_step_sync",
                steps: steps,
                sequenceLength: sequenceLength,
                totalDurationSeconds: elapsedSec,
                meanStepLatencyMs: (elapsedSec * 1000.0) / Double(max(1, steps)),
                throughputBytesPerSec: Double(steps * sequenceLength) / elapsedSec,
                peakGPUMemoryMB: peakMB,
                finalLoss: lastLoss
            ))
        }

        // Mode 3: Fused deferred-telemetry steps (1 eval/step, 0 host readbacks on non-logging steps)
        do {
            let model = PFUnifiedNeuralArchitectureV1(
                vocabSize: 264,
                embeddingDim: embeddingDim,
                stage1Dim: stage1Dim,
                stage2Dim: stage2Dim,
                stage3Dim: stage3Dim
            )
            let opt = AdamWOptimizer(learningRate: 5e-4, weightDecay: 1e-4)
            let buffer = DeferredTelemetryBuffer(maxBufferedSteps: min(32, max(1, logFrequencySteps)))
            let t0 = DispatchTime.now().uptimeNanoseconds
            var lastLoss: Float = 0.0

            for step in 1...steps {
                let paramKeys = Array(model.parameters.keys).sorted()
                let paramValues = paramKeys.map { model.parameters[$0]! }
                let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                    var d: [String: MLXArray] = [:]
                    for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                    model.parameters = d
                    let (loss, _) = model.loss(tokens: tokensArr, initialState: nil, isDocumentStart: true)
                    return [loss]
                }, argumentNumbers: Array(0..<paramValues.count))
                let (lossArr, grads) = vg(paramValues)
                var gradDict: [String: MLXArray] = [:]
                for (i, k) in paramKeys.enumerated() { gradDict[k] = grads[i] }

                let output = TrainingStepPipeline.executeStep(
                    parameters: model.parameters,
                    gradients: gradDict,
                    lossTensor: lossArr[0],
                    optimizer: .adamW(opt),
                    maxGradNorm: 1.0,
                    stepIndex: step,
                    learningRate: 5e-4,
                    processedBytes: sequenceLength
                )
                model.parameters = output.updatedParameters
                buffer.append(output.metrics)
                if step % max(1, logFrequencySteps) == 0 || buffer.isFull {
                    if let latest = buffer.flush().last {
                        lastLoss = latest.loss
                    }
                }
            }
            if let latest = buffer.flush().last {
                lastLoss = latest.loss
            }

            let elapsedSec = max(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9, 1e-6)
            let peakMB = Double(MLX.Memory.peakMemory) / (1024.0 * 1024.0)
            results.append(FusedStepBenchmarkModeResult(
                modelName: "PFUnifiedNeuralArchitectureV1",
                modeName: "fused_deferred_telemetry",
                steps: steps,
                sequenceLength: sequenceLength,
                totalDurationSeconds: elapsedSec,
                meanStepLatencyMs: (elapsedSec * 1000.0) / Double(max(1, steps)),
                throughputBytesPerSec: Double(steps * sequenceLength) / elapsedSec,
                peakGPUMemoryMB: peakMB,
                finalLoss: lastLoss
            ))
        }

        return results
    }

    /// Runs the batched vs fused deferred-telemetry comparison over `steps` iterations on `PFParallelState50M`.
    public static func benchmarkParallelState50M(
        steps: Int = 100,
        sequenceLength: Int = 64,
        logFrequencySteps: Int = 25
    ) -> [FusedStepBenchmarkModeResult] {
        let inTokens: [Int32] = (0..<sequenceLength).map { Int32(($0 * 13 + 7) % 256) }
        let tgtTokens: [Int32] = (1...(sequenceLength)).map { Int32(($0 * 13 + 7) % 256) }
        let inputs = MLXArray(inTokens).reshaped([1, sequenceLength])
        let targets = MLXArray(tgtTokens).reshaped([1, sequenceLength])
        eval(inputs, targets)

        var results: [FusedStepBenchmarkModeResult] = []

        // Batched per-step sync via synchronous trainStep
        do {
            let model = PFParallelState50M()
            let trainer = ParallelState50MTrainer(model: model)
            var states: [MLXArray]? = nil
            let t0 = DispatchTime.now().uptimeNanoseconds
            var lastLoss: Float = 0.0

            for _ in 0..<steps {
                let (loss, _) = trainer.trainStep(inputs: inputs, targets: targets, states: &states)
                lastLoss = loss
            }

            let elapsedSec = max(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9, 1e-6)
            let peakMB = Double(MLX.Memory.peakMemory) / (1024.0 * 1024.0)
            results.append(FusedStepBenchmarkModeResult(
                modelName: "PFParallelState50M",
                modeName: "batched_per_step_sync",
                steps: steps,
                sequenceLength: sequenceLength,
                totalDurationSeconds: elapsedSec,
                meanStepLatencyMs: (elapsedSec * 1000.0) / Double(max(1, steps)),
                throughputBytesPerSec: Double(steps * sequenceLength) / elapsedSec,
                peakGPUMemoryMB: peakMB,
                finalLoss: lastLoss
            ))
        }

        // Fused deferred-telemetry via trainStepDeferred + DeferredTelemetryBuffer
        do {
            let model = PFParallelState50M()
            let trainer = ParallelState50MTrainer(model: model)
            var states: [MLXArray]? = nil
            let buffer = DeferredTelemetryBuffer(maxBufferedSteps: min(32, max(1, logFrequencySteps)))
            let t0 = DispatchTime.now().uptimeNanoseconds
            var lastLoss: Float = 0.0

            for step in 1...steps {
                let m = trainer.trainStepDeferred(inputs: inputs, targets: targets, states: &states, computeUpdateNorm: false)
                buffer.append(m)
                if step % max(1, logFrequencySteps) == 0 || buffer.isFull {
                    if let latest = buffer.flush().last {
                        lastLoss = latest.loss
                    }
                }
            }
            if let latest = buffer.flush().last {
                lastLoss = latest.loss
            }

            let elapsedSec = max(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9, 1e-6)
            let peakMB = Double(MLX.Memory.peakMemory) / (1024.0 * 1024.0)
            results.append(FusedStepBenchmarkModeResult(
                modelName: "PFParallelState50M",
                modeName: "fused_deferred_telemetry",
                steps: steps,
                sequenceLength: sequenceLength,
                totalDurationSeconds: elapsedSec,
                meanStepLatencyMs: (elapsedSec * 1000.0) / Double(max(1, steps)),
                throughputBytesPerSec: Double(steps * sequenceLength) / elapsedSec,
                peakGPUMemoryMB: peakMB,
                finalLoss: lastLoss
            ))
        }

        return results
    }
}
