import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Bounded Native Apple Metal GPU Training Engine for PFParallelState1B with FP32 AdamW and 8-bit Quantized Optimizer support.
public final class ParallelState1BTrainer: @unchecked Sendable {
    public let model: PFParallelState1B
    public let adamwOptimizer: AdamWOptimizer?
    public let memoryOptimizer: PFMemoryOptimizer?
    public let config: TrainingConfiguration
    public let useQuantizedOptimizer: Bool

    public init(
        model: PFParallelState1B,
        config: TrainingConfiguration = TrainingConfiguration(learningRate: 1e-4, labelSmoothing: 0.05),
        useQuantizedOptimizer: Bool = true
    ) {
        self.model = model
        self.config = config
        self.useQuantizedOptimizer = useQuantizedOptimizer

        if useQuantizedOptimizer {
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

    /// Standard trainStep for backward compatibility.
    public func trainStep(
        inputs: MLXArray,
        targets: MLXArray
    ) -> (loss: Float, updateNorm: Float) {
        let (loss, norm, _, _) = trainStepProfiled(inputs: inputs, targets: targets)
        return (loss, norm)
    }

    /// Fused deferred-telemetry training step with 1 step-end `eval()` and 0 `.item(Float.self)` host readbacks
    /// (for FP32 AdamW) and GPU-batched clipping/norm reductions (for 8-bit `PFMemoryOptimizer`).
    public func trainStepDeferred(
        inputs: MLXArray,  // [1, seqLen]
        targets: MLXArray, // [1, seqLen]
        computeUpdateNorm: Bool = false
    ) -> (metrics: DeferredStepMetrics, forwardBackwardDurationMs: Double, optimizerDurationMs: Double) {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }
        let smoothEps = config.labelSmoothing

        let t0 = CFAbsoluteTimeGetCurrent()
        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            pDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                pDict[k] = params[i]
            }
            self.model.parameters = pDict

            let (logits, _) = self.model.forwardParallelScan(tokens: inputs)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(targets, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let ceLoss = -mean(targetLogProbs)

            let totalLoss: MLXArray
            if smoothEps > 0 {
                let epsArr = MLXArray(smoothEps)
                let uniformLoss = -mean(logProbs)
                totalLoss = ((MLXArray(Float(1.0)) - epsArr) * ceLoss) + (epsArr * uniformLoss)
            } else {
                totalLoss = ceLoss
            }
            return [totalLoss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (lossArr, gradArr) = lossAndGradFn(paramValues)
        let t1 = CFAbsoluteTimeGetCurrent()
        let fwdBwdMs = (t1 - t0) * 1000.0

        var gradDict = [String: MLXArray]()
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradArr[i]
        }

        let t2 = CFAbsoluteTimeGetCurrent()
        let metrics: DeferredStepMetrics
        if let opt = adamwOptimizer {
            let output = TrainingStepPipeline.executeStep(
                parameters: model.parameters,
                gradients: gradDict,
                lossTensor: lossArr[0],
                optimizer: .adamW(opt),
                maxGradNorm: config.gradientClipNorm,
                stepIndex: opt.stepCount + 1,
                learningRate: opt.learningRate,
                processedBytes: inputs.dim(0) * inputs.dim(1),
                computeUpdateNorm: computeUpdateNorm
            )
            model.parameters = output.updatedParameters
            metrics = output.metrics
        } else if let memOpt = memoryOptimizer {
            let (clippedGrads, globalNormTensor) = GradientEngine.clipGradientsGPU(
                gradDict,
                maxNorm: config.gradientClipNorm,
                finiteGuard: true
            )
            let finiteMask = GradientEngine.finiteMask(loss: lossArr[0], globalNorm: globalNormTensor)
            let oldParams = model.parameters
            var currentP = model.parameters
            memOpt.update(parameters: &currentP, gradients: clippedGrads)
            model.parameters = currentP
            let updateNormTensor: MLXArray? = computeUpdateNorm
                ? GradientEngine.computeUpdateNormGPU(oldParams: oldParams, newParams: currentP)
                : nil
            var toEval: [MLXArray] = Array(model.parameters.values)
            toEval.append(lossArr[0])
            toEval.append(globalNormTensor)
            toEval.append(finiteMask)
            if let u = updateNormTensor { toEval.append(u) }
            eval(toEval)
            metrics = DeferredStepMetrics(
                step: memOpt.stepCount,
                learningRate: memOpt.learningRate,
                processedBytes: inputs.dim(0) * inputs.dim(1),
                lossTensor: lossArr[0],
                gradNormTensor: globalNormTensor,
                updateNormTensor: updateNormTensor,
                finiteMaskTensor: finiteMask
            )
        } else {
            let globalNormTensor = GradientEngine.computeGlobalNormGPU(gradDict)
            let finiteMask = GradientEngine.finiteMask(loss: lossArr[0], globalNorm: globalNormTensor)
            eval(lossArr[0], globalNormTensor, finiteMask)
            metrics = DeferredStepMetrics(
                step: 0,
                learningRate: config.learningRate,
                processedBytes: inputs.dim(0) * inputs.dim(1),
                lossTensor: lossArr[0],
                gradNormTensor: globalNormTensor,
                updateNormTensor: nil,
                finiteMaskTensor: finiteMask
            )
        }
        let t3 = CFAbsoluteTimeGetCurrent()
        let optMs = (t3 - t2) * 1000.0

        return (metrics: metrics, forwardBackwardDurationMs: fwdBwdMs, optimizerDurationMs: optMs)
    }

    /// Executes one single bounded training step with detailed profiling.
    public func trainStepProfiled(
        inputs: MLXArray,  // [1, seqLen]
        targets: MLXArray  // [1, seqLen]
    ) -> (loss: Float, updateNorm: Float, forwardBackwardDurationMs: Double, optimizerDurationMs: Double) {
        let (metrics, fwdBwdMs, optMs) = trainStepDeferred(
            inputs: inputs,
            targets: targets,
            computeUpdateNorm: true
        )
        let host = metrics.readHostScalars()
        return (host.loss, host.updateNorm ?? host.gradNorm, fwdBwdMs, optMs)
    }
}
