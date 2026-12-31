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

    /// Executes one single bounded training step with detailed profiling.
    public func trainStepProfiled(
        inputs: MLXArray,  // [1, seqLen]
        targets: MLXArray  // [1, seqLen]
    ) -> (loss: Float, updateNorm: Float, forwardBackwardDurationMs: Double, optimizerDurationMs: Double) {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }
        let smoothEps = config.labelSmoothing

        let t0 = CFAbsoluteTimeGetCurrent()
        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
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

        var gradDict = [String: MLXArray]()
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradArr[i]
        }

        let (clippedGrads, globalNormTensor) = GradientEngine.clipGradientsGPU(
            gradDict,
            maxNorm: config.gradientClipNorm
        )
        eval(lossArr[0], globalNormTensor)
        let t1 = CFAbsoluteTimeGetCurrent()
        let fwdBwdMs = (t1 - t0) * 1000.0

        let lossVal = lossArr[0].item(Float.self)
        let rawNorm = globalNormTensor.item(Float.self)
        let updateNorm: Float
        if !rawNorm.isFinite {
            updateNorm = 0.0
        } else if config.gradientClipNorm > 0 && rawNorm > config.gradientClipNorm {
            updateNorm = config.gradientClipNorm
        } else {
            updateNorm = rawNorm
        }

        let t2 = CFAbsoluteTimeGetCurrent()
        var currentP = model.parameters
        if let opt = adamwOptimizer {
            opt.update(parameters: &currentP, gradients: clippedGrads)
        } else if let memOpt = memoryOptimizer {
            memOpt.update(parameters: &currentP, gradients: clippedGrads)
        }
        model.parameters = currentP
        let t3 = CFAbsoluteTimeGetCurrent()
        let optMs = (t3 - t2) * 1000.0

        return (lossVal, updateNorm, fwdBwdMs, optMs)
    }
}
