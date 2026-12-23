import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// High-throughput training orchestrator for PFParallelState500M (510.78M parameters) on Apple Metal GPU.
public final class ParallelState500MTrainer: @unchecked Sendable {
    public let model: PFParallelState500M
    public let config: TrainingConfiguration
    public let optimizer: AdamWOptimizer

    public init(model: PFParallelState500M, config: TrainingConfiguration = TrainingConfiguration()) {
        self.model = model
        self.config = config
        self.optimizer = AdamWOptimizer(
            learningRate: config.learningRate,
            weightDecay: config.weightDecay
        )
    }

    /// Single TBPTT training step using associative parallel prefix scan across 24 layers.
    public func trainStep(
        inputs: MLXArray,
        targets: MLXArray,
        states: inout [MLXArray]?
    ) -> (loss: Float, updateNorm: Float) {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }
        let sIn = states
        let smoothEps = config.labelSmoothing

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() {
                pDict[k] = params[i]
            }
            self.model.parameters = pDict

            let (logits, _) = self.model.forward(tokens: inputs, initialStates: sIn)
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

        // Advance state forward
        let (_, finalStates) = model.forward(tokens: inputs, initialStates: states)
        eval([lossArr[0]] + finalStates)
        let lossVal = lossArr[0].item(Float.self)
        states = finalStates

        // Map gradients to dictionary
        var gradDict = [String: MLXArray]()
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradArr[i]
        }

        // Apply GPU-resident gradient clipping
        let (clippedGrads, _) = GradientEngine.clipGradientsGPU(gradDict, maxNorm: config.gradientClipNorm)

        // Optimizer update
        let oldParams = model.parameters
        var currentParams = model.parameters
        optimizer.update(parameters: &currentParams, gradients: clippedGrads)
        model.parameters = currentParams

        let updateNorm = GradientEngine.computeUpdateNorm(oldParams: oldParams, newParams: currentParams)
        return (lossVal, updateNorm)
    }
}
