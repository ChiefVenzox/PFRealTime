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

    /// Fused deferred-telemetry TBPTT step with 1 step-end `eval()` and 0 `.item(Float.self)` host readbacks.
    public func trainStepDeferred(
        inputs: MLXArray,
        targets: MLXArray,
        states: inout [MLXArray]?,
        computeUpdateNorm: Bool = false
    ) -> DeferredStepMetrics {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }
        let sIn = states?.map { stopGradient($0) }
        let smoothEps = config.labelSmoothing
        var capturedFinalStates: [MLXArray]? = nil

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            pDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                pDict[k] = params[i]
            }
            self.model.parameters = pDict

            let (logits, finalS) = self.model.forward(tokens: inputs, initialStates: sIn)
            capturedFinalStates = finalS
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

        let nextStates = capturedFinalStates ?? []
        let prevStates: [MLXArray]? = (sIn?.count == nextStates.count) ? sIn : nil

        let output = TrainingStepPipeline.executeStep(
            parameters: model.parameters,
            gradients: gradDict,
            lossTensor: lossArr[0],
            optimizer: .adamW(optimizer),
            maxGradNorm: config.gradientClipNorm,
            stepIndex: optimizer.stepCount + 1,
            learningRate: optimizer.learningRate,
            processedBytes: inputs.dim(0) * inputs.dim(1),
            computeUpdateNorm: computeUpdateNorm,
            nextStates: nextStates,
            previousStates: prevStates
        )

        model.parameters = output.updatedParameters
        if !output.evaluatedStates.isEmpty {
            states = output.evaluatedStates
        }

        return output.metrics
    }

    /// Single TBPTT training step using associative parallel prefix scan across 24 layers.
    public func trainStep(
        inputs: MLXArray,
        targets: MLXArray,
        states: inout [MLXArray]?
    ) -> (loss: Float, updateNorm: Float) {
        let metrics = trainStepDeferred(
            inputs: inputs,
            targets: targets,
            states: &states,
            computeUpdateNorm: true
        )
        let host = metrics.readHostScalars()
        return (host.loss, host.updateNorm ?? 0.0)
    }
}
