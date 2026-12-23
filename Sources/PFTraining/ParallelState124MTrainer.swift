import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// High-throughput training orchestrator for PFParallelState124M using 12-layer associative parallel scan on Metal GPU.
public final class ParallelState124MTrainer: @unchecked Sendable {
    public let model: PFParallelState124M
    public let config: TrainingConfiguration
    public let optimizer: AdamWOptimizer

    public init(model: PFParallelState124M, config: TrainingConfiguration = TrainingConfiguration()) {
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
        var capturedFinalStates: [MLXArray]? = nil

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            pDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                pDict[k] = params[i]
            }
            self.model.parameters = pDict

            let (logits, finalS) = self.model.forwardParallelScan(tokens: inputs, initialStates: sIn)
            capturedFinalStates = finalS
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(targets, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let loss = -mean(targetLogProbs)
            return [loss]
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

    /// Single TBPTT training step using O(log T) associative parallel prefix scan across 12 layers.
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

    /// Evaluates model on a sequence of tokens without gradient tracking.
    public func evaluate(tokens: [Int], chunkLength: Int = 64) -> (loss: Float, bpc: Float, perplexity: Float, accuracy: Float) {
        guard tokens.count >= chunkLength + 1 else {
            return (0.0, 0.0, 1.0, 0.0)
        }

        var totalLoss: Float = 0.0
        var totalTokens = 0
        var correctTokens = 0
        var states: [MLXArray]? = nil

        let stride = chunkLength
        let numChunks = (tokens.count - 1) / stride

        for c in 0..<min(numChunks, 10) {
            let start = c * stride
            let inpSlice = Array(tokens[start..<(start + chunkLength)].map { Int32($0) })
            let tgtSlice = Array(tokens[(start + 1)..<(start + chunkLength + 1)].map { Int32($0) })

            let inp = MLXArray(inpSlice).reshaped([1, chunkLength])
            let tgt = MLXArray(tgtSlice).reshaped([1, chunkLength])

            let (logits, nextS) = model.forwardParallelScan(tokens: inp, initialStates: states)
            eval(logits)
            for s in nextS { eval(s) }
            states = nextS

            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(tgt, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let chunkLoss = -mean(targetLogProbs).item(Float.self)

            totalLoss += chunkLoss * Float(chunkLength)
            totalTokens += chunkLength

            let preds = argMax(logits, axis: -1).asArray(Int32.self)
            for i in 0..<chunkLength {
                if preds[i] == tgtSlice[i] {
                    correctTokens += 1
                }
            }
        }

        let avgLoss = totalLoss / Float(max(totalTokens, 1))
        let bpc = avgLoss / Float(log(2.0))
        let ppl = exp(min(avgLoss, 30.0))
        let acc = Float(correctTokens) / Float(max(totalTokens, 1))

        return (avgLoss, bpc, ppl, acc)
    }
}
