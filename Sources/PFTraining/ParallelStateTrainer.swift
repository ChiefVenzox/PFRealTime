import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// High-throughput training orchestrator for PFParallelState using O(log T) parallel scan on Metal.
public final class ParallelStateTrainer: @unchecked Sendable {
    public let model: PFParallelState
    public let config: TrainingConfiguration
    public let optimizer: AdamWOptimizer

    public init(model: PFParallelState, config: TrainingConfiguration = TrainingConfiguration()) {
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
        mask: MLXArray? = nil,
        state: inout MLXArray?,
        computeUpdateNorm: Bool = false
    ) -> DeferredStepMetrics {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }
        let sIn = state.map { stopGradient($0) }
        let smoothEps = config.labelSmoothing
        let mIn = mask
        var capturedFinalState: MLXArray? = nil

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            pDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                pDict[k] = params[i]
            }
            self.model.parameters = pDict

            let (logits, finalS) = self.model.forwardParallelScan(tokens: inputs, initialState: sIn)
            capturedFinalState = finalS
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(targets, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)

            let ceLoss: MLXArray
            let uniformLoss: MLXArray
            if let m = mIn {
                let maskSum = sum(m) + MLXArray(Float(1e-8))
                ceLoss = -sum(targetLogProbs * m) / maskSum
                uniformLoss = -sum(mean(logProbs, axis: -1) * m) / maskSum
            } else {
                ceLoss = -mean(targetLogProbs)
                uniformLoss = -mean(logProbs)
            }

            let totalLoss: MLXArray
            if smoothEps > 0 {
                let epsArr = MLXArray(smoothEps)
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

        let nextStates: [MLXArray] = capturedFinalState.map { [$0] } ?? []
        let prevStates: [MLXArray]? = (capturedFinalState != nil && sIn != nil) ? [sIn!] : nil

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
        if let newState = output.evaluatedStates.first {
            state = newState
        }

        return output.metrics
    }

    /// Single TBPTT training step using O(log T) associative parallel prefix scan with optional loss masking and label smoothing.
    public func trainStep(
        inputs: MLXArray,
        targets: MLXArray,
        mask: MLXArray? = nil,
        state: inout MLXArray?
    ) -> (loss: Float, updateNorm: Float) {
        let metrics = trainStepDeferred(
            inputs: inputs,
            targets: targets,
            mask: mask,
            state: &state,
            computeUpdateNorm: true
        )
        let host = metrics.readHostScalars()
        return (host.loss, host.updateNorm ?? 0.0)
    }

    /// Evaluates model on a sequence of tokens without gradient tracking.
    public func evaluate(tokens: [Int], chunkLength: Int = 64) -> (loss: Float, bpc: Float, perplexity: Float, accuracy: Float) {
        let (loss, bpc, ppl, acc, _, _) = evaluateCalibrated(tokens: tokens, chunkLength: chunkLength, temperature: 1.0)
        return (loss, bpc, ppl, acc)
    }

    /// Evaluates model on a sequence of tokens with temperature scaling, entropy tracking, loss masking, and Expected Calibration Error (ECE).
    public func evaluateCalibrated(
        tokens: [Int],
        chunkLength: Int = 64,
        temperature: Float = 1.0,
        tokenMask: [Float]? = nil
    ) -> (loss: Float, bpc: Float, perplexity: Float, accuracy: Float, ece: Float, meanEntropy: Float) {
        guard tokens.count >= chunkLength + 1 else {
            return (0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        }

        var totalLoss: Float = 0.0
        var totalTokens = 0
        var correctTokens = 0
        var state: MLXArray? = nil
        var entropySum: Float = 0.0

        // ECE bins: 10 bins between [0.0, 1.0]
        var binConfSum = [Float](repeating: 0.0, count: 10)
        var binAccCount = [Int](repeating: 0, count: 10)
        var binTotalCount = [Int](repeating: 0, count: 10)

        let stride = chunkLength
        let numChunks = (tokens.count - 1) / stride
        let tempArr = MLXArray(max(temperature, 1e-4))

        for c in 0..<numChunks {
            let start = c * stride
            let inpSlice = Array(tokens[start..<(start + chunkLength)].map { Int32($0) })
            let tgtSlice = Array(tokens[(start + 1)..<(start + chunkLength + 1)].map { Int32($0) })

            let inp = MLXArray(inpSlice).reshaped([1, chunkLength])
            let tgt = MLXArray(tgtSlice).reshaped([1, chunkLength])

            let (rawLogits, nextS) = model.forwardParallelScan(tokens: inp, initialState: state)
            eval(rawLogits, nextS)
            state = nextS

            let scaledLogits = rawLogits / tempArr
            let logProbs = scaledLogits - logSumExp(scaledLogits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(tgt, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            eval(targetLogProbs)
            let targetLogProbsFlat = targetLogProbs.squeezed(axis: 0).asArray(Float.self)

            // Compute probabilities for calibration and entropy
            let probs = softmax(scaledLogits, axis: -1)
            eval(probs)
            let probsFlat = probs.squeezed(axis: 0).asArray(Float.self)
            let V = model.vocabSize

            let preds = argMax(scaledLogits, axis: -1).asArray(Int32.self)

            for i in 0..<chunkLength {
                let tokIdx = start + 1 + i
                let m = (tokenMask != nil && tokIdx < tokenMask!.count) ? tokenMask![tokIdx] : Float(1.0)
                guard m > 0 else { continue }

                let chunkLoss = -targetLogProbsFlat[i]
                totalLoss += chunkLoss
                totalTokens += 1

                let isCorrect = (preds[i] == tgtSlice[i])
                if isCorrect { correctTokens += 1 }

                // Top prediction probability (confidence)
                var maxP: Float = 0.0
                var ent: Float = 0.0
                for v in 0..<V {
                    let p = probsFlat[i * V + v]
                    if p > maxP { maxP = p }
                    if p > 1e-8 { ent -= p * log(p) }
                }
                entropySum += ent

                // Place into ECE bin
                let binIdx = min(9, max(0, Int(maxP * 10.0)))
                binConfSum[binIdx] += maxP
                binTotalCount[binIdx] += 1
                if isCorrect { binAccCount[binIdx] += 1 }
            }
        }

        let avgLoss = totalLoss / Float(max(totalTokens, 1))
        let bpc = avgLoss / Float(log(2.0))
        let ppl = exp(min(avgLoss, 30.0))
        let acc = Float(correctTokens) / Float(max(totalTokens, 1))
        let meanEnt = entropySum / Float(max(totalTokens, 1))

        // Compute ECE
        var ece: Float = 0.0
        let N = Float(max(totalTokens, 1))
        for b in 0..<10 {
            let count = binTotalCount[b]
            guard count > 0 else { continue }
            let binAcc = Float(binAccCount[b]) / Float(count)
            let binConf = binConfSum[b] / Float(count)
            ece += (Float(count) / N) * abs(binAcc - binConf)
        }

        return (avgLoss, bpc, ppl, acc, ece, meanEnt)
    }
}
