import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// AdamW optimizer state and update logic implemented from first principles.
public final class AdamWOptimizer: @unchecked Sendable {
    public var learningRate: Float
    public var beta1: Float
    public var beta2: Float
    public var eps: Float
    public var weightDecay: Float

    private var m: [String: MLXArray] = [:]
    private var v: [String: MLXArray] = [:]
    public private(set) var stepCount: Int = 0

    public var firstMoments: [String: MLXArray] {
        get { m }
        set { m = newValue }
    }
    public var secondMoments: [String: MLXArray] {
        get { v }
        set { v = newValue }
    }
    public func setStepCount(_ count: Int) {
        stepCount = count
    }

    public init(
        learningRate: Float = 1e-3,
        beta1: Float = 0.9,
        beta2: Float = 0.999,
        eps: Float = 1e-8,
        weightDecay: Float = 1e-4
    ) {
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weightDecay = weightDecay
    }

    /// Performs an optimization step given the model and parameter gradients.
    public func update(model: PFRealTimeModel, gradients: [String: MLXArray]) {
        var params = model.parameters
        update(parameters: &params, gradients: gradients)
        model.parameters = params
    }

    /// Generic optimization step updating any dictionary of parameter tensors.
    public func update(parameters: inout [String: MLXArray], gradients: [String: MLXArray]) {
        stepCount += 1

        let b1 = MLXArray(beta1)
        let oneMinusB1 = MLXArray(1.0 - beta1)
        let b2 = MLXArray(beta2)
        let oneMinusB2 = MLXArray(1.0 - beta2)
        let lr = MLXArray(learningRate)
        let wd = MLXArray(1.0 - learningRate * weightDecay)
        let epsilon = MLXArray(eps)

        // Bias correction factors
        let biasCorrection1 = MLXArray(1.0 - pow(beta1, Float(stepCount)))
        let biasCorrection2 = MLXArray(1.0 - pow(beta2, Float(stepCount)))

        var arraysToEvaluate: [MLXArray] = []
        arraysToEvaluate.reserveCapacity(gradients.count * 3)

        for (name, grad) in gradients {
            guard var theta = parameters[name] else { continue }

            // Retrieve or initialize moments
            let mPrev = m[name] ?? MLXArray.zeros(grad.shape)
            let vPrev = v[name] ?? MLXArray.zeros(grad.shape)

            // Update biased 1st moment: m_t = beta1 * m_{t-1} + (1 - beta1) * g
            let mNext = (b1 * mPrev) + (oneMinusB1 * grad)
            // Update biased 2nd moment: v_t = beta2 * v_{t-1} + (1 - beta2) * g^2
            let vNext = (b2 * vPrev) + (oneMinusB2 * (grad * grad))

            m[name] = mNext
            v[name] = vNext

            // Compute bias-corrected moments
            let mHat = mNext / biasCorrection1
            let vHat = vNext / biasCorrection2

            // Apply AdamW decoupled weight decay and moment step:
            // theta = theta * (1 - lr * wd) - lr * (mHat / (sqrt(vHat) + eps))
            let updateStep = lr * (mHat / (sqrt(vHat) + epsilon))
            theta = (theta * wd) - updateStep

            parameters[name] = theta
            arraysToEvaluate.append(theta)
            arraysToEvaluate.append(mNext)
            arraysToEvaluate.append(vNext)
        }

        if !arraysToEvaluate.isEmpty {
            eval(arraysToEvaluate)
        }
    }
}

/// Training orchestrator managing TBPTT, loss evaluation, and single-batch overfitting tests.
public final class Trainer: @unchecked Sendable {
    public let model: PFRealTimeModel
    public let config: TrainingConfiguration
    public let lossFn = CrossEntropyLoss()
    public let optimizer: AdamWOptimizer

    public init(model: PFRealTimeModel, config: TrainingConfiguration = TrainingConfiguration()) {
        self.model = model
        self.config = config
        self.optimizer = AdamWOptimizer(
            learningRate: config.learningRate,
            weightDecay: config.weightDecay
        )
    }

    /// Single TBPTT step: Computes gradients over (inputs, targets) and updates weights.
    public func trainStep(
        inputs: MLXArray,
        targets: MLXArray,
        state: inout NeuralState
    ) -> (loss: Float, updateNorm: Float) {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }

        // Local copy of persistent state tensor for autodiff closure
        let stateTensor = state.state
        let lastTs = state.lastTimestamp

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            // Reconstruct model parameter mapping
            var paramDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() {
                paramDict[k] = params[i]
            }
            self.model.parameters = paramDict

            let initialS = NeuralState(state: stateTensor, lastTimestamp: lastTs)
            let (logits, _) = self.model.forwardSequence(
                tokens: inputs,
                initialState: initialS
            )
            let loss = self.lossFn(logits: logits, targets: targets)
            return [loss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (lossArr, gradArr) = lossAndGradFn(paramValues)

        // Advance the persistent state forward using evaluated tensors
        let (_, finalState) = model.forwardSequence(tokens: inputs, initialState: state)
        eval(lossArr[0], finalState.state)
        let lossVal = lossArr[0].item(Float.self)
        state = finalState.detached()

        // Map gradients back to names
        var gradDict = [String: MLXArray]()
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradArr[i]
        }

        // Apply GPU-resident gradient clipping
        let (clippedGrads, _) = GradientEngine.clipGradientsGPU(gradDict, maxNorm: config.gradientClipNorm)

        // Snapshot parameters before update to verify change
        let oldParams = model.parameters
        optimizer.update(model: model, gradients: clippedGrads)
        let newParams = model.parameters

        let updateNorm = GradientEngine.computeUpdateNorm(oldParams: oldParams, newParams: newParams)
        return (lossVal, updateNorm)
    }

    /// Detailed TBPTT step returning gradient norms and per-layer gradient diagnostics.
    public func trainStepDetailed(
        inputs: MLXArray,
        targets: MLXArray,
        state: inout NeuralState
    ) -> (loss: Float, updateNorm: Float, gradNorm: Float, layerGradNorms: [String: Float]) {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }

        let stateTensor = state.state
        let lastTs = state.lastTimestamp

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var paramDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() {
                paramDict[k] = params[i]
            }
            self.model.parameters = paramDict

            let initialS = NeuralState(state: stateTensor, lastTimestamp: lastTs)
            let (logits, _) = self.model.forwardSequence(
                tokens: inputs,
                initialState: initialS
            )
            let loss = self.lossFn(logits: logits, targets: targets)
            return [loss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (lossArr, gradArr) = lossAndGradFn(paramValues)

        let (_, finalState) = model.forwardSequence(tokens: inputs, initialState: state)

        var gradDict = [String: MLXArray]()
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradArr[i]
        }

        let (clippedGrads, globalNormTensor) = GradientEngine.clipGradientsGPU(
            gradDict,
            maxNorm: config.gradientClipNorm
        )

        var layerNorms = [String: Float](minimumCapacity: paramKeys.count)
        if !paramKeys.isEmpty {
            let layerNormTensors = paramKeys.map { sqrt((gradDict[$0]! * gradDict[$0]!).sum()) }
            let stackedLayerNorms = stacked(layerNormTensors, axis: 0)
            eval(lossArr[0], finalState.state, globalNormTensor, stackedLayerNorms)
            let layerNormValues = stackedLayerNorms.asArray(Float.self)
            for (i, k) in paramKeys.enumerated() {
                layerNorms[k] = layerNormValues[i]
            }
        } else {
            eval(lossArr[0], finalState.state, globalNormTensor)
        }

        let lossVal = lossArr[0].item(Float.self)
        let rawGradNorm = globalNormTensor.item(Float.self)
        state = finalState.detached()

        let oldParams = model.parameters
        optimizer.update(model: model, gradients: clippedGrads)
        let newParams = model.parameters

        let updateNorm = GradientEngine.computeUpdateNorm(oldParams: oldParams, newParams: newParams)
        return (lossVal, updateNorm, rawGradNorm, layerNorms)
    }

    /// Executes a full training epoch across the training split of a dataset.
    public func trainEpoch(
        dataset: DatasetEngine,
        epochNumber: Int,
        state: inout NeuralState
    ) -> (averageLoss: Float, averageBpc: Float, durationSec: Double, throughputBytesPerSec: Double, processedBytes: Int) {
        let startNano = DispatchTime.now().uptimeNanoseconds
        var totalLoss: Float = 0.0
        var stepCount = 0
        var totalBytes = 0

        let maxSteps = max(1, dataset.trainTokens.count / dataset.chunkLength)

        for step in 0..<maxSteps {
            guard let batch = dataset.generateBatch(fromSplit: .train, stepIndex: step) else { break }
            let (loss, _) = trainStep(inputs: batch.inputs, targets: batch.targets, state: &state)
            totalLoss += loss
            stepCount += 1
            totalBytes += dataset.chunkLength
        }

        let elapsedNano = DispatchTime.now().uptimeNanoseconds - startNano
        let durationSec = max(Double(elapsedNano) / 1_000_000_000.0, 1e-6)
        let throughput = Double(totalBytes) / durationSec
        let avgLoss = stepCount > 0 ? (totalLoss / Float(stepCount)) : 0.0
        let avgBpc = avgLoss / log(2.0)

        return (avgLoss, avgBpc, durationSec, throughput, totalBytes)
    }

    /// Single-batch overfitting harness to scientifically verify that backpropagation,
    /// gradient updates, and recurrence allow the network to memorize a multi-byte sequence.
    public func overfitSingleBatch(
        text: String,
        maxEpochs: Int = 200,
        targetLoss: Float = 0.05
    ) -> (converged: Bool, initialLoss: Float, finalLoss: Float, epochsRun: Int) {
        let encoder = ByteEncoder()
        let tokens = encoder.encode(text: text)
        guard tokens.count > 1 else {
            return (false, 0, 0, 0)
        }

        let inputTokens = Array(tokens[0..<tokens.count - 1]).map { Int32($0) }
        let targetTokens = Array(tokens[1..<tokens.count]).map { Int32($0) }

        let T = inputTokens.count
        let inputs = MLXArray(inputTokens).reshaped([1, T])
        let targets = MLXArray(targetTokens).reshaped([1, T])

        var state = model.createInitialState()
        var initialLoss: Float = 0.0
        var currentLoss: Float = 0.0

        for epoch in 1...maxEpochs {
            // Reset state every epoch to test pure single-sequence learning
            state.reset()
            let (stepLoss, _) = trainStep(inputs: inputs, targets: targets, state: &state)
            if epoch == 1 {
                initialLoss = stepLoss
            }
            currentLoss = stepLoss

            if currentLoss <= targetLoss {
                return (true, initialLoss, currentLoss, epoch)
            }
        }

        return (currentLoss <= targetLoss, initialLoss, currentLoss, maxEpochs)
    }
}
