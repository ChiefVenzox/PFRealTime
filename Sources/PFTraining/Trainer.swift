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
    private var gpuStepCount: MLXArray? = nil
    /// Host counter of attempted optimizer steps.
    /// Policy: When `finiteGuard` is provided to `buildUpdateGraph`, `stepCount` increments
    /// deterministically per step invocation without host synchronization, while the GPU-resident
    /// effective step counter (`gpuStepCount`) used for AdamW bias correction only increments
    /// when `finiteGuard` evaluates to `true` (so non-finite steps are exact GPU no-ops).
    public private(set) var stepCount: Int = 0

    public var firstMoments: [String: MLXArray] {
        get { m }
        set { m = newValue }
    }
    public var secondMoments: [String: MLXArray] {
        get { v }
        set { v = newValue }
    }
    /// Auxiliary GPU state tensors (such as the guarded effective step counter) that should be
    /// included in the caller's single step-end `eval(...)` when using `buildUpdateGraph`.
    public var auxiliaryStateTensors: [MLXArray] {
        if let st = gpuStepCount {
            return [st]
        }
        return []
    }
    public func setStepCount(_ count: Int) {
        stepCount = count
        gpuStepCount = MLXArray(Float(count))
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

    /// Builds the lazy AdamW parameter and moment update graph without calling `eval()`.
    ///
    /// When `finiteGuard` (a scalar boolean `MLXArray`) is supplied, every parameter, moment, and
    /// effective bias-correction step tensor is guarded on GPU via `MLX.where(finiteGuard, new, old)`
    /// so non-finite losses or gradients act as a zero-sync GPU no-op.
    public func buildUpdateGraph(
        parameters: [String: MLXArray],
        gradients: [String: MLXArray],
        finiteGuard: MLXArray? = nil
    ) -> (updatedParams: [String: MLXArray], updatedM: [String: MLXArray], updatedV: [String: MLXArray]) {
        stepCount += 1

        let b1 = MLXArray(beta1)
        let oneMinusB1 = MLXArray(1.0 - beta1)
        let b2 = MLXArray(beta2)
        let oneMinusB2 = MLXArray(1.0 - beta2)
        let lr = MLXArray(learningRate)
        let wd = MLXArray(1.0 - learningRate * weightDecay)
        let epsilon = MLXArray(eps)

        let biasCorrection1: MLXArray
        let biasCorrection2: MLXArray
        if let guardMask = finiteGuard {
            let currentStepTensor = gpuStepCount ?? MLXArray(Float(stepCount - 1))
            let nextStepTensor = currentStepTensor + MLXArray(Float(1.0))
            let b1Pow = beta1 > 0.0
                ? exp(nextStepTensor * MLXArray(Foundation.log(beta1)))
                : MLXArray(Float(0.0))
            let b2Pow = beta2 > 0.0
                ? exp(nextStepTensor * MLXArray(Foundation.log(beta2)))
                : MLXArray(Float(0.0))
            biasCorrection1 = MLXArray(Float(1.0)) - b1Pow
            biasCorrection2 = MLXArray(Float(1.0)) - b2Pow
            gpuStepCount = MLX.where(guardMask, nextStepTensor, currentStepTensor)
        } else {
            biasCorrection1 = MLXArray(1.0 - pow(beta1, Float(stepCount)))
            biasCorrection2 = MLXArray(1.0 - pow(beta2, Float(stepCount)))
            gpuStepCount = MLXArray(Float(stepCount))
        }

        var updatedParams = parameters
        var updatedM = m
        var updatedV = v

        for (name, grad) in gradients {
            guard let thetaPrev = parameters[name] else { continue }

            // Retrieve or initialize moments
            let mPrev = m[name] ?? MLXArray.zeros(grad.shape)
            let vPrev = v[name] ?? MLXArray.zeros(grad.shape)

            // Update biased 1st moment: m_t = beta1 * m_{t-1} + (1 - beta1) * g
            let mCandidate = (b1 * mPrev) + (oneMinusB1 * grad)
            // Update biased 2nd moment: v_t = beta2 * v_{t-1} + (1 - beta2) * g^2
            let vCandidate = (b2 * vPrev) + (oneMinusB2 * (grad * grad))

            // Compute bias-corrected moments
            let mHat = mCandidate / biasCorrection1
            let vHat = vCandidate / biasCorrection2

            // Apply AdamW decoupled weight decay and moment step:
            // theta = theta * (1 - lr * wd) - lr * (mHat / (sqrt(vHat) + eps))
            let updateStep = lr * (mHat / (sqrt(vHat) + epsilon))
            let thetaCandidate = (thetaPrev * wd) - updateStep

            if let guardMask = finiteGuard {
                updatedM[name] = MLX.where(guardMask, mCandidate, mPrev)
                updatedV[name] = MLX.where(guardMask, vCandidate, vPrev)
                updatedParams[name] = MLX.where(guardMask, thetaCandidate, thetaPrev)
            } else {
                updatedM[name] = mCandidate
                updatedV[name] = vCandidate
                updatedParams[name] = thetaCandidate
            }
        }

        m = updatedM
        v = updatedV

        return (updatedParams: updatedParams, updatedM: updatedM, updatedV: updatedV)
    }

    /// Performs an optimization step given the model and parameter gradients.
    public func update(model: PFRealTimeModel, gradients: [String: MLXArray]) {
        var params = model.parameters
        update(parameters: &params, gradients: gradients)
        model.parameters = params
    }

    /// Generic optimization step updating any dictionary of parameter tensors with a single batched `eval()`.
    public func update(parameters: inout [String: MLXArray], gradients: [String: MLXArray]) {
        let (updatedParams, updatedM, updatedV) = buildUpdateGraph(
            parameters: parameters,
            gradients: gradients,
            finiteGuard: nil
        )
        var toEval: [MLXArray] = []
        toEval.reserveCapacity(updatedParams.count + updatedM.count + updatedV.count + auxiliaryStateTensors.count)
        toEval.append(contentsOf: updatedParams.values)
        toEval.append(contentsOf: updatedM.values)
        toEval.append(contentsOf: updatedV.values)
        toEval.append(contentsOf: auxiliaryStateTensors)
        if !toEval.isEmpty {
            eval(toEval)
        }
        parameters = updatedParams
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

    /// Fused deferred-telemetry TBPTT step: executes forward, backward, GPU clipping, finite-guarded AdamW,
    /// optional update norm, and state detachment in one lazy graph with a single step-end `eval()` and
    /// zero `.item(Float.self)` host readbacks.
    public func trainStepDeferred(
        inputs: MLXArray,
        targets: MLXArray,
        state: inout NeuralState,
        computeUpdateNorm: Bool = false
    ) -> DeferredStepMetrics {
        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }

        let stateTensor = state.state
        let lastTs = state.lastTimestamp
        var capturedFinalState: NeuralState? = nil

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var paramDict = [String: MLXArray]()
            paramDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                paramDict[k] = params[i]
            }
            self.model.parameters = paramDict

            let initialS = NeuralState(state: stateTensor, lastTimestamp: lastTs)
            let (logits, finalS) = self.model.forwardSequence(
                tokens: inputs,
                initialState: initialS
            )
            capturedFinalState = finalS
            let loss = self.lossFn(logits: logits, targets: targets)
            return [loss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (lossArr, gradArr) = lossAndGradFn(paramValues)

        var gradDict = [String: MLXArray]()
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradArr[i]
        }

        let nextStates: [MLXArray] = capturedFinalState.map { [$0.state] } ?? []
        let prevStates: [MLXArray]? = capturedFinalState != nil ? [stateTensor] : nil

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
        if let finalS = capturedFinalState, let newStateTensor = output.evaluatedStates.first {
            state = NeuralState(state: newStateTensor, lastTimestamp: finalS.lastTimestamp)
        }

        return output.metrics
    }

    /// Single TBPTT step: Computes gradients over (inputs, targets) and updates weights.
    public func trainStep(
        inputs: MLXArray,
        targets: MLXArray,
        state: inout NeuralState
    ) -> (loss: Float, updateNorm: Float) {
        let metrics = trainStepDeferred(
            inputs: inputs,
            targets: targets,
            state: &state,
            computeUpdateNorm: true
        )
        let host = metrics.readHostScalars()
        return (host.loss, host.updateNorm ?? 0.0)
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
        var capturedFinalState: NeuralState? = nil

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var paramDict = [String: MLXArray]()
            paramDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() {
                paramDict[k] = params[i]
            }
            self.model.parameters = paramDict

            let initialS = NeuralState(state: stateTensor, lastTimestamp: lastTs)
            let (logits, finalS) = self.model.forwardSequence(
                tokens: inputs,
                initialState: initialS
            )
            capturedFinalState = finalS
            let loss = self.lossFn(logits: logits, targets: targets)
            return [loss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (lossArr, gradArr) = lossAndGradFn(paramValues)

        var gradDict = [String: MLXArray]()
        gradDict.reserveCapacity(paramKeys.count)
        for (i, k) in paramKeys.enumerated() {
            gradDict[k] = gradArr[i]
        }

        // Build per-layer norm tensors lazily before the fused step eval
        var layerNormTensors: [String: MLXArray] = [:]
        layerNormTensors.reserveCapacity(gradDict.count)
        for (name, g) in gradDict {
            layerNormTensors[name] = sqrt((g * g).sum())
        }

        let nextStates: [MLXArray] = capturedFinalState.map { [$0.state] } ?? []
        let prevStates: [MLXArray]? = capturedFinalState != nil ? [stateTensor] : nil

        let output = TrainingStepPipeline.executeStep(
            parameters: model.parameters,
            gradients: gradDict,
            lossTensor: lossArr[0],
            optimizer: .adamW(optimizer),
            maxGradNorm: config.gradientClipNorm,
            stepIndex: optimizer.stepCount + 1,
            learningRate: optimizer.learningRate,
            processedBytes: inputs.dim(0) * inputs.dim(1),
            computeUpdateNorm: true,
            nextStates: nextStates,
            previousStates: prevStates
        )

        model.parameters = output.updatedParameters
        if let finalS = capturedFinalState, let newStateTensor = output.evaluatedStates.first {
            state = NeuralState(state: newStateTensor, lastTimestamp: finalS.lastTimestamp)
        }

        eval(Array(layerNormTensors.values))
        var layerNorms: [String: Float] = [:]
        layerNorms.reserveCapacity(layerNormTensors.count)
        for (name, normTensor) in layerNormTensors {
            layerNorms[name] = normTensor.item(Float.self)
        }

        let host = output.metrics.readHostScalars()
        return (host.loss, host.updateNorm ?? 0.0, host.gradNorm, layerNorms)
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
