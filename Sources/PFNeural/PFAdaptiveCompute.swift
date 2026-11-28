import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Single neural computation group / expert module for conditional activation.
public final class NeuralComputationGroup: @unchecked Sendable {
    public let inputDim: Int
    public let hiddenDim: Int

    public var wInput: MLXArray       // [inputDim, hiddenDim]
    public var wState: MLXArray       // [hiddenDim, hiddenDim]
    public var bState: MLXArray       // [hiddenDim]
    public var wGate: MLXArray        // [inputDim, hiddenDim]
    public var uGate: MLXArray        // [hiddenDim, hiddenDim]
    public var bGate: MLXArray        // [hiddenDim]
    public var lnGamma: MLXArray      // [hiddenDim]
    public var lnBeta: MLXArray       // [hiddenDim]
    private let eps: Float = 1e-5

    public init(inputDim: Int, hiddenDim: Int) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim

        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let hScale = Float(1.0 / sqrt(Double(hiddenDim)))

        self.wInput = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.wState = MLXRandom.normal([hiddenDim, hiddenDim]) * hScale
        self.bState = MLXArray.zeros([hiddenDim])
        self.wGate = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.uGate = MLXRandom.normal([hiddenDim, hiddenDim]) * hScale
        self.bGate = MLXArray.zeros([hiddenDim])
        self.lnGamma = MLXArray.ones([hiddenDim])
        self.lnBeta = MLXArray.zeros([hiddenDim])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wInput": wInput, "wState": wState, "bState": bState,
                "wGate": wGate, "uGate": uGate, "bGate": bGate,
                "lnGamma": lnGamma, "lnBeta": lnBeta
            ]
        }
        set {
            if let v = newValue["wInput"]  { wInput = v }
            if let v = newValue["wState"]  { wState = v }
            if let v = newValue["bState"]  { bState = v }
            if let v = newValue["wGate"]   { wGate = v }
            if let v = newValue["uGate"]   { uGate = v }
            if let v = newValue["bGate"]   { bGate = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"]  { lnBeta = v }
        }
    }

    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Incremental step forward pass.
    public func step(x: MLXArray, previousState: MLXArray) -> (newState: MLXArray, output: MLXArray) {
        let u = matmul(x, wInput)
        let r = matmul(previousState, wState)
        let candidate = tanh(u + r + bState)

        let gateLinear = matmul(x, wGate) + matmul(previousState, uGate) + bGate
        let g = sigmoid(gateLinear)

        let newState = ((MLXArray(Float(1.0)) - g) * previousState) + (g * candidate)

        // Residual + LayerNorm
        let preNorm = (x.dim(-1) == hiddenDim) ? (newState + x) : newState
        let mean = preNorm.mean(axis: -1, keepDims: true)
        let diff = preNorm - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normed = diff / sqrt(variance + MLXArray(eps))
        let out = (normed * lnGamma) + lnBeta

        return (newState, out)
    }
}

/// Differentiable learnable router for dynamic computation group selection.
public final class NeuralRouter: @unchecked Sendable {
    public let inputDim: Int
    public let numExperts: Int
    public let topK: Int

    public var wRouter: MLXArray      // [inputDim, numExperts]
    public var bRouter: MLXArray      // [numExperts]

    public init(inputDim: Int, numExperts: Int, topK: Int = 1) {
        self.inputDim = inputDim
        self.numExperts = numExperts
        self.topK = min(topK, numExperts)

        let scale = Float(1.0 / sqrt(Double(inputDim)))
        self.wRouter = MLXRandom.normal([inputDim, numExperts]) * scale
        self.bRouter = MLXArray.zeros([numExperts])
    }

    public var parameters: [String: MLXArray] {
        get { ["wRouter": wRouter, "bRouter": bRouter] }
        set {
            if let w = newValue["wRouter"] { wRouter = w }
            if let b = newValue["bRouter"] { bRouter = b }
        }
    }

    /// Computes routing probabilities and selected expert indices.
    public func route(x: MLXArray) -> (probs: MLXArray, topKIndices: [Int], topKWeights: [Float]) {
        let logits = matmul(x, wRouter) + bRouter // [Batch, numExperts]
        let probs = softmax(logits, axis: -1)

        let pArray = probs.asArray(Float.self)
        // Find top-K
        var indexed = pArray.enumerated().map { (index: $0.offset, prob: $0.element) }
        indexed.sort { $0.prob > $1.prob }
        let selected = Array(indexed.prefix(topK))

        let sumProb = selected.reduce(0.0) { $0 + $1.prob }
        let normSum = max(sumProb, 1e-8)

        let indices = selected.map { $0.index }
        let weights = selected.map { $0.prob / normSum }

        return (probs, indices, weights)
    }
}

/// PFAdaptiveCompute: Dynamically selects neural computation components per event,
/// executing genuinely sparse operations without redundant masking.
public final class PFAdaptiveCompute: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let hiddenDim: Int
    public let numExperts: Int
    public let topK: Int

    public let embedding: ByteEmbedding
    public let router: NeuralRouter
    public let experts: [NeuralComputationGroup]
    public let outputHead: OutputProjection

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 160,
        hiddenDim: Int = 240,
        numExperts: Int = 4,
        topK: Int = 1
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.hiddenDim = hiddenDim
        self.numExperts = numExperts
        self.topK = topK

        self.embedding = ByteEmbedding(vocabSize: vocabSize, embeddingDim: embeddingDim, includeTemporal: false)
        self.router = NeuralRouter(inputDim: embeddingDim, numExperts: numExperts, topK: topK)

        var createdExperts = [NeuralComputationGroup]()
        for _ in 0..<numExperts {
            createdExperts.append(NeuralComputationGroup(inputDim: embeddingDim, hiddenDim: hiddenDim))
        }
        self.experts = createdExperts

        self.outputHead = OutputProjection(hiddenDim: hiddenDim, vocabSize: vocabSize)
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            for (k, v) in embedding.parameters { dict["emb.\(k)"] = v }
            for (k, v) in router.parameters { dict["router.\(k)"] = v }
            for (eIdx, exp) in experts.enumerated() {
                for (k, v) in exp.parameters { dict["expert_\(eIdx).\(k)"] = v }
            }
            for (k, v) in outputHead.parameters { dict["out.\(k)"] = v }
            return dict
        }
        set {
            var embDict = [String: MLXArray]()
            var routerDict = [String: MLXArray]()
            var expertDicts = Array(repeating: [String: MLXArray](), count: numExperts)
            var outDict = [String: MLXArray]()

            for (k, v) in newValue {
                if k.hasPrefix("emb.") {
                    embDict[String(k.dropFirst(4))] = v
                } else if k.hasPrefix("router.") {
                    routerDict[String(k.dropFirst(7))] = v
                } else if k.hasPrefix("out.") {
                    outDict[String(k.dropFirst(4))] = v
                } else {
                    for eIdx in 0..<numExperts {
                        let prefix = "expert_\(eIdx)."
                        if k.hasPrefix(prefix) {
                            expertDicts[eIdx][String(k.dropFirst(prefix.count))] = v
                        }
                    }
                }
            }
            if !embDict.isEmpty { embedding.parameters = embDict }
            if !routerDict.isEmpty { router.parameters = routerDict }
            for eIdx in 0..<numExperts {
                if !expertDicts[eIdx].isEmpty { experts[eIdx].parameters = expertDicts[eIdx] }
            }
            if !outDict.isEmpty { outputHead.parameters = outDict }
        }
    }

    /// Total trainable parameters across all experts and routing components.
    public var totalTrainableParameters: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Active parameters executed per input event:
    /// Embedding + Router + Top-K Experts + Output Projection.
    public var activeParametersPerEvent: Int {
        let embP = embedding.parameters.values.reduce(0) { $0 + $1.size }
        let routerP = router.parameters.values.reduce(0) { $0 + $1.size }
        let outP = outputHead.parameters.values.reduce(0) { $0 + $1.size }
        let oneExpertP = experts[0].parameterCount
        return embP + routerP + (topK * oneExpertP) + outP
    }

    /// Creates initial zero states for all computation groups.
    public func createInitialStates(batchSize: Int = 1) -> [MLXArray] {
        Array(repeating: MLXArray.zeros([batchSize, hiddenDim]), count: numExperts)
    }

    /// Incremental step forward pass:
    /// Dynamically routes to Top-K experts. ONLY selected experts are evaluated!
    public func step(
        token: Int,
        states: inout [MLXArray]
    ) -> (logits: MLXArray, activeIndices: [Int], routingWeights: [Float]) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let x = embedding(tokens: tokArr).squeezed(axis: 1) // [1, embeddingDim]

        let (_, activeIndices, activeWeights) = router.route(x: x)

        var accumulatedOut: MLXArray? = nil

        // GENUINELY SPARSE EXECUTION: Only loop over chosen topK experts
        for (i, eIdx) in activeIndices.enumerated() {
            let weight = MLXArray(activeWeights[i])
            let (nextS, expOut) = experts[eIdx].step(x: x, previousState: states[eIdx])
            states[eIdx] = nextS // Update state of active expert

            let weighted = expOut * weight
            if let acc = accumulatedOut {
                accumulatedOut = acc + weighted
            } else {
                accumulatedOut = weighted
            }
        }

        let combined = accumulatedOut ?? MLXArray.zeros([1, hiddenDim])
        let logits = outputHead(combined)
        return (logits, activeIndices, activeWeights)
    }

    /// Sequence forward pass for training with load-balancing loss calculation.
    public func forwardSequence(
        tokens: MLXArray,
        initialStates: [MLXArray]? = nil
    ) -> (logits: MLXArray, finalStates: [MLXArray], auxLoss: MLXArray, routingDistribution: [Float]) {
        let B = tokens.dim(0)
        let T = tokens.dim(1)

        let xSeq = embedding(tokens: tokens) // [B, T, embeddingDim]

        var currentStates = initialStates ?? createInitialStates(batchSize: B)
        var logitsList = [MLXArray]()
        logitsList.reserveCapacity(T)

        var expertCounts = Array(repeating: 0, count: numExperts)
        var totalRouted = 0
        var allProbs = [MLXArray]()

        for t in 0..<T {
            let xT = xSeq[0..., t, 0...] // [B, embeddingDim]
            let routerLogits = matmul(xT, router.wRouter) + router.bRouter
            let probs = softmax(routerLogits, axis: -1)
            allProbs.append(probs)

            let pArray = probs.asArray(Float.self)
            var indexed = pArray.enumerated().map { (index: $0.offset, prob: $0.element) }
            indexed.sort { $0.prob > $1.prob }
            let selected = Array(indexed.prefix(topK))

            let sumProb = selected.reduce(0.0) { $0 + $1.prob }
            let normSum = max(sumProb, 1e-8)

            var stepCombined: MLXArray? = nil
            for sel in selected {
                let eIdx = sel.index
                expertCounts[eIdx] += 1
                totalRouted += 1

                let wNorm = MLXArray(sel.prob / normSum)
                let (nextS, out) = experts[eIdx].step(x: xT, previousState: currentStates[eIdx])
                currentStates[eIdx] = nextS

                let weighted = out * wNorm
                stepCombined = (stepCombined == nil) ? weighted : (stepCombined! + weighted)
            }

            let finalH = stepCombined ?? MLXArray.zeros([B, hiddenDim])
            let stepLogits = outputHead(finalH)
            logitsList.append(expandedDimensions(stepLogits, axis: 1))
        }

        let fullLogits = concatenated(logitsList, axis: 1)

        // Auxiliary Switch Load-Balancing Loss: L = E * sum(f_i * P_i)
        let meanP = mean(concatenated(allProbs, axis: 0), axis: 0) // [numExperts]
        let fFractions = expertCounts.map { Float($0) / Float(max(totalRouted, 1)) }
        let fTensor = MLXArray(fFractions)
        let auxLoss = MLXArray(Float(numExperts)) * sum(fTensor * meanP)

        let dist = fFractions
        return (fullLogits, currentStates, auxLoss, dist)
    }
}
