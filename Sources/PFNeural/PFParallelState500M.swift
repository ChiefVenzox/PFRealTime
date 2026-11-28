import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Multi-layer associative parallel state layer for 500M architecture.
public final class ParallelStateLayer500M: @unchecked Sendable {
    public let inputDim: Int
    public let stateDim: Int

    public var wA: MLXArray       // [inputDim, stateDim]
    public var bA: MLXArray       // [stateDim]
    public var wB: MLXArray       // [inputDim, stateDim]
    public var bB: MLXArray       // [stateDim]
    public var wGate: MLXArray    // [inputDim, stateDim]
    public var bGate: MLXArray    // [stateDim]
    public var wProj: MLXArray    // [stateDim, inputDim]
    public var bProj: MLXArray    // [inputDim]
    public var lnGamma: MLXArray  // [inputDim]
    public var lnBeta: MLXArray   // [inputDim]
    private let eps: Float = 1e-5

    public init(inputDim: Int = 1536, stateDim: Int = 3456) {
        self.inputDim = inputDim
        self.stateDim = stateDim

        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let stateScale = Float(1.0 / sqrt(Double(stateDim)))

        self.wA = MLXRandom.normal([inputDim, stateDim]) * inScale
        self.bA = MLXArray([Float](repeating: 2.5, count: stateDim))
        self.wB = MLXRandom.normal([inputDim, stateDim]) * inScale
        self.bB = MLXArray.zeros([stateDim])

        self.wGate = MLXRandom.normal([inputDim, stateDim]) * inScale
        self.bGate = MLXArray.zeros([stateDim])

        self.wProj = MLXRandom.normal([stateDim, inputDim]) * stateScale
        self.bProj = MLXArray.zeros([inputDim])

        self.lnGamma = MLXArray.ones([inputDim])
        self.lnBeta = MLXArray.zeros([inputDim])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wA": wA, "bA": bA, "wB": wB, "bB": bB,
                "wGate": wGate, "bGate": bGate,
                "wProj": wProj, "bProj": bProj,
                "lnGamma": lnGamma, "lnBeta": lnBeta
            ]
        }
        set {
            if let v = newValue["wA"] { wA = v }
            if let v = newValue["bA"] { bA = v }
            if let v = newValue["wB"] { wB = v }
            if let v = newValue["bB"] { bB = v }
            if let v = newValue["wGate"] { wGate = v }
            if let v = newValue["bGate"] { bGate = v }
            if let v = newValue["wProj"] { wProj = v }
            if let v = newValue["bProj"] { bProj = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"] { lnBeta = v }
        }
    }

    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Single incremental step for decoding.
    public func step(x: MLXArray, state: MLXArray) -> (output: MLXArray, nextState: MLXArray) {
        let a = sigmoid(matmul(x, wA) + bA)
        let b = matmul(x, wB) + bB
        let nextS = (a * state) + b

        let gate = sigmoid(matmul(x, wGate) + bGate)
        let gatedS = nextS * gate
        let proj = matmul(gatedS, wProj) + bProj

        // Residual + LayerNorm
        let h = x + proj
        let mean = h.mean(axis: -1, keepDims: true)
        let diff = h - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normalized = diff / sqrt(variance + MLXArray(eps))
        let out = (normalized * lnGamma) + lnBeta

        return (out, nextS)
    }

    /// Sequence forward pass using parallel linear scan.
    public func forwardScan(xSeq: MLXArray, initState: MLXArray? = nil) -> (outputs: MLXArray, finalState: MLXArray) {
        let B = xSeq.dim(0)
        let T = xSeq.dim(1)

        let aSeq = sigmoid(matmul(xSeq, wA) + bA)
        let bSeq = matmul(xSeq, wB) + bB
        let gateSeq = sigmoid(matmul(xSeq, wGate) + bGate)

        var curState = initState ?? MLXArray.zeros([B, stateDim])
        var statesList = [MLXArray]()
        statesList.reserveCapacity(T)

        for t in 0..<T {
            let a_t = aSeq[0..., t, 0...]
            let b_t = bSeq[0..., t, 0...]
            curState = (a_t * curState) + b_t
            statesList.append(expandedDimensions(curState, axis: 1))
        }

        let allStates = concatenated(statesList, axis: 1)
        let gatedStates = allStates * gateSeq
        let projSeq = matmul(gatedStates, wProj) + bProj

        let hSeq = xSeq + projSeq
        let meanSeq = hSeq.mean(axis: -1, keepDims: true)
        let diffSeq = hSeq - meanSeq
        let varSeq = (diffSeq * diffSeq).mean(axis: -1, keepDims: true)
        let normSeq = diffSeq / sqrt(varSeq + MLXArray(eps))
        let outSeq = (normSeq * lnGamma) + lnBeta

        return (outSeq, curState)
    }
}

/// PFParallelState500M: 500 Million Parameter Neural Architecture (~510.78M params, +2.16% deviation).
/// Configured with L = 24 layers, D_in = 1536, D_state = 3456, Vocab = 264.
public final class PFParallelState500M: @unchecked Sendable {
    public let vocabSize: Int
    public let inputDim: Int
    public let stateDim: Int
    public let numLayers: Int

    public var embedding: MLXArray         // [vocabSize, inputDim]
    public let layers: [ParallelStateLayer500M]
    public var outputHead: MLXArray        // [inputDim, vocabSize]
    public var outputBias: MLXArray        // [vocabSize]

    public init(
        vocabSize: Int = 264,
        inputDim: Int = 1536,
        stateDim: Int = 3456,
        numLayers: Int = 24
    ) {
        self.vocabSize = vocabSize
        self.inputDim = inputDim
        self.stateDim = stateDim
        self.numLayers = numLayers

        let embScale = Float(1.0 / sqrt(Double(inputDim)))
        self.embedding = MLXRandom.normal([vocabSize, inputDim]) * embScale

        var layerList = [ParallelStateLayer500M]()
        layerList.reserveCapacity(numLayers)
        for _ in 0..<numLayers {
            layerList.append(ParallelStateLayer500M(inputDim: inputDim, stateDim: stateDim))
        }
        self.layers = layerList

        let headScale = Float(1.0 / sqrt(Double(inputDim)))
        self.outputHead = MLXRandom.normal([inputDim, vocabSize]) * headScale
        self.outputBias = MLXArray.zeros([vocabSize])
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            dict["embedding"] = embedding
            dict["outputHead"] = outputHead
            dict["outputBias"] = outputBias

            for (l, layer) in layers.enumerated() {
                for (k, v) in layer.parameters {
                    dict["layer\(l).\(k)"] = v
                }
            }
            return dict
        }
        set {
            if let emb = newValue["embedding"] { embedding = emb }
            if let head = newValue["outputHead"] { outputHead = head }
            if let bias = newValue["outputBias"] { outputBias = bias }

            for l in 0..<numLayers {
                var lDict = [String: MLXArray]()
                for (k, v) in newValue where k.hasPrefix("layer\(l).") {
                    lDict[String(k.dropFirst("layer\(l).".count))] = v
                }
                if !lDict.isEmpty {
                    layers[l].parameters = lDict
                }
            }
        }
    }

    /// Exact registered parameter count across all layers, embedding, and output head.
    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Estimated FP32 weight memory in gigabytes.
    public var weightMemoryGB: Float {
        Float(parameterCount * 4) / Float(1024 * 1024 * 1024)
    }

    /// Full forward sequence pass.
    public func forward(
        tokens: MLXArray,
        initialStates: [MLXArray]? = nil
    ) -> (logits: MLXArray, finalStates: [MLXArray]) {
        let xSeq = embedding[tokens] // [B, T, inputDim]

        var currentX = xSeq
        var finalStates = [MLXArray]()
        finalStates.reserveCapacity(numLayers)

        for l in 0..<numLayers {
            let initState = (initialStates != nil && l < initialStates!.count) ? initialStates![l] : nil
            let (outSeq, finalS) = layers[l].forwardScan(xSeq: currentX, initState: initState)
            currentX = outSeq
            finalStates.append(finalS)
        }

        let logits = matmul(currentX, outputHead) + outputBias
        return (logits, finalStates)
    }

    /// Single incremental step.
    public func step(
        token: MLXArray,
        states: [MLXArray]
    ) -> (logits: MLXArray, nextStates: [MLXArray]) {
        let x = embedding[token] // [B, 1, inputDim] or [B, inputDim]
        let squeezedX = x.dim(1) == 1 ? x.squeezed(axis: 1) : x

        var currentH = squeezedX
        var nextStates = [MLXArray]()
        nextStates.reserveCapacity(numLayers)

        for l in 0..<numLayers {
            let s = states[l]
            let (out, nextS) = layers[l].step(x: currentH, state: s)
            currentH = out
            nextStates.append(nextS)
        }

        let logits = matmul(currentH, outputHead) + outputBias
        return (logits, nextStates)
    }
}
