import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Multi-layer associative parallel state layer for the 1-Billion parameter scale.
public final class ParallelStateLayer1B: @unchecked Sendable {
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

    public init(inputDim: Int, stateDim: Int) {
        self.inputDim = inputDim
        self.stateDim = stateDim

        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let stateScale = Float(1.0 / sqrt(Double(stateDim)))

        self.wA = MLXRandom.normal([inputDim, stateDim]) * inScale
        self.bA = MLXArray([Float](repeating: 3.0, count: stateDim)) // High retention gate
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
        let norm = (diff / sqrt(variance + MLXArray(eps))) * lnGamma + lnBeta

        return (norm, nextS)
    }

    public func forwardParallelScan(xSeq: MLXArray, initState: MLXArray) -> (outputSeq: MLXArray, finalState: MLXArray) {
        let T = xSeq.dim(1)
        let aSeq = sigmoid(matmul(xSeq, wA) + bA)
        let bSeq = matmul(xSeq, wB) + bB
        let gateSeq = sigmoid(matmul(xSeq, wGate) + bGate)

        var curS = initState
        var sList = [MLXArray]()
        sList.reserveCapacity(T)

        for t in 0..<T {
            let a_t = aSeq[0..., t, 0...]
            let b_t = bSeq[0..., t, 0...]
            curS = (a_t * curS) + b_t
            sList.append(expandedDimensions(curS, axis: 1))
        }

        let fullS = concatenated(sList, axis: 1)
        let gatedFullS = fullS * gateSeq
        let projSeq = matmul(gatedFullS, wProj) + bProj

        let hSeq = xSeq + projSeq
        let meanSeq = hSeq.mean(axis: -1, keepDims: true)
        let diffSeq = hSeq - meanSeq
        let varSeq = (diffSeq * diffSeq).mean(axis: -1, keepDims: true)
        let normSeq = (diffSeq / sqrt(varSeq + MLXArray(eps))) * lnGamma + lnBeta

        return (normSeq, curS)
    }
}

/// One-Billion Parameter Native Apple Silicon Neural Architecture (PFParallelState1B).
/// Configuration:
/// - Layers: L = 27
/// - Input Dimension: D_in = 2048
/// - State Dimension: D_state = 4608
/// - Vocabulary: V = 264
/// Total Registered Trainable Parameters: 1,020,836,616 (1.02B, +2.08% deviation from 1,000,000,000).
public final class PFParallelState1B: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let stateDim: Int
    public let numLayers: Int

    public var embedding: MLXArray
    public let layers: [ParallelStateLayer1B]
    public var wOut: MLXArray
    public var bOut: MLXArray

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 2048,
        stateDim: Int = 4608,
        numLayers: Int = 27
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.stateDim = stateDim
        self.numLayers = numLayers

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * embScale

        var lList = [ParallelStateLayer1B]()
        lList.reserveCapacity(numLayers)
        for _ in 0..<numLayers {
            lList.append(ParallelStateLayer1B(inputDim: embeddingDim, stateDim: stateDim))
        }
        self.layers = lList

        self.wOut = MLXRandom.normal([embeddingDim, vocabSize]) * embScale
        self.bOut = MLXArray.zeros([vocabSize])
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict: [String: MLXArray] = [
                "embedding": embedding,
                "wOut": wOut,
                "bOut": bOut
            ]
            for (lIdx, layer) in layers.enumerated() {
                for (k, v) in layer.parameters {
                    dict["layer_\(lIdx).\(k)"] = v
                }
            }
            return dict
        }
        set {
            if let v = newValue["embedding"] { embedding = v }
            if let v = newValue["wOut"] { wOut = v }
            if let v = newValue["bOut"] { bOut = v }
            for (lIdx, layer) in layers.enumerated() {
                var layerParams: [String: MLXArray] = [:]
                let prefix = "layer_\(lIdx)."
                for (k, v) in newValue where k.hasPrefix(prefix) {
                    let subKey = String(k.dropFirst(prefix.count))
                    layerParams[subKey] = v
                }
                if !layerParams.isEmpty {
                    layer.parameters = layerParams
                }
            }
        }
    }

    public var trainableParameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    public func initialRecurrentState() -> [MLXArray] {
        (0..<numLayers).map { _ in MLXArray.zeros([1, stateDim]) }
    }

    public func forwardParallelScan(tokens: MLXArray) -> (logits: MLXArray, finalStates: [MLXArray]) {
        let emb = embedding[tokens]
        var curH = emb
        var finalStates = [MLXArray]()
        finalStates.reserveCapacity(numLayers)

        let initS = MLXArray.zeros([tokens.dim(0), stateDim])
        for layer in layers {
            let (outSeq, finalS) = layer.forwardParallelScan(xSeq: curH, initState: initS)
            curH = outSeq
            finalStates.append(finalS)
        }

        let logits = matmul(curH, wOut) + bOut
        return (logits, finalStates)
    }

    public func step(token: Int, previousStates: [MLXArray]) -> (nextStates: [MLXArray], logits: MLXArray) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        var curH = embedding[tokArr].squeezed(axis: 1)
        var nextStates = [MLXArray]()
        nextStates.reserveCapacity(numLayers)

        for (lIdx, layer) in layers.enumerated() {
            let prevS = previousStates[lIdx]
            let (outH, nextS) = layer.step(x: curH, state: prevS)
            curH = outH
            nextStates.append(nextS)
        }

        let logits = matmul(curH, wOut) + bOut
        return (nextStates, logits)
    }
}
