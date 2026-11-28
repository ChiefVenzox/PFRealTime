import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Multi-layer associative parallel state layer computing affine prefix scans for 124M architecture.
public final class ParallelStateLayer124M: @unchecked Sendable {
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

    public init(inputDim: Int = 1024, stateDim: Int = 2560) {
        self.inputDim = inputDim
        self.stateDim = stateDim

        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let stateScale = Float(1.0 / sqrt(Double(stateDim)))

        self.wA = MLXRandom.normal([inputDim, stateDim]) * inScale
        self.bA = MLXArray([Float](repeating: 2.5, count: stateDim)) // High retention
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

    /// Single incremental step.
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

    /// Sequence forward pass using parallel associative prefix scan.
    public func forwardParallelScan(xSeq: MLXArray, initState: MLXArray) -> (outputSeq: MLXArray, finalState: MLXArray) {
        let T = xSeq.dim(1)

        let aSeq = sigmoid(matmul(xSeq, wA) + bA)
        let bSeq = matmul(xSeq, wB) + bB
        let gateSeq = sigmoid(matmul(xSeq, wGate) + bGate)

        // Associative scan along time axis
        let fullS = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq,
            inputs: bSeq,
            initialState: initState
        )
        let finalS = fullS[0..., T - 1, 0...]

        let gatedFullS = fullS * gateSeq
        let projSeq = matmul(gatedFullS, wProj) + bProj

        // Residual + LayerNorm
        let hSeq = xSeq + projSeq
        let mean = hSeq.mean(axis: -1, keepDims: true)
        let diff = hSeq - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normSeq = (diff / sqrt(variance + MLXArray(eps))) * lnGamma + lnBeta

        return (normSeq, finalS)
    }
}

/// 124-Million Parameter Deep Associative Parallel State Architecture (PFParallelState-124M).
/// 12 Stacked Parallel Scan Layers (inputDim: 1024, stateDim: 2560) = 126,499,080 parameters (124M ± 2.01%).
public final class PFParallelState124M: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let stateDim: Int
    public let numLayers: Int

    public var embedding: MLXArray
    public let layers: [ParallelStateLayer124M]
    public var wOut: MLXArray
    public var bOut: MLXArray

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 1024,
        stateDim: Int = 2560,
        numLayers: Int = 12
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.stateDim = stateDim
        self.numLayers = numLayers

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * embScale

        var lList = [ParallelStateLayer124M]()
        for _ in 0..<numLayers {
            lList.append(ParallelStateLayer124M(inputDim: embeddingDim, stateDim: stateDim))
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
                var layerDict = [String: MLXArray]()
                let prefix = "layer_\(lIdx)."
                for (k, val) in newValue {
                    if k.hasPrefix(prefix) {
                        layerDict[String(k.dropFirst(prefix.count))] = val
                    }
                }
                if !layerDict.isEmpty {
                    layer.parameters = layerDict
                }
            }
        }
    }

    public var totalTrainableParameters: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Creates zero-initialized recurrent states for all 12 layers.
    public func createInitialState(batchSize: Int = 1) -> [MLXArray] {
        (0..<numLayers).map { _ in MLXArray.zeros([batchSize, stateDim]) }
    }

    /// Incremental step forward pass.
    public func step(token: Int, states: inout [MLXArray]) -> MLXArray {
        let tokArr = MLXArray([Int32(token)])
        var h = embedding[tokArr]

        for lIdx in 0..<numLayers {
            let (nextH, nextS) = layers[lIdx].step(x: h, state: states[lIdx])
            states[lIdx] = nextS
            h = nextH
        }

        let logits = matmul(h, wOut) + bOut
        return logits
    }

    /// Sequence forward pass with deep 12-layer associative parallel scan.
    public func forwardParallelScan(tokens: MLXArray, initialStates: [MLXArray]? = nil) -> (logits: MLXArray, finalStates: [MLXArray]) {
        let B = tokens.dim(0)
        let initStates = initialStates ?? createInitialState(batchSize: B)

        var hSeq = embedding[tokens]

        var finalSList = [MLXArray]()
        for lIdx in 0..<numLayers {
            let (nextHSeq, finalS) = layers[lIdx].forwardParallelScan(xSeq: hSeq, initState: initStates[lIdx])
            finalSList.append(finalS)
            hSeq = nextHSeq
        }

        let logits = matmul(hSeq, wOut) + bOut
        return (logits, finalSList)
    }
}
