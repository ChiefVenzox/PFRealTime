import Foundation
import MLX
import MLXRandom
import PFCore

/// PFAdaptiveMatrixMemoryV2: Advanced Multi-Head Associative Matrix Memory
/// with Normalized Associative Retrieval, Error-Corrective Delta Writes,
/// Multi-Timescale Retention, and Bounded State Norms.
///
/// Mathematical Formulation:
/// 1. Multi-Head State Representation:
///    M_t^{(h)} \in \mathbb{R}^{D_v \times D_k} for h \in {1, ..., H}
///    Persistent bounded state: H * D_v * D_k * 4 bytes (Strictly O(1)).
/// 2. Projections per Head:
///    k_t^{(h)} = LayerNorm(W_k^{(h)} x_t + b_k^{(h)})
///    v_t^{(h)} = W_v^{(h)} x_t + b_v^{(h)}
///    q_t^{(h)} = LayerNorm(W_q^{(h)} x_t + b_q^{(h)})
/// 3. Normalized Associative Retrieval:
///    \hat{v}_t^{(h)} = M_{t-1}^{(h)} q_t^{(h)} / (||q_t^{(h)}||_2 + \epsilon)
/// 4. Error-Corrective Delta Update:
///    e_t^{(h)} = v_t^{(h)} - (M_{t-1}^{(h)} k_t^{(h)} / (||k_t^{(h)}||_2 + \epsilon))
///    \Delta M_t^{(h)} = e_t^{(h)} \otimes k_t^{(h)}
///    M_t^{(h)} = \lambda_t^{(h)} M_{t-1}^{(h)} + \eta_t^{(h)} \Delta M_t^{(h)}
/// 5. Bounded State Norm:
///    ||M_t^{(h)}||_F is constrained to prevent saturation.
public final class PFAdaptiveMatrixMemoryV2: @unchecked Sendable {
    public let inputDim: Int
    public let numHeads: Int
    public let keyDim: Int
    public let valueDim: Int
    public let maxStateNorm: Float = 10.0
    private let eps: Float = 1e-5

    // Multi-head projection tensors
    public var wKey: MLXArray       // [inputDim, numHeads * keyDim]
    public var bKey: MLXArray       // [numHeads * keyDim]
    public var wValue: MLXArray     // [inputDim, numHeads * valueDim]
    public var bValue: MLXArray     // [numHeads * valueDim]
    public var wQuery: MLXArray     // [inputDim, numHeads * keyDim]
    public var bQuery: MLXArray     // [numHeads * keyDim]

    // Gating parameters (learnable multi-timescale retention)
    public var wWrite: MLXArray     // [inputDim, numHeads]
    public var bWrite: MLXArray     // [numHeads]
    public var wRet: MLXArray       // [inputDim, numHeads]
    public var bRet: MLXArray       // [numHeads]

    // Multi-head readout projection
    public var wOut: MLXArray       // [numHeads * valueDim, inputDim]
    public var bOut: MLXArray       // [inputDim]
    public var lnGamma: MLXArray    // [inputDim]
    public var lnBeta: MLXArray     // [inputDim]

    public init(
        inputDim: Int,
        numHeads: Int = 4,
        keyDim: Int = 16,
        valueDim: Int = 16
    ) {
        self.inputDim = inputDim
        self.numHeads = numHeads
        self.keyDim = keyDim
        self.valueDim = valueDim

        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let headOutDim = numHeads * valueDim
        let outScale = Float(1.0 / sqrt(Double(headOutDim)))

        self.wKey = MLXRandom.normal([inputDim, numHeads * keyDim]) * inScale
        self.bKey = MLXArray.zeros([numHeads * keyDim])
        self.wValue = MLXRandom.normal([inputDim, numHeads * valueDim]) * inScale
        self.bValue = MLXArray.zeros([numHeads * valueDim])
        self.wQuery = MLXRandom.normal([inputDim, numHeads * keyDim]) * inScale
        self.bQuery = MLXArray.zeros([numHeads * keyDim])

        // High initial retention (bias ~ 3.5 -> lambda ~ 0.97)
        self.wWrite = MLXRandom.normal([inputDim, numHeads]) * inScale
        self.bWrite = MLXArray([Float](repeating: -0.5, count: numHeads))
        self.wRet = MLXRandom.normal([inputDim, numHeads]) * inScale
        self.bRet = MLXArray([Float](repeating: 3.5, count: numHeads))

        self.wOut = MLXRandom.normal([headOutDim, inputDim]) * outScale
        self.bOut = MLXArray.zeros([inputDim])

        self.lnGamma = MLXArray.ones([inputDim])
        self.lnBeta = MLXArray.zeros([inputDim])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wKey": wKey, "bKey": bKey,
                "wValue": wValue, "bValue": bValue,
                "wQuery": wQuery, "bQuery": bQuery,
                "wWrite": wWrite, "bWrite": bWrite,
                "wRet": wRet, "bRet": bRet,
                "wOut": wOut, "bOut": bOut,
                "lnGamma": lnGamma, "lnBeta": lnBeta
            ]
        }
        set {
            if let v = newValue["wKey"] { wKey = v }
            if let v = newValue["bKey"] { bKey = v }
            if let v = newValue["wValue"] { wValue = v }
            if let v = newValue["bValue"] { bValue = v }
            if let v = newValue["wQuery"] { wQuery = v }
            if let v = newValue["bQuery"] { bQuery = v }
            if let v = newValue["wWrite"] { wWrite = v }
            if let v = newValue["bWrite"] { bWrite = v }
            if let v = newValue["wRet"] { wRet = v }
            if let v = newValue["bRet"] { bRet = v }
            if let v = newValue["wOut"] { wOut = v }
            if let v = newValue["bOut"] { bOut = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"] { lnBeta = v }
        }
    }

    public var trainableParameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Persistent state size in bytes: numHeads * valueDim * keyDim * 4 bytes.
    public var stateByteSize: Int {
        numHeads * valueDim * keyDim * 4
    }

    /// Initial zero matrix state: shape [numHeads, valueDim, keyDim].
    public func initialMatrixState() -> MLXArray {
        MLXArray.zeros([numHeads, valueDim, keyDim])
    }

    /// Single incremental step for multi-head associative retrieval and error-corrective write.
    public func step(
        x: MLXArray, // [1, inputDim]
        previousMatrixState: MLXArray // [numHeads, valueDim, keyDim]
    ) -> (output: MLXArray, nextMatrixState: MLXArray, writeGate: MLXArray, retGate: MLXArray) {
        let kAll = matmul(x, wKey) + bKey     // [1, H * D_k]
        let vAll = matmul(x, wValue) + bValue // [1, H * D_v]
        let qAll = matmul(x, wQuery) + bQuery // [1, H * D_k]

        let kReshaped = kAll.reshaped([numHeads, keyDim])
        let vReshaped = vAll.reshaped([numHeads, valueDim])
        let qReshaped = qAll.reshaped([numHeads, keyDim])

        // Normalizing key and query vectors per head
        let kNorm = sqrt((kReshaped * kReshaped).sum(axis: -1, keepDims: true) + MLXArray(eps))
        let kUnit = kReshaped / kNorm

        let qNorm = sqrt((qReshaped * qReshaped).sum(axis: -1, keepDims: true) + MLXArray(eps))
        let qUnit = qReshaped / qNorm

        let writeGates = sigmoid(matmul(x, wWrite) + bWrite).reshaped([numHeads, 1, 1]) // [H, 1, 1]
        let retGates = sigmoid(matmul(x, wRet) + bRet).reshaped([numHeads, 1, 1])       // [H, 1, 1]

        // 1. Associative Read using query key
        // M: [H, D_v, D_k], q: [H, D_k, 1] -> r: [H, D_v, 1]
        let qCol = expandedDimensions(qUnit, axis: -1)
        let retrieved = matmul(previousMatrixState, qCol).squeezed(axis: -1) // [H, D_v]

        // 2. Error-corrective write using input key
        let kCol = expandedDimensions(kUnit, axis: -1)
        let predictedV = matmul(previousMatrixState, kCol).squeezed(axis: -1) // [H, D_v]
        let deltaV = vReshaped - predictedV                                  // [H, D_v]

        // Outer product: [H, D_v, 1] x [H, 1, D_k] -> [H, D_v, D_k]
        let deltaVCol = expandedDimensions(deltaV, axis: -1)
        let kRow = expandedDimensions(kUnit, axis: 1)
        let deltaM = matmul(deltaVCol, kRow) // [H, D_v, D_k]

        // State recurrence
        var nextM = (retGates * previousMatrixState) + (writeGates * deltaM)

        // Frobenius norm clamping
        let fNormSq = (nextM * nextM).sum(axes: [1, 2], keepDims: true)
        let fNorm = sqrt(fNormSq + MLXArray(eps))
        let scale = clip(MLXArray(maxStateNorm) / fNorm, min: 0.0, max: 1.0)
        nextM = nextM * scale

        // Readout projection
        let rFlat = retrieved.reshaped([1, numHeads * valueDim])
        let proj = matmul(rFlat, wOut) + bOut

        // Residual + LayerNorm
        let h = x + proj
        let mean = h.mean(axis: -1, keepDims: true)
        let diff = h - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let norm = (diff / sqrt(variance + MLXArray(eps))) * lnGamma + lnBeta

        return (norm, nextM, writeGates.squeezed(), retGates.squeezed())
    }

    /// Sequence forward pass over time dimension.
    public func forwardSequence(
        xSeq: MLXArray, // [1, T, inputDim]
        initialState: MLXArray? = nil
    ) -> (outputSeq: MLXArray, finalMatrixState: MLXArray) {
        let T = xSeq.dim(1)
        var curM = initialState ?? initialMatrixState()
        var outList = [MLXArray]()
        outList.reserveCapacity(T)

        for t in 0..<T {
            let xt = xSeq[0..., t, 0...]
            let (yt, nextM, _, _) = step(x: xt, previousMatrixState: curM)
            curM = nextM
            outList.append(expandedDimensions(yt, axis: 1))
        }

        let outSeq = concatenated(outList, axis: 1)
        return (outSeq, curM)
    }
}
