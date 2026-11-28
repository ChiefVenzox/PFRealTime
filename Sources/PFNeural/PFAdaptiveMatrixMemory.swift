import Foundation
import MLX
import MLXRandom
import PFCore

/// PFAdaptiveMatrixMemory: Associative Matrix Memory with Key-Value-Query Projections,
/// Outer-Product Matrix Updates, and Error-Corrective Delta Writes.
///
/// Mathematical Formulation:
/// 1. State Matrix:
///      M_t \in \mathbb{R}^{D_v \times D_k}
///    Constant bounded memory: exactly (D_v * D_k * 4) bytes per instance, independent of sequence length T.
/// 2. Key, Value, Query, and Gating Projections:
///      k_t = (W_k x_t) / ||W_k x_t||_2 \in \mathbb{R}^{D_k}
///      v_t = W_v x_t \in \mathbb{R}^{D_v}
///      q_t = (W_q x_t) / ||W_q x_t||_2 \in \mathbb{R}^{D_k}
///      \eta_t = \text{sigmoid}(W_\eta x_t + b_\eta) \in [0, 1]  (Write gate)
///      \lambda_t = \text{sigmoid}(W_\lambda x_t + b_\lambda) \in [0, 1] (Retention gate)
/// 3. Associative Retrieval:
///      r_t = M_{t-1} q_t \in \mathbb{R}^{D_v}
/// 4. Outer-Product vs Error-Corrective Write:
///      Standard mode:
///        \Delta M_t = v_t \otimes k_t = v_t k_t^T
///      Error-corrective mode (Delta rule):
///        \hat{v}_t = M_{t-1} k_t
///        e_t = v_t - \hat{v}_t
///        \Delta M_t = e_t \otimes k_t = e_t k_t^T
///      Recurrent State Update:
///        M_t = \lambda_t \odot M_{t-1} + \eta_t \Delta M_t
/// 5. Readout and Output Projection:
///      y_t = W_{out} r_t + b_{out}
///      out_t = LayerNorm(x_t + y_t) (with residual connection)
public final class PFAdaptiveMatrixMemory: @unchecked Sendable {
    public let inputDim: Int
    public let keyDim: Int
    public let valueDim: Int
    public let useErrorCorrection: Bool

    // Projections
    public var wKey: MLXArray       // [inputDim, keyDim]
    public var bKey: MLXArray       // [keyDim]
    public var wValue: MLXArray     // [inputDim, valueDim]
    public var bValue: MLXArray     // [valueDim]
    public var wQuery: MLXArray     // [inputDim, keyDim]
    public var bQuery: MLXArray     // [keyDim]

    // Gating
    public var wWrite: MLXArray     // [inputDim, 1]
    public var bWrite: MLXArray     // [1]
    public var wRet: MLXArray       // [inputDim, 1]
    public var bRet: MLXArray       // [1]

    // Output projection
    public var wOut: MLXArray       // [valueDim, inputDim]
    public var bOut: MLXArray       // [inputDim]

    // Layer Normalization
    public var lnGamma: MLXArray    // [inputDim]
    public var lnBeta: MLXArray     // [inputDim]
    private let eps: Float = 1e-5

    public init(
        inputDim: Int,
        keyDim: Int = 32,
        valueDim: Int = 32,
        useErrorCorrection: Bool = true
    ) {
        self.inputDim = inputDim
        self.keyDim = keyDim
        self.valueDim = valueDim
        self.useErrorCorrection = useErrorCorrection

        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let vScale = Float(1.0 / sqrt(Double(valueDim)))

        self.wKey = MLXRandom.normal([inputDim, keyDim]) * inScale
        self.bKey = MLXArray.zeros([keyDim])
        self.wValue = MLXRandom.normal([inputDim, valueDim]) * inScale
        self.bValue = MLXArray.zeros([valueDim])
        self.wQuery = MLXRandom.normal([inputDim, keyDim]) * inScale
        self.bQuery = MLXArray.zeros([keyDim])

        // Initialized so retention is high (~0.95) and write is selective (~0.25)
        self.wWrite = MLXRandom.normal([inputDim, 1]) * inScale
        self.bWrite = MLXArray([Float(-1.0)])
        self.wRet = MLXRandom.normal([inputDim, 1]) * inScale
        self.bRet = MLXArray([Float(2.5)])

        self.wOut = MLXRandom.normal([valueDim, inputDim]) * vScale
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

    /// Persistent memory size in bytes
    public var memoryFootprintBytes: Int {
        return valueDim * keyDim * 4
    }

    /// Single-step inference / recurrence.
    /// - Parameters:
    ///   - x: Input tensor [B, inputDim]
    ///   - previousState: Matrix state [B, valueDim, keyDim]
    /// - Returns: (newState [B, valueDim, keyDim], output [B, inputDim], retrievedValue [B, valueDim], writeGate [B, 1], retGate [B, 1])
    public func step(
        x: MLXArray,
        previousState: MLXArray
    ) -> (newState: MLXArray, output: MLXArray, retrieved: MLXArray, writeGate: MLXArray, retGate: MLXArray) {
        // 1. Projections
        let rawK = matmul(x, wKey) + bKey
        let normK = sqrt((rawK * rawK).sum(axis: -1, keepDims: true) + MLXArray(eps))
        let k = rawK / normK // [B, keyDim]

        let v = matmul(x, wValue) + bValue // [B, valueDim]

        let rawQ = matmul(x, wQuery) + bQuery
        let normQ = sqrt((rawQ * rawQ).sum(axis: -1, keepDims: true) + MLXArray(eps))
        let q = rawQ / normQ // [B, keyDim]

        // 2. Gating
        let eta = sigmoid(matmul(x, wWrite) + bWrite) // [B, 1]
        let lambda = sigmoid(matmul(x, wRet) + bRet)   // [B, 1]

        // 3. Retrieval from previous state: r = M_{t-1} q
        // previousState is [B, valueDim, keyDim], q is [B, keyDim] -> expand q to [B, keyDim, 1]
        let qCol = expandedDimensions(q, axis: -1) // [B, keyDim, 1]
        let retrievedCol = matmul(previousState, qCol) // [B, valueDim, 1]
        let retrieved = retrievedCol.squeezed(axis: -1) // [B, valueDim]

        // 4. Update calculation
        let updateV: MLXArray
        if useErrorCorrection {
            // Delta rule: retrieve at key position
            let kCol = expandedDimensions(k, axis: -1)
            let currentAtK = matmul(previousState, kCol).squeezed(axis: -1) // [B, valueDim]
            updateV = v - currentAtK
        } else {
            updateV = v
        }

        // Outer product: Delta M = updateV (x) k = updateV * k^T
        let vCol = expandedDimensions(updateV, axis: -1) // [B, valueDim, 1]
        let kRow = expandedDimensions(k, axis: 1)       // [B, 1, keyDim]
        let deltaM = matmul(vCol, kRow)                 // [B, valueDim, keyDim]

        // State update: M_t = lambda * M_{t-1} + eta * deltaM
        let lambdaBroad = expandedDimensions(lambda, axis: -1) // [B, 1, 1]
        let etaBroad = expandedDimensions(eta, axis: -1)       // [B, 1, 1]
        let newState = (lambdaBroad * previousState) + (etaBroad * deltaM)

        // 5. Output projection and residual LayerNorm
        let projOut = matmul(retrieved, wOut) + bOut // [B, inputDim]
        let preNorm = x + projOut

        let mean = preNorm.mean(axis: -1, keepDims: true)
        let diff = preNorm - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normalized = diff / sqrt(variance + MLXArray(eps))
        let output = (normalized * lnGamma) + lnBeta

        return (newState, output, retrieved, eta, lambda)
    }

    /// Sequence forward pass.
    /// - Parameters:
    ///   - xSequence: [B, T, inputDim]
    ///   - initialState: [B, valueDim, keyDim] (defaults to zeros)
    /// - Returns: (outputs [B, T, inputDim], finalState [B, valueDim, keyDim], writeGates [B, T, 1], retGates [B, T, 1])
    public func forwardSequence(
        xSequence: MLXArray,
        initialState: MLXArray? = nil
    ) -> (outputs: MLXArray, finalState: MLXArray, writeGates: MLXArray, retGates: MLXArray) {
        let B = xSequence.dim(0)
        let T = xSequence.dim(1)

        var currentState = initialState ?? MLXArray.zeros([B, valueDim, keyDim])
        var stepOutputs = [MLXArray]()
        stepOutputs.reserveCapacity(T)
        var stepWrites = [MLXArray]()
        stepWrites.reserveCapacity(T)
        var stepRets = [MLXArray]()
        stepRets.reserveCapacity(T)

        for t in 0..<T {
            let x_t = xSequence[0..., t, 0...]
            let (nextS, out_t, _, wGate, rGate) = step(x: x_t, previousState: currentState)
            currentState = nextS
            stepOutputs.append(expandedDimensions(out_t, axis: 1))
            stepWrites.append(expandedDimensions(wGate, axis: 1))
            stepRets.append(expandedDimensions(rGate, axis: 1))
        }

        let fullOutputs = concatenated(stepOutputs, axis: 1)
        let fullWrites = concatenated(stepWrites, axis: 1)
        let fullRets = concatenated(stepRets, axis: 1)

        return (fullOutputs, currentState, fullWrites, fullRets)
    }
}
