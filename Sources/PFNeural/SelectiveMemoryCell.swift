import Foundation
import MLX
import MLXRandom
import PFCore

/// Experimental selective memory cell implementing input-dependent state protection
/// and learnable write decisions without Transformer attention or KV cache.
///
/// Theoretical Mathematical Formulation:
/// 1. Gated State Protection / Selective Write Gate:
///      w_t = sigmoid(W_write * x_t + b_write)
///    When an incoming byte is recognized as a distractor or noise, w_t -> 0.
/// 2. Effective State Update:
///      g_eff = g_t ⊙ w_t
///      S_t = (1 - g_eff) * S_{t-1} + g_eff * candidate_t
///    When w_t = 0: S_t = S_{t-1} (Zero decay: (1 - 0)^K = 1.0, preserving keys indefinitely!)
/// 3. Independent Read/Write Projections:
///      Readout is modulated by an independent read gate rather than exposing raw recurrent state.
public final class SelectiveMemoryCell: @unchecked Sendable {
    public let inputDim: Int
    public let hiddenDim: Int

    // Core candidate transition
    public var wInput: MLXArray       // [inputDim, hiddenDim]
    public var wState: MLXArray       // [hiddenDim, hiddenDim]
    public var bState: MLXArray       // [hiddenDim]

    // Recurrent candidate gate
    public var wGate: MLXArray        // [inputDim, hiddenDim]
    public var uGate: MLXArray        // [hiddenDim, hiddenDim]
    public var bGate: MLXArray        // [hiddenDim]

    // Selective Memory Write Gate (State Protection)
    public var wWrite: MLXArray       // [inputDim, hiddenDim]
    public var bWrite: MLXArray       // [hiddenDim]

    // Independent Read Projection
    public var wRead: MLXArray        // [inputDim, hiddenDim]
    public var bRead: MLXArray        // [hiddenDim]

    // Layer Normalization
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

        // Write gate initialized negative to enforce selective state protection and prevent noise decay
        self.wWrite = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.bWrite = MLXArray([Float](repeating: -0.8, count: hiddenDim))

        self.wRead = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.bRead = MLXArray.zeros([hiddenDim])

        self.lnGamma = MLXArray.ones([hiddenDim])
        self.lnBeta = MLXArray.zeros([hiddenDim])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wInput": wInput, "wState": wState, "bState": bState,
                "wGate": wGate, "uGate": uGate, "bGate": bGate,
                "wWrite": wWrite, "bWrite": bWrite,
                "wRead": wRead, "bRead": bRead,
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
            if let v = newValue["wWrite"]  { wWrite = v }
            if let v = newValue["bWrite"]  { bWrite = v }
            if let v = newValue["wRead"]   { wRead = v }
            if let v = newValue["bRead"]   { bRead = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"]  { lnBeta = v }
        }
    }

    /// Single step with input-dependent gated state protection:
    public func step(x: MLXArray, previousState: MLXArray) -> (newState: MLXArray, output: MLXArray) {
        let u = matmul(x, wInput)
        let r = matmul(previousState, wState)
        let candidate = tanh(u + r + bState)

        let gateLinear = matmul(x, wGate) + matmul(previousState, uGate) + bGate
        let g = sigmoid(gateLinear)

        // Learnable state protection write gate
        let writeDecision = sigmoid(matmul(x, wWrite) + bWrite)
        let effectiveGate = g * writeDecision

        // Protected state transition: if writeDecision -> 0, state is perfectly preserved
        let newState = ((MLXArray(Float(1.0)) - effectiveGate) * previousState) + (effectiveGate * candidate)

        // Independent read query
        let readGate = sigmoid(matmul(x, wRead) + bRead)
        let readState = newState * readGate

        // Layer normalization on readout
        let mean = readState.mean(axis: -1, keepDims: true)
        let variance = ((readState - mean) * (readState - mean)).mean(axis: -1, keepDims: true)
        let normalized = (readState - mean) / sqrt(variance + MLXArray(eps))
        let output = (normalized * lnGamma) + lnBeta

        return (newState, output)
    }

    /// Optimized sequence forward pass with precomputed input projections.
    public func forwardSequence(xSequence: MLXArray, initialState: MLXArray) -> (outputs: MLXArray, finalState: MLXArray) {
        let T = xSequence.dim(1)

        // Precompute input projections across all sequence steps upfront
        let uSeq = matmul(xSequence, wInput)
        let gateSeq = matmul(xSequence, wGate)
        let writeSeq = matmul(xSequence, wWrite)
        let readSeq = matmul(xSequence, wRead)

        var currentState = initialState
        var stepOutputs = [MLXArray]()
        stepOutputs.reserveCapacity(T)

        for t in 0..<T {
            let u_t = uSeq[0..., t, 0...]
            let gateIn_t = gateSeq[0..., t, 0...]
            let writeIn_t = writeSeq[0..., t, 0...]
            let readIn_t = readSeq[0..., t, 0...]

            let r = matmul(currentState, wState)
            let candidate = tanh(u_t + r + bState)

            let g = sigmoid(gateIn_t + matmul(currentState, uGate) + bGate)
            let w = sigmoid(writeIn_t + bWrite)
            let effectiveGate = g * w

            let newState = ((MLXArray(Float(1.0)) - effectiveGate) * currentState) + (effectiveGate * candidate)
            let readG = sigmoid(readIn_t + bRead)
            let readState = newState * readG

            let mean = readState.mean(axis: -1, keepDims: true)
            let variance = ((readState - mean) * (readState - mean)).mean(axis: -1, keepDims: true)
            let normalized = (readState - mean) / sqrt(variance + MLXArray(eps))
            let output = (normalized * lnGamma) + lnBeta

            currentState = newState
            stepOutputs.append(expandedDimensions(output, axis: 1))
        }

        return (concatenated(stepOutputs, axis: 1), currentState)
    }
}
