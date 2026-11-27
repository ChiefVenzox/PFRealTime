import Foundation
import MLX
import MLXRandom
import PFCore

/// Custom stateful neural recurrent layer implementing the candidate gated state transition:
///
///   u = W_input * x
///   r = W_state * previousState
///   g = sigmoid(W_gate * x + U_gate * previousState + b_gate)
///   candidate = tanh(u + r + b_state)
///   newState  = (1 - g) * previousState + g * candidate
///   output    = LayerNorm(newState + Residual(x))
public final class StateTransitionLayer: @unchecked Sendable {
    public let inputDim: Int
    public let hiddenDim: Int
    public let temporalGate: TemporalGate

    // Trainable transition matrices
    public var wInput: MLXArray       // [inputDim, hiddenDim]
    public var wState: MLXArray       // [hiddenDim, hiddenDim]
    public var bState: MLXArray       // [hiddenDim]

    // Adaptive state gate parameters
    public var wGate: MLXArray        // [inputDim, hiddenDim]
    public var uGate: MLXArray        // [hiddenDim, hiddenDim]
    public var bGate: MLXArray        // [hiddenDim]

    // Residual projection if inputDim != hiddenDim
    public var wResidual: MLXArray?   // [inputDim, hiddenDim]

    // Output Layer Normalization parameters
    public var lnGamma: MLXArray      // [hiddenDim]
    public var lnBeta: MLXArray       // [hiddenDim]
    public let eps: Float = 1e-5

    public init(
        inputDim: Int,
        hiddenDim: Int,
        temporalConfig: TemporalConfiguration = TemporalConfiguration()
    ) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim
        self.temporalGate = TemporalGate(hiddenDim: hiddenDim, config: temporalConfig)

        // Xavier / Glorot initialization
        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let stateScale = Float(1.0 / sqrt(Double(hiddenDim)))

        self.wInput = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.wState = MLXRandom.normal([hiddenDim, hiddenDim]) * stateScale
        self.bState = MLXArray.zeros([hiddenDim])

        self.wGate = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.uGate = MLXRandom.normal([hiddenDim, hiddenDim]) * stateScale
        // Gate bias initialized to 0.0 for balanced initial state retention
        self.bGate = MLXArray.zeros([hiddenDim])

        if inputDim != hiddenDim {
            self.wResidual = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        } else {
            self.wResidual = nil
        }

        self.lnGamma = MLXArray.ones([hiddenDim])
        self.lnBeta = MLXArray.zeros([hiddenDim])
    }

    /// Dictionary of all trainable parameters for optimizer updates.
    public var parameters: [String: MLXArray] {
        get {
            var params: [String: MLXArray] = [
                "wInput": wInput,
                "wState": wState,
                "bState": bState,
                "wGate": wGate,
                "uGate": uGate,
                "bGate": bGate,
                "lnGamma": lnGamma,
                "lnBeta": lnBeta,
            ]
            if let wRes = wResidual {
                params["wResidual"] = wRes
            }
            for (k, v) in temporalGate.parameters {
                params["temporal_\(k)"] = v
            }
            return params
        }
        set {
            if let v = newValue["wInput"]   { wInput = v }
            if let v = newValue["wState"]   { wState = v }
            if let v = newValue["bState"]   { bState = v }
            if let v = newValue["wGate"]    { wGate = v }
            if let v = newValue["uGate"]    { uGate = v }
            if let v = newValue["bGate"]    { bGate = v }
            if let v = newValue["lnGamma"]  { lnGamma = v }
            if let v = newValue["lnBeta"]   { lnBeta = v }
            if let v = newValue["wResidual"]{ wResidual = v }
            var tempParams = [String: MLXArray]()
            for (k, v) in newValue where k.hasPrefix("temporal_") {
                let subKey = String(k.dropFirst("temporal_".count))
                tempParams[subKey] = v
            }
            if !tempParams.isEmpty {
                temporalGate.parameters = tempParams
            }
        }
    }

    /// Single incremental step update:
    /// - Parameters:
    ///   - x: Input vector of shape [Batch, inputDim]
    ///   - previousState: Hidden state of shape [Batch, hiddenDim]
    ///   - normalizedDeltaTime: Optional delta time of shape [Batch, 1]
    /// - Returns: Tuple of updated state [Batch, hiddenDim] and output [Batch, hiddenDim]
    public func step(
        x: MLXArray,
        previousState: MLXArray,
        normalizedDeltaTime: MLXArray? = nil
    ) -> (newState: MLXArray, output: MLXArray) {
        // 1. Optional temporal decay on previous state: S_decayed = previousState * alpha
        let sDecayed = temporalGate.decay(state: previousState, normalizedDelta: normalizedDeltaTime)

        // 2. Candidate computation
        let u = matmul(x, wInput)
        let r = matmul(sDecayed, wState)
        let candidate = tanh(u + r + bState)

        // 3. Adaptive state gate: g in (0, 1)
        let gateLinear = matmul(x, wGate) + matmul(sDecayed, uGate) + bGate
        let g = sigmoid(gateLinear)

        // 4. State transition: S_new = (1 - g) * S_decayed + g * candidate
        let newState = ((MLXArray(Float(1.0)) - g) * sDecayed) + (g * candidate)

        // 5. Residual connection
        let res: MLXArray
        if let wRes = wResidual {
            res = matmul(x, wRes)
        } else {
            res = x
        }
        let preNorm = newState + res

        // 6. Layer Normalization
        let output = applyLayerNorm(preNorm)

        return (newState, output)
    }

    /// Baseline unoptimized sequential forward pass evaluating input projections step-by-step.
    public func forwardSequenceUnoptimized(
        xSequence: MLXArray,
        initialState: MLXArray,
        normalizedDeltaTimes: MLXArray? = nil
    ) -> (outputs: MLXArray, finalState: MLXArray) {
        let T = xSequence.dim(1)
        var currentState = initialState
        var stepOutputs = [MLXArray]()
        stepOutputs.reserveCapacity(T)

        for t in 0..<T {
            let xStep = xSequence[0..., t, 0...] // [B, inputDim]
            let dtStep: MLXArray?
            if let dt = normalizedDeltaTimes {
                dtStep = dt[0..., t, 0...] // [B, 1]
            } else {
                dtStep = nil
            }

            let (nextState, outStep) = step(
                x: xStep,
                previousState: currentState,
                normalizedDeltaTime: dtStep
            )
            currentState = nextState
            stepOutputs.append(expandedDimensions(outStep, axis: 1))
        }

        let fullOutputs = concatenated(stepOutputs, axis: 1) // [B, T, hiddenDim]
        return (fullOutputs, currentState)
    }

    /// Optimized sequential forward pass using precomputed input projections.
    /// Batches all input-to-hidden GEMM operations (W_input * X, W_gate * X, W_res * X)
    /// across the full sequence into 3 large batched matrix multiplications upfront.
    /// This drastically reduces GPU kernel dispatch overhead from O(3 * T) to O(1) for input projections.
    public func forwardSequence(
        xSequence: MLXArray,
        initialState: MLXArray,
        normalizedDeltaTimes: MLXArray? = nil
    ) -> (outputs: MLXArray, finalState: MLXArray) {
        let T = xSequence.dim(1)

        // Precompute input projections across the full sequence upfront
        let uSeq = matmul(xSequence, wInput) // [B, T, hiddenDim]
        let gateSeq = matmul(xSequence, wGate) // [B, T, hiddenDim]
        let resSeq: MLXArray
        if let wRes = wResidual {
            resSeq = matmul(xSequence, wRes)
        } else {
            resSeq = xSequence
        }

        var currentState = initialState
        var stepOutputs = [MLXArray]()
        stepOutputs.reserveCapacity(T)

        for t in 0..<T {
            let u_t = uSeq[0..., t, 0...]
            let gateIn_t = gateSeq[0..., t, 0...]
            let res_t = resSeq[0..., t, 0...]

            let sDecayed: MLXArray
            if let dt = normalizedDeltaTimes {
                let dtStep = dt[0..., t, 0...]
                sDecayed = temporalGate.decay(state: currentState, normalizedDelta: dtStep)
            } else {
                sDecayed = currentState
            }

            let r = matmul(sDecayed, wState)
            let candidate = tanh(u_t + r + bState)

            let gateLinear = gateIn_t + matmul(sDecayed, uGate) + bGate
            let g = sigmoid(gateLinear)

            let newState = ((MLXArray(Float(1.0)) - g) * sDecayed) + (g * candidate)
            let preNorm = newState + res_t
            let outStep = applyLayerNorm(preNorm)

            currentState = newState
            stepOutputs.append(expandedDimensions(outStep, axis: 1))
        }

        let fullOutputs = concatenated(stepOutputs, axis: 1) // [B, T, hiddenDim]
        return (fullOutputs, currentState)
    }

    /// Fast forward pass over prompt sequence computing only final step output and final state.
    public func forwardPrompt(
        xSequence: MLXArray,
        initialState: MLXArray
    ) -> (lastOutput: MLXArray, finalState: MLXArray) {
        let T = xSequence.dim(1)
        var currentState = initialState

        for t in 0..<(T - 1) {
            let xStep = xSequence[0..., t, 0...]
            let u = matmul(xStep, wInput)
            let r = matmul(currentState, wState)
            let candidate = tanh(u + r + bState)
            let gateLinear = matmul(xStep, wGate) + matmul(currentState, uGate) + bGate
            let g = sigmoid(gateLinear)
            currentState = ((MLXArray(Float(1.0)) - g) * currentState) + (g * candidate)

            if (t + 1) % 64 == 0 {
                eval(currentState)
            }
        }

        let xLast = xSequence[0..., T - 1, 0...]
        let (finalState, lastOut) = step(x: xLast, previousState: currentState)
        return (lastOut, finalState)
    }

    /// Numerically stable Layer Normalization along the last axis.
    private func applyLayerNorm(_ x: MLXArray) -> MLXArray {
        let mean = x.mean(axis: -1, keepDims: true)
        let variance = ((x - mean) * (x - mean)).mean(axis: -1, keepDims: true)
        let normalized = (x - mean) / sqrt(variance + MLXArray(eps))
        return (normalized * lnGamma) + lnBeta
    }
}
