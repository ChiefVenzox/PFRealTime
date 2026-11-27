import Foundation
import MLX
import MLXRandom
import PFCore

/// Learned adaptive memory gate with customizable bias initialization for multi-timescale control.
public final class AdaptiveMemoryGate: @unchecked Sendable {
    public var wInput: MLXArray  // [inputDim, hiddenDim]
    public var uState: MLXArray  // [hiddenDim, hiddenDim]
    public var bGate: MLXArray   // [hiddenDim]

    public init(inputDim: Int, hiddenDim: Int, initialBias: Float = 0.0) {
        let scale = Float(1.0 / sqrt(Double(hiddenDim)))
        self.wInput = MLXRandom.uniform(low: -scale, high: scale, [inputDim, hiddenDim])
        self.uState = MLXRandom.uniform(low: -scale, high: scale, [hiddenDim, hiddenDim])
        self.bGate = MLXArray([Float](repeating: initialBias, count: hiddenDim))
    }

    public func forward(x: MLXArray, hPrev: MLXArray) -> MLXArray {
        let linear = matmul(x, wInput) + matmul(hPrev, uState) + bGate
        return sigmoid(linear)
    }

    public var parameters: [String: MLXArray] {
        get {
            ["wInput": wInput, "uState": uState, "bGate": bGate]
        }
        set {
            if let w = newValue["wInput"] { wInput = w }
            if let u = newValue["uState"] { uState = u }
            if let b = newValue["bGate"]  { bGate = b }
        }
    }
}

/// Learned state fusion module that integrates multi-timescale hidden representations into a unified representation.
public final class StateFusion: @unchecked Sendable {
    public var wFuse: MLXArray   // [totalInputDim, outputDim]
    public var bFuse: MLXArray   // [outputDim]
    public var lnGamma: MLXArray // [outputDim]
    public var lnBeta: MLXArray  // [outputDim]
    private let eps: Float = 1e-5

    public init(totalInputDim: Int, outputDim: Int) {
        let scale = Float(1.0 / sqrt(Double(outputDim)))
        self.wFuse = MLXRandom.uniform(low: -scale, high: scale, [totalInputDim, outputDim])
        self.bFuse = MLXArray.zeros([outputDim])
        self.lnGamma = MLXArray.ones([outputDim])
        self.lnBeta = MLXArray.zeros([outputDim])
    }

    public func forward(concatenatedStates: MLXArray) -> MLXArray {
        let projected = matmul(concatenatedStates, wFuse) + bFuse
        let mean = projected.mean(axis: -1, keepDims: true)
        let diff = projected - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normalized = diff / sqrt(variance + MLXArray(eps))
        return (normalized * lnGamma) + lnBeta
    }

    public var parameters: [String: MLXArray] {
        get {
            ["wFuse": wFuse, "bFuse": bFuse, "lnGamma": lnGamma, "lnBeta": lnBeta]
        }
        set {
            if let w = newValue["wFuse"]   { wFuse = w }
            if let b = newValue["bFuse"]   { bFuse = b }
            if let g = newValue["lnGamma"] { lnGamma = g }
            if let be = newValue["lnBeta"] { lnBeta = be }
        }
    }
}

/// Two-timescale recurrent neural memory architecture:
/// FastState (DF = 90) for immediate byte-level processing,
/// LongState (DL = 90) with MemoryProtection against destructive state overwriting,
/// and StateFusion projecting to D_fused = 96.
/// Trainable parameters: 73,818 (Model total: 116,322 params, -0.74% from 117,192).
public final class TwoTimescaleMemoryCell: @unchecked Sendable {
    public let inputDim: Int
    public let fastDim: Int
    public let longDim: Int
    public let fusedDim: Int

    // Fast state transition parameters
    public var fastWIn: MLXArray
    public var fastWState: MLXArray
    public var fastBIn: MLXArray
    public var fastGate: AdaptiveMemoryGate
    public var fastLnGamma: MLXArray
    public var fastLnBeta: MLXArray

    // Long state transition parameters with MemoryProtection
    public var longWIn: MLXArray
    public var longWState: MLXArray
    public var longBIn: MLXArray
    public var longGate: AdaptiveMemoryGate
    public var longProtection: MLXArray // MemoryProtection learnable damping parameter
    public var longLnGamma: MLXArray
    public var longLnBeta: MLXArray

    // State fusion module
    public let fusion: StateFusion

    private let eps: Float = 1e-5

    public init(inputDim: Int = 64, fastDim: Int = 90, longDim: Int = 90, fusedDim: Int = 96) {
        self.inputDim = inputDim
        self.fastDim = fastDim
        self.longDim = longDim
        self.fusedDim = fusedDim

        let scaleF = Float(1.0 / sqrt(Double(fastDim)))
        self.fastWIn = MLXRandom.uniform(low: -scaleF, high: scaleF, [inputDim, fastDim])
        self.fastWState = MLXRandom.uniform(low: -scaleF, high: scaleF, [fastDim, fastDim])
        self.fastBIn = MLXArray.zeros([fastDim])
        self.fastGate = AdaptiveMemoryGate(inputDim: inputDim, hiddenDim: fastDim, initialBias: 0.0)
        self.fastLnGamma = MLXArray.ones([fastDim])
        self.fastLnBeta = MLXArray.zeros([fastDim])

        let scaleL = Float(1.0 / sqrt(Double(longDim)))
        self.longWIn = MLXRandom.uniform(low: -scaleL, high: scaleL, [inputDim, longDim])
        self.longWState = MLXRandom.uniform(low: -scaleL, high: scaleL, [longDim, longDim])
        self.longBIn = MLXArray.zeros([longDim])
        // Long gate initialized with negative bias (-3.0) for slow, selective update
        self.longGate = AdaptiveMemoryGate(inputDim: inputDim, hiddenDim: longDim, initialBias: -3.0)
        // MemoryProtection parameter initialized to protect against sudden distractor erasure
        self.longProtection = MLXArray.ones([longDim])
        self.longLnGamma = MLXArray.ones([longDim])
        self.longLnBeta = MLXArray.zeros([longDim])

        self.fusion = StateFusion(totalInputDim: fastDim + longDim, outputDim: fusedDim)
    }

    private func normalize(tensor: MLXArray, gamma: MLXArray, beta: MLXArray) -> MLXArray {
        let mean = tensor.mean(axis: -1, keepDims: true)
        let diff = tensor - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let norm = diff / sqrt(variance + MLXArray(eps))
        return (norm * gamma) + beta
    }

    /// Single incremental step update:
    /// - Parameters:
    ///   - x: Input vector of shape [Batch, inputDim]
    ///   - state: In-out NeuralState with shape [2, Batch, 90]
    /// - Returns: Fused output vector of shape [Batch, fusedDim]
    public func step(x: MLXArray, state: inout NeuralState) -> MLXArray {
        let fPrev = state.state[0] // [Batch, fastDim]
        let lPrev = state.state[1] // [Batch, longDim]

        // 1. Fast State Transition
        let fCandidate = tanh(matmul(x, fastWIn) + matmul(fPrev, fastWState) + fastBIn)
        let gFast = fastGate.forward(x: x, hPrev: fPrev)
        let fNext = ((MLXArray(Float(1.0)) - gFast) * fPrev) + (gFast * fCandidate)
        let fNorm = normalize(tensor: fNext, gamma: fastLnGamma, beta: fastLnBeta)

        // 2. Long State Transition with MemoryProtection
        let lCandidate = tanh(matmul(x, longWIn) + matmul(lPrev, longWState) + longBIn)
        let gLong = longGate.forward(x: x, hPrev: lPrev)
        let protScale = sigmoid(longProtection)
        // Highway update resisting destructive overwrite
        let lNext = lPrev + (gLong * protScale * (lCandidate - lPrev))
        let lNorm = normalize(tensor: lNext, gamma: longLnGamma, beta: longLnBeta)

        // 3. Update persistent state
        let updatedStateTensor = concatenated([
            expandedDimensions(fNext, axis: 0),
            expandedDimensions(lNext, axis: 0)
        ], axis: 0)
        state.state = updatedStateTensor

        // 4. State Fusion
        let fusedIn = concatenated([fNorm, lNorm], axis: -1)
        return fusion.forward(concatenatedStates: fusedIn)
    }

    /// Full-sequence forward pass over a sequence of time steps [Batch, SequenceLength, inputDim].
    public func forwardSequence(
        xSequence: MLXArray,
        initialState: NeuralState
    ) -> (outputs: MLXArray, finalState: NeuralState) {
        let T = xSequence.dim(1)
        var fCurrent = initialState.state[0]
        var lCurrent = initialState.state[1]

        var fusedOutputs = [MLXArray]()
        fusedOutputs.reserveCapacity(T)
        let protScale = sigmoid(longProtection)

        for t in 0..<T {
            let xT = xSequence[0..., t, 0...] // [Batch, inputDim]

            // Fast
            let fCandidate = tanh(matmul(xT, fastWIn) + matmul(fCurrent, fastWState) + fastBIn)
            let gFast = fastGate.forward(x: xT, hPrev: fCurrent)
            let fNext = ((MLXArray(Float(1.0)) - gFast) * fCurrent) + (gFast * fCandidate)
            let fNorm = normalize(tensor: fNext, gamma: fastLnGamma, beta: fastLnBeta)
            fCurrent = fNext

            // Long with MemoryProtection
            let lCandidate = tanh(matmul(xT, longWIn) + matmul(lCurrent, longWState) + longBIn)
            let gLong = longGate.forward(x: xT, hPrev: lCurrent)
            let lNext = lCurrent + (gLong * protScale * (lCandidate - lCurrent))
            let lNorm = normalize(tensor: lNext, gamma: longLnGamma, beta: longLnBeta)
            lCurrent = lNext

            // Fusion
            let fusedIn = concatenated([fNorm, lNorm], axis: -1)
            let hFused = fusion.forward(concatenatedStates: fusedIn)
            fusedOutputs.append(expandedDimensions(hFused, axis: 1))
        }

        let outputSeq = concatenated(fusedOutputs, axis: 1)
        let finalStateTensor = concatenated([
            expandedDimensions(fCurrent, axis: 0),
            expandedDimensions(lCurrent, axis: 0)
        ], axis: 0)
        let finalNeuralState = NeuralState(state: finalStateTensor, lastTimestamp: initialState.lastTimestamp)

        return (outputSeq, finalNeuralState)
    }

    /// Fast forward pass over prompt sequence computing only final step output and final state.
    public func forwardPrompt(
        xSequence: MLXArray,
        initialState: NeuralState
    ) -> (lastFused: MLXArray, finalState: NeuralState) {
        let T = xSequence.dim(1)
        var fCurrent = initialState.state[0]
        var lCurrent = initialState.state[1]
        let protScale = sigmoid(longProtection)

        for t in 0..<(T - 1) {
            let xT = xSequence[0..., t, 0...]

            // Fast
            let fCandidate = tanh(matmul(xT, fastWIn) + matmul(fCurrent, fastWState) + fastBIn)
            let gFast = fastGate.forward(x: xT, hPrev: fCurrent)
            fCurrent = ((MLXArray(Float(1.0)) - gFast) * fCurrent) + (gFast * fCandidate)

            // Long with MemoryProtection
            let lCandidate = tanh(matmul(xT, longWIn) + matmul(lCurrent, longWState) + longBIn)
            let gLong = longGate.forward(x: xT, hPrev: lCurrent)
            lCurrent = lCurrent + (gLong * protScale * (lCandidate - lCurrent))

            if (t + 1) % 256 == 0 {
                eval(fCurrent, lCurrent)
            }
        }

        // Final step T - 1
        let xLast = xSequence[0..., T - 1, 0...]
        let fCandidate = tanh(matmul(xLast, fastWIn) + matmul(fCurrent, fastWState) + fastBIn)
        let gFast = fastGate.forward(x: xLast, hPrev: fCurrent)
        let fNext = ((MLXArray(Float(1.0)) - gFast) * fCurrent) + (gFast * fCandidate)
        let fNorm = normalize(tensor: fNext, gamma: fastLnGamma, beta: fastLnBeta)

        let lCandidate = tanh(matmul(xLast, longWIn) + matmul(lCurrent, longWState) + longBIn)
        let gLong = longGate.forward(x: xLast, hPrev: lCurrent)
        let lNext = lCurrent + (gLong * protScale * (lCandidate - lCurrent))
        let lNorm = normalize(tensor: lNext, gamma: longLnGamma, beta: longLnBeta)

        let finalStateTensor = concatenated([
            expandedDimensions(fNext, axis: 0),
            expandedDimensions(lNext, axis: 0)
        ], axis: 0)
        let finalState = NeuralState(state: finalStateTensor, lastTimestamp: initialState.lastTimestamp)

        let fusedIn = concatenated([fNorm, lNorm], axis: -1)
        let lastFused = fusion.forward(concatenatedStates: fusedIn)

        return (lastFused, finalState)
    }

    public var parameters: [String: MLXArray] {
        get {
            var params: [String: MLXArray] = [
                "fast_wIn": fastWIn,
                "fast_wState": fastWState,
                "fast_bIn": fastBIn,
                "fast_lnGamma": fastLnGamma,
                "fast_lnBeta": fastLnBeta,
                "long_wIn": longWIn,
                "long_wState": longWState,
                "long_bIn": longBIn,
                "long_protection": longProtection,
                "long_lnGamma": longLnGamma,
                "long_lnBeta": longLnBeta
            ]
            for (k, v) in fastGate.parameters {
                params["fastGate_\(k)"] = v
            }
            for (k, v) in longGate.parameters {
                params["longGate_\(k)"] = v
            }
            for (k, v) in fusion.parameters {
                params["fusion_\(k)"] = v
            }
            return params
        }
        set {
            if let v = newValue["fast_wIn"]          { fastWIn = v }
            if let v = newValue["fast_wState"]       { fastWState = v }
            if let v = newValue["fast_bIn"]          { fastBIn = v }
            if let v = newValue["fast_lnGamma"]      { fastLnGamma = v }
            if let v = newValue["fast_lnBeta"]       { fastLnBeta = v }
            if let v = newValue["long_wIn"]          { longWIn = v }
            if let v = newValue["long_wState"]       { longWState = v }
            if let v = newValue["long_bIn"]          { longBIn = v }
            if let v = newValue["long_protection"]   { longProtection = v }
            if let v = newValue["long_lnGamma"]      { longLnGamma = v }
            if let v = newValue["long_lnBeta"]       { longLnBeta = v }

            var fastGateParams = [String: MLXArray]()
            var longGateParams = [String: MLXArray]()
            var fusionParams = [String: MLXArray]()
            for (k, v) in newValue {
                if k.hasPrefix("fastGate_") {
                    fastGateParams[String(k.dropFirst("fastGate_".count))] = v
                } else if k.hasPrefix("longGate_") {
                    longGateParams[String(k.dropFirst("longGate_".count))] = v
                } else if k.hasPrefix("fusion_") {
                    fusionParams[String(k.dropFirst("fusion_".count))] = v
                }
            }
            if !fastGateParams.isEmpty { fastGate.parameters = fastGateParams }
            if !longGateParams.isEmpty { longGate.parameters = longGateParams }
            if !fusionParams.isEmpty   { fusion.parameters = fusionParams }
        }
    }
}

/// Three-timescale recurrent neural memory architecture:
/// FastState (DF = 68) for immediate byte-level processing,
/// MediumState (DM = 68) for intermediate sequence patterns,
/// LongState (DL = 68) with MemoryProtection for long-range retention,
/// and StateFusion projecting to D_fused = 96.
/// Trainable parameters: 74,680 (Model total: 117,184 params, -0.01% from 117,192).
public final class ThreeTimescaleMemoryCell: @unchecked Sendable {
    public let inputDim: Int
    public let fastDim: Int
    public let mediumDim: Int
    public let longDim: Int
    public let fusedDim: Int

    // Fast state transition parameters
    public var fastWIn: MLXArray
    public var fastWState: MLXArray
    public var fastBIn: MLXArray
    public var fastGate: AdaptiveMemoryGate
    public var fastLnGamma: MLXArray
    public var fastLnBeta: MLXArray

    // Medium state transition parameters
    public var medWIn: MLXArray
    public var medWState: MLXArray
    public var medBIn: MLXArray
    public var medGate: AdaptiveMemoryGate
    public var medProtection: MLXArray
    public var medLnGamma: MLXArray
    public var medLnBeta: MLXArray

    // Long state transition parameters with MemoryProtection
    public var longWIn: MLXArray
    public var longWState: MLXArray
    public var longBIn: MLXArray
    public var longGate: AdaptiveMemoryGate
    public var longProtection: MLXArray
    public var longLnGamma: MLXArray
    public var longLnBeta: MLXArray

    // State fusion module
    public let fusion: StateFusion

    private let eps: Float = 1e-5

    public init(inputDim: Int = 64, fastDim: Int = 68, mediumDim: Int = 68, longDim: Int = 68, fusedDim: Int = 96) {
        self.inputDim = inputDim
        self.fastDim = fastDim
        self.mediumDim = mediumDim
        self.longDim = longDim
        self.fusedDim = fusedDim

        let scaleF = Float(1.0 / sqrt(Double(fastDim)))
        self.fastWIn = MLXRandom.uniform(low: -scaleF, high: scaleF, [inputDim, fastDim])
        self.fastWState = MLXRandom.uniform(low: -scaleF, high: scaleF, [fastDim, fastDim])
        self.fastBIn = MLXArray.zeros([fastDim])
        self.fastGate = AdaptiveMemoryGate(inputDim: inputDim, hiddenDim: fastDim, initialBias: 0.0)
        self.fastLnGamma = MLXArray.ones([fastDim])
        self.fastLnBeta = MLXArray.zeros([fastDim])

        let scaleM = Float(1.0 / sqrt(Double(mediumDim)))
        self.medWIn = MLXRandom.uniform(low: -scaleM, high: scaleM, [inputDim, mediumDim])
        self.medWState = MLXRandom.uniform(low: -scaleM, high: scaleM, [mediumDim, mediumDim])
        self.medBIn = MLXArray.zeros([mediumDim])
        self.medGate = AdaptiveMemoryGate(inputDim: inputDim, hiddenDim: mediumDim, initialBias: -1.0)
        self.medProtection = MLXArray.ones([mediumDim])
        self.medLnGamma = MLXArray.ones([mediumDim])
        self.medLnBeta = MLXArray.zeros([mediumDim])

        let scaleL = Float(1.0 / sqrt(Double(longDim)))
        self.longWIn = MLXRandom.uniform(low: -scaleL, high: scaleL, [inputDim, longDim])
        self.longWState = MLXRandom.uniform(low: -scaleL, high: scaleL, [longDim, longDim])
        self.longBIn = MLXArray.zeros([longDim])
        self.longGate = AdaptiveMemoryGate(inputDim: inputDim, hiddenDim: longDim, initialBias: -3.0)
        self.longProtection = MLXArray.ones([longDim])
        self.longLnGamma = MLXArray.ones([longDim])
        self.longLnBeta = MLXArray.zeros([longDim])

        self.fusion = StateFusion(totalInputDim: fastDim + mediumDim + longDim, outputDim: fusedDim)
    }

    private func normalize(tensor: MLXArray, gamma: MLXArray, beta: MLXArray) -> MLXArray {
        let mean = tensor.mean(axis: -1, keepDims: true)
        let diff = tensor - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let norm = diff / sqrt(variance + MLXArray(eps))
        return (norm * gamma) + beta
    }

    /// Single incremental step update:
    /// - Parameters:
    ///   - x: Input vector of shape [Batch, inputDim]
    ///   - state: In-out NeuralState with shape [3, Batch, 68]
    /// - Returns: Fused output vector of shape [Batch, fusedDim]
    public func step(x: MLXArray, state: inout NeuralState) -> MLXArray {
        let fPrev = state.state[0] // [Batch, fastDim]
        let mPrev = state.state[1] // [Batch, mediumDim]
        let lPrev = state.state[2] // [Batch, longDim]

        // 1. Fast State Transition
        let fCandidate = tanh(matmul(x, fastWIn) + matmul(fPrev, fastWState) + fastBIn)
        let gFast = fastGate.forward(x: x, hPrev: fPrev)
        let fNext = ((MLXArray(Float(1.0)) - gFast) * fPrev) + (gFast * fCandidate)
        let fNorm = normalize(tensor: fNext, gamma: fastLnGamma, beta: fastLnBeta)

        // 2. Medium State Transition
        let mCandidate = tanh(matmul(x, medWIn) + matmul(mPrev, medWState) + medBIn)
        let gMed = medGate.forward(x: x, hPrev: mPrev)
        let mProt = sigmoid(medProtection)
        let mNext = mPrev + (gMed * mProt * (mCandidate - mPrev))
        let mNorm = normalize(tensor: mNext, gamma: medLnGamma, beta: medLnBeta)

        // 3. Long State Transition with MemoryProtection
        let lCandidate = tanh(matmul(x, longWIn) + matmul(lPrev, longWState) + longBIn)
        let gLong = longGate.forward(x: x, hPrev: lPrev)
        let lProt = sigmoid(longProtection)
        let lNext = lPrev + (gLong * lProt * (lCandidate - lPrev))
        let lNorm = normalize(tensor: lNext, gamma: longLnGamma, beta: longLnBeta)

        // 4. Update persistent state
        let updatedStateTensor = concatenated([
            expandedDimensions(fNext, axis: 0),
            expandedDimensions(mNext, axis: 0),
            expandedDimensions(lNext, axis: 0)
        ], axis: 0)
        state.state = updatedStateTensor

        // 5. State Fusion
        let fusedIn = concatenated([fNorm, mNorm, lNorm], axis: -1)
        return fusion.forward(concatenatedStates: fusedIn)
    }

    /// Full-sequence forward pass over a sequence of time steps [Batch, SequenceLength, inputDim].
    public func forwardSequence(
        xSequence: MLXArray,
        initialState: NeuralState
    ) -> (outputs: MLXArray, finalState: NeuralState) {
        let T = xSequence.dim(1)
        var fCurrent = initialState.state[0]
        var mCurrent = initialState.state[1]
        var lCurrent = initialState.state[2]

        var fusedOutputs = [MLXArray]()
        fusedOutputs.reserveCapacity(T)
        let mProt = sigmoid(medProtection)
        let lProt = sigmoid(longProtection)

        for t in 0..<T {
            let xT = xSequence[0..., t, 0...]

            // Fast
            let fCandidate = tanh(matmul(xT, fastWIn) + matmul(fCurrent, fastWState) + fastBIn)
            let gFast = fastGate.forward(x: xT, hPrev: fCurrent)
            let fNext = ((MLXArray(Float(1.0)) - gFast) * fCurrent) + (gFast * fCandidate)
            let fNorm = normalize(tensor: fNext, gamma: fastLnGamma, beta: fastLnBeta)
            fCurrent = fNext

            // Medium
            let mCandidate = tanh(matmul(xT, medWIn) + matmul(mCurrent, medWState) + medBIn)
            let gMed = medGate.forward(x: xT, hPrev: mCurrent)
            let mNext = mCurrent + (gMed * mProt * (mCandidate - mCurrent))
            let mNorm = normalize(tensor: mNext, gamma: medLnGamma, beta: medLnBeta)
            mCurrent = mNext

            // Long
            let lCandidate = tanh(matmul(xT, longWIn) + matmul(lCurrent, longWState) + longBIn)
            let gLong = longGate.forward(x: xT, hPrev: lCurrent)
            let lNext = lCurrent + (gLong * lProt * (lCandidate - lCurrent))
            let lNorm = normalize(tensor: lNext, gamma: longLnGamma, beta: longLnBeta)
            lCurrent = lNext

            // Fusion
            let fusedIn = concatenated([fNorm, mNorm, lNorm], axis: -1)
            let hFused = fusion.forward(concatenatedStates: fusedIn)
            fusedOutputs.append(expandedDimensions(hFused, axis: 1))
        }

        let outputSeq = concatenated(fusedOutputs, axis: 1)
        let finalStateTensor = concatenated([
            expandedDimensions(fCurrent, axis: 0),
            expandedDimensions(mCurrent, axis: 0),
            expandedDimensions(lCurrent, axis: 0)
        ], axis: 0)
        let finalNeuralState = NeuralState(state: finalStateTensor, lastTimestamp: initialState.lastTimestamp)

        return (outputSeq, finalNeuralState)
    }

    /// Fast forward pass over prompt sequence computing only final step output and final state.
    public func forwardPrompt(
        xSequence: MLXArray,
        initialState: NeuralState
    ) -> (lastFused: MLXArray, finalState: NeuralState) {
        let T = xSequence.dim(1)
        var fCurrent = initialState.state[0]
        var mCurrent = initialState.state[1]
        var lCurrent = initialState.state[2]
        let mProt = sigmoid(medProtection)
        let lProt = sigmoid(longProtection)

        for t in 0..<(T - 1) {
            let xT = xSequence[0..., t, 0...]

            // Fast
            let fCandidate = tanh(matmul(xT, fastWIn) + matmul(fCurrent, fastWState) + fastBIn)
            let gFast = fastGate.forward(x: xT, hPrev: fCurrent)
            fCurrent = ((MLXArray(Float(1.0)) - gFast) * fCurrent) + (gFast * fCandidate)

            // Medium
            let mCandidate = tanh(matmul(xT, medWIn) + matmul(mCurrent, medWState) + medBIn)
            let gMed = medGate.forward(x: xT, hPrev: mCurrent)
            mCurrent = mCurrent + (gMed * mProt * (mCandidate - mCurrent))

            // Long
            let lCandidate = tanh(matmul(xT, longWIn) + matmul(lCurrent, longWState) + longBIn)
            let gLong = longGate.forward(x: xT, hPrev: lCurrent)
            lCurrent = lCurrent + (gLong * lProt * (lCandidate - lCurrent))

            if (t + 1) % 256 == 0 {
                eval(fCurrent, mCurrent, lCurrent)
            }
        }

        // Final step T - 1
        let xLast = xSequence[0..., T - 1, 0...]
        let fCandidate = tanh(matmul(xLast, fastWIn) + matmul(fCurrent, fastWState) + fastBIn)
        let gFast = fastGate.forward(x: xLast, hPrev: fCurrent)
        let fNext = ((MLXArray(Float(1.0)) - gFast) * fCurrent) + (gFast * fCandidate)
        let fNorm = normalize(tensor: fNext, gamma: fastLnGamma, beta: fastLnBeta)

        let mCandidate = tanh(matmul(xLast, medWIn) + matmul(mCurrent, medWState) + medBIn)
        let gMed = medGate.forward(x: xLast, hPrev: mCurrent)
        let mNext = mCurrent + (gMed * mProt * (mCandidate - mCurrent))
        let mNorm = normalize(tensor: mNext, gamma: medLnGamma, beta: medLnBeta)

        let lCandidate = tanh(matmul(xLast, longWIn) + matmul(lCurrent, longWState) + longBIn)
        let gLong = longGate.forward(x: xLast, hPrev: lCurrent)
        let lNext = lCurrent + (gLong * lProt * (lCandidate - lCurrent))
        let lNorm = normalize(tensor: lNext, gamma: longLnGamma, beta: longLnBeta)

        let finalStateTensor = concatenated([
            expandedDimensions(fNext, axis: 0),
            expandedDimensions(mNext, axis: 0),
            expandedDimensions(lNext, axis: 0)
        ], axis: 0)
        let finalState = NeuralState(state: finalStateTensor, lastTimestamp: initialState.lastTimestamp)

        let fusedIn = concatenated([fNorm, mNorm, lNorm], axis: -1)
        let lastFused = fusion.forward(concatenatedStates: fusedIn)

        return (lastFused, finalState)
    }

    public var parameters: [String: MLXArray] {
        get {
            var params: [String: MLXArray] = [
                "fast_wIn": fastWIn,
                "fast_wState": fastWState,
                "fast_bIn": fastBIn,
                "fast_lnGamma": fastLnGamma,
                "fast_lnBeta": fastLnBeta,
                "med_wIn": medWIn,
                "med_wState": medWState,
                "med_bIn": medBIn,
                "med_protection": medProtection,
                "med_lnGamma": medLnGamma,
                "med_lnBeta": medLnBeta,
                "long_wIn": longWIn,
                "long_wState": longWState,
                "long_bIn": longBIn,
                "long_protection": longProtection,
                "long_lnGamma": longLnGamma,
                "long_lnBeta": longLnBeta
            ]
            for (k, v) in fastGate.parameters {
                params["fastGate_\(k)"] = v
            }
            for (k, v) in medGate.parameters {
                params["medGate_\(k)"] = v
            }
            for (k, v) in longGate.parameters {
                params["longGate_\(k)"] = v
            }
            for (k, v) in fusion.parameters {
                params["fusion_\(k)"] = v
            }
            return params
        }
        set {
            if let v = newValue["fast_wIn"]          { fastWIn = v }
            if let v = newValue["fast_wState"]       { fastWState = v }
            if let v = newValue["fast_bIn"]          { fastBIn = v }
            if let v = newValue["fast_lnGamma"]      { fastLnGamma = v }
            if let v = newValue["fast_lnBeta"]       { fastLnBeta = v }
            if let v = newValue["med_wIn"]           { medWIn = v }
            if let v = newValue["med_wState"]        { medWState = v }
            if let v = newValue["med_bIn"]           { medBIn = v }
            if let v = newValue["med_protection"]    { medProtection = v }
            if let v = newValue["med_lnGamma"]       { medLnGamma = v }
            if let v = newValue["med_lnBeta"]        { medLnBeta = v }
            if let v = newValue["long_wIn"]          { longWIn = v }
            if let v = newValue["long_wState"]       { longWState = v }
            if let v = newValue["long_bIn"]          { longBIn = v }
            if let v = newValue["long_protection"]   { longProtection = v }
            if let v = newValue["long_lnGamma"]      { longLnGamma = v }
            if let v = newValue["long_lnBeta"]       { longLnBeta = v }

            var fastGateParams = [String: MLXArray]()
            var medGateParams = [String: MLXArray]()
            var longGateParams = [String: MLXArray]()
            var fusionParams = [String: MLXArray]()
            for (k, v) in newValue {
                if k.hasPrefix("fastGate_") {
                    fastGateParams[String(k.dropFirst("fastGate_".count))] = v
                } else if k.hasPrefix("medGate_") {
                    medGateParams[String(k.dropFirst("medGate_".count))] = v
                } else if k.hasPrefix("longGate_") {
                    longGateParams[String(k.dropFirst("longGate_".count))] = v
                } else if k.hasPrefix("fusion_") {
                    fusionParams[String(k.dropFirst("fusion_".count))] = v
                }
            }
            if !fastGateParams.isEmpty { fastGate.parameters = fastGateParams }
            if !medGateParams.isEmpty  { medGate.parameters = medGateParams }
            if !longGateParams.isEmpty { longGate.parameters = longGateParams }
            if !fusionParams.isEmpty   { fusion.parameters = fusionParams }
        }
    }
}
