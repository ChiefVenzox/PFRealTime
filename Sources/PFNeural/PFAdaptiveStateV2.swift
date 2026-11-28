import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// PFAdaptiveStateV2: Enhanced Multi-Timescale Adaptive State Recurrence.
/// Implements:
/// 1. Stable softplus retention parameterization: a(t) = exp(-softplus(r(t))) in (0, 1).
/// 2. Half-life formula: t_{1/2} = ln(2) / softplus(r(t)).
/// 3. Cross-scale feedforward information coupling: Fast -> Mid -> Slow.
/// 4. Preserved O(log T) parallel associative prefix scan depth.
/// 5. Dynamic softmax timescale mixing router and RMS LayerNorm.
public final class PFAdaptiveStateV2: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let fastDim: Int
    public let midDim: Int
    public let slowDim: Int
    public var stateDim: Int { fastDim + midDim + slowDim }

    // Embedding table
    public var embedding: MLXArray // [vocabSize, embeddingDim]

    // Fast recurrence parameters (Band 1: fine local transitions)
    public var wR_fast: MLXArray   // [embeddingDim, fastDim]
    public var bR_fast: MLXArray   // [fastDim]
    public var wB_fast: MLXArray   // [embeddingDim, fastDim]
    public var bB_fast: MLXArray   // [fastDim]

    // Cross-scale coupling Fast -> Mid
    public var wFastToMid: MLXArray // [fastDim, midDim]

    // Mid recurrence parameters (Band 2: words & morphology)
    public var wR_mid: MLXArray    // [embeddingDim, midDim]
    public var bR_mid: MLXArray    // [midDim]
    public var wB_mid: MLXArray    // [embeddingDim, midDim]
    public var bB_mid: MLXArray    // [midDim]

    // Cross-scale coupling Mid -> Slow
    public var wMidToSlow: MLXArray // [midDim, slowDim]

    // Slow recurrence parameters (Band 3: long-range semantic context)
    public var wR_slow: MLXArray   // [embeddingDim, slowDim]
    public var bR_slow: MLXArray   // [slowDim]
    public var wB_slow: MLXArray   // [embeddingDim, slowDim]
    public var bB_slow: MLXArray   // [slowDim]

    // Dynamic timescale mixing router
    public var wMix: MLXArray      // [embeddingDim, 3]
    public var bMix: MLXArray      // [3]

    // Output projection, gating, LayerNorm, and logits head
    public var wProj: MLXArray     // [stateDim, stateDim]
    public var bProj: MLXArray     // [stateDim]
    public var wGate: MLXArray     // [embeddingDim, stateDim]
    public var bGate: MLXArray     // [stateDim]
    public var lnGamma: MLXArray   // [stateDim]
    public var lnBeta: MLXArray    // [stateDim]
    public var wOut: MLXArray      // [stateDim, vocabSize]
    public var bOut: MLXArray      // [vocabSize]

    private let eps: Float = 1e-5

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 352,
        fastDim: Int = 170,
        midDim: Int = 170,
        slowDim: Int = 172
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.fastDim = fastDim
        self.midDim = midDim
        self.slowDim = slowDim

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let fScale = Float(1.0 / sqrt(Double(fastDim)))
        let mScale = Float(1.0 / sqrt(Double(midDim)))
        let totalDim = fastDim + midDim + slowDim
        let totalScale = Float(1.0 / sqrt(Double(totalDim)))

        // 1. Embedding
        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * embScale

        // 2. Fast band (target retention ~0.25 -> softplus(r) ~ 1.386 -> r ~ 1.0)
        self.wR_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bR_fast = MLXArray([Float](repeating: 1.0, count: fastDim))
        self.wB_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bB_fast = MLXArray.zeros([fastDim])

        // 3. Fast -> Mid coupling
        self.wFastToMid = MLXRandom.normal([fastDim, midDim]) * fScale * 0.1

        // 4. Mid band (target retention ~0.70 -> softplus(r) ~ 0.357 -> r ~ -0.9)
        self.wR_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bR_mid = MLXArray([Float](repeating: -0.9, count: midDim))
        self.wB_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bB_mid = MLXArray.zeros([midDim])

        // 5. Mid -> Slow coupling
        self.wMidToSlow = MLXRandom.normal([midDim, slowDim]) * mScale * 0.1

        // 6. Slow band (target retention ~0.97 -> softplus(r) ~ 0.0305 -> r ~ -3.5)
        self.wR_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bR_slow = MLXArray([Float](repeating: -3.5, count: slowDim))
        self.wB_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bB_slow = MLXArray.zeros([slowDim])

        // 7. Dynamic router
        self.wMix = MLXRandom.normal([embeddingDim, 3]) * embScale
        self.bMix = MLXArray([Float(0.0), Float(0.0), Float(0.0)])

        // 8. Output projections & calibrated head
        self.wProj = MLXRandom.normal([totalDim, totalDim]) * totalScale
        self.bProj = MLXArray.zeros([totalDim])
        self.wGate = MLXRandom.normal([embeddingDim, totalDim]) * embScale
        self.bGate = MLXArray.zeros([totalDim])
        self.lnGamma = MLXArray.ones([totalDim])
        self.lnBeta = MLXArray.zeros([totalDim])
        self.wOut = MLXRandom.normal([totalDim, vocabSize]) * (totalScale * 0.05)
        self.bOut = MLXArray.zeros([vocabSize])
    }

    public var trainableParameterCount: Int {
        var total = 0
        for (_, p) in parameters {
            total += p.size
        }
        return total
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "embedding": embedding,
                "wR_fast": wR_fast, "bR_fast": bR_fast, "wB_fast": wB_fast, "bB_fast": bB_fast,
                "wFastToMid": wFastToMid,
                "wR_mid": wR_mid, "bR_mid": bR_mid, "wB_mid": wB_mid, "bB_mid": bB_mid,
                "wMidToSlow": wMidToSlow,
                "wR_slow": wR_slow, "bR_slow": bR_slow, "wB_slow": wB_slow, "bB_slow": bB_slow,
                "wMix": wMix, "bMix": bMix,
                "wProj": wProj, "bProj": bProj,
                "wGate": wGate, "bGate": bGate,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wOut": wOut, "bOut": bOut
            ]
        }
        set {
            if let v = newValue["embedding"]   { embedding = v }
            if let v = newValue["wR_fast"]     { wR_fast = v }
            if let v = newValue["bR_fast"]     { bR_fast = v }
            if let v = newValue["wB_fast"]     { wB_fast = v }
            if let v = newValue["bB_fast"]     { bB_fast = v }
            if let v = newValue["wFastToMid"]  { wFastToMid = v }
            if let v = newValue["wR_mid"]      { wR_mid = v }
            if let v = newValue["bR_mid"]      { bR_mid = v }
            if let v = newValue["wB_mid"]      { wB_mid = v }
            if let v = newValue["bB_mid"]      { bB_mid = v }
            if let v = newValue["wMidToSlow"]  { wMidToSlow = v }
            if let v = newValue["wR_slow"]     { wR_slow = v }
            if let v = newValue["bR_slow"]     { bR_slow = v }
            if let v = newValue["wB_slow"]     { wB_slow = v }
            if let v = newValue["bB_slow"]     { bB_slow = v }
            if let v = newValue["wMix"]        { wMix = v }
            if let v = newValue["bMix"]        { bMix = v }
            if let v = newValue["wProj"]       { wProj = v }
            if let v = newValue["bProj"]       { bProj = v }
            if let v = newValue["wGate"]       { wGate = v }
            if let v = newValue["bGate"]       { bGate = v }
            if let v = newValue["lnGamma"]     { lnGamma = v }
            if let v = newValue["lnBeta"]      { lnBeta = v }
            if let v = newValue["wOut"]        { wOut = v }
            if let v = newValue["bOut"]        { bOut = v }
        }
    }

    /// Retention gate computation: a(t) = exp(-softplus(r(t)))
    private func computeRetention(r: MLXArray) -> MLXArray {
        let sp = log(MLXArray(Float(1.0)) + exp(r))
        return exp(-sp)
    }

    public struct AdaptiveMultiStateV2: @unchecked Sendable {
        public var fastState: MLXArray
        public var midState: MLXArray
        public var slowState: MLXArray

        public init(fast: MLXArray, mid: MLXArray, slow: MLXArray) {
            self.fastState = fast
            self.midState = mid
            self.slowState = slow
        }
    }

    public func initialRecurrentState(batchSize: Int = 1) -> AdaptiveMultiStateV2 {
        AdaptiveMultiStateV2(
            fast: MLXArray.zeros([batchSize, fastDim]),
            mid: MLXArray.zeros([batchSize, midDim]),
            slow: MLXArray.zeros([batchSize, slowDim])
        )
    }

    /// Single O(1) step for real-time streaming inference with cross-scale coupling.
    public func step(token: Int, previousState: AdaptiveMultiStateV2) -> (newState: AdaptiveMultiStateV2, logits: MLXArray) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let x = embedding[tokArr].squeezed(axis: 1) // [1, embeddingDim]

        // 1. Fast recurrence
        let r_f = matmul(x, wR_fast) + bR_fast
        let a_f = computeRetention(r: r_f)
        let b_f = matmul(x, wB_fast) + bB_fast
        let s_f = (a_f * previousState.fastState) + b_f

        // 2. Mid recurrence with Fast -> Mid cross-scale coupling
        let r_m = matmul(x, wR_mid) + bR_mid
        let a_m = computeRetention(r: r_m)
        let b_m = matmul(x, wB_mid) + bB_mid + matmul(s_f, wFastToMid)
        let s_m = (a_m * previousState.midState) + b_m

        // 3. Slow recurrence with Mid -> Slow cross-scale coupling
        let r_s = matmul(x, wR_slow) + bR_slow
        let a_s = computeRetention(r: r_s)
        let b_s = matmul(x, wB_slow) + bB_slow + matmul(s_m, wMidToSlow)
        let s_s = (a_s * previousState.slowState) + b_s

        let newState = AdaptiveMultiStateV2(fast: s_f, mid: s_m, slow: s_s)

        // 4. Dynamic timescale mixing weights
        let mixLogits = matmul(x, wMix) + bMix // [1, 3]
        let mixWeights = softmax(mixLogits, axis: -1) // [1, 3]
        let wF = expandedDimensions(mixWeights[0..., 0], axis: -1)
        let wM = expandedDimensions(mixWeights[0..., 1], axis: -1)
        let wS = expandedDimensions(mixWeights[0..., 2], axis: -1)

        let fusedS = concatenated([s_f * wF, s_m * wM, s_s * wS], axis: -1)

        // 5. Non-linear projection + LayerNorm + Logits
        let proj = matmul(fusedS, wProj) + bProj
        let geluProj = proj * sigmoid(MLXArray(Float(1.702)) * proj)
        let gate = sigmoid(matmul(x, wGate) + bGate)
        let gatedOutput = geluProj * gate

        let mean = gatedOutput.mean(axis: -1, keepDims: true)
        let variance = ((gatedOutput - mean) * (gatedOutput - mean)).mean(axis: -1, keepDims: true)
        let normed = (gatedOutput - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (newState, logits)
    }

    /// Parallel scan forward pass evaluating multi-timescale recurrence in O(log T) steps.
    public func forwardParallelScan(
        tokens: MLXArray,
        initialState: AdaptiveMultiStateV2? = nil
    ) -> (logits: MLXArray, finalState: AdaptiveMultiStateV2) {
        let inputTokens = (tokens.ndim == 1) ? expandedDimensions(tokens, axis: 0) : tokens
        let T = inputTokens.dim(1)
        let xSeq = embedding[inputTokens] // [B, T, embeddingDim]

        // 1. Evaluate Fast Recurrence via Parallel Scan
        let rSeq_fast = matmul(xSeq, wR_fast) + bR_fast
        let aSeq_fast = computeRetention(r: rSeq_fast)
        let bSeq_fast = matmul(xSeq, wB_fast) + bB_fast
        let fullFast = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_fast,
            inputs: bSeq_fast,
            initialState: initialState?.fastState
        )

        // 2. Feed Fast -> Mid cross-scale coupling into Mid inputs
        let fastCoupling = matmul(fullFast, wFastToMid)
        let rSeq_mid = matmul(xSeq, wR_mid) + bR_mid
        let aSeq_mid = computeRetention(r: rSeq_mid)
        let bSeq_mid = matmul(xSeq, wB_mid) + bB_mid + fastCoupling
        let fullMid = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_mid,
            inputs: bSeq_mid,
            initialState: initialState?.midState
        )

        // 3. Feed Mid -> Slow cross-scale coupling into Slow inputs
        let midCoupling = matmul(fullMid, wMidToSlow)
        let rSeq_slow = matmul(xSeq, wR_slow) + bR_slow
        let aSeq_slow = computeRetention(r: rSeq_slow)
        let bSeq_slow = matmul(xSeq, wB_slow) + bB_slow + midCoupling
        let fullSlow = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_slow,
            inputs: bSeq_slow,
            initialState: initialState?.slowState
        )

        let finalMultiState = AdaptiveMultiStateV2(
            fast: fullFast[0..., T - 1, 0...],
            mid: fullMid[0..., T - 1, 0...],
            slow: fullSlow[0..., T - 1, 0...]
        )

        // 4. Dynamic Timescale Mixing
        let mixLogits = matmul(xSeq, wMix) + bMix // [B, T, 3]
        let mixWeights = softmax(mixLogits, axis: -1) // [B, T, 3]
        let wF = expandedDimensions(mixWeights[0..., 0..., 0], axis: -1)
        let wM = expandedDimensions(mixWeights[0..., 0..., 1], axis: -1)
        let wS = expandedDimensions(mixWeights[0..., 0..., 2], axis: -1)

        let fusedSeq = concatenated([fullFast * wF, fullMid * wM, fullSlow * wS], axis: -1) // [B, T, stateDim]

        // 5. Non-linear Gated FFN + LayerNorm + Logits Head
        let proj = matmul(fusedSeq, wProj) + bProj
        let geluProj = proj * sigmoid(MLXArray(Float(1.702)) * proj)
        let gate = sigmoid(matmul(xSeq, wGate) + bGate)
        let gatedOutput = geluProj * gate

        let mean = gatedOutput.mean(axis: -1, keepDims: true)
        let variance = ((gatedOutput - mean) * (gatedOutput - mean)).mean(axis: -1, keepDims: true)
        let normed = (gatedOutput - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (logits, finalMultiState)
    }
}
