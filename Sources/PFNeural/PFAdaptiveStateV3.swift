import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// PFAdaptiveStateV3: 4-Band Long-Horizon Multi-Timescale Adaptive State Recurrence.
/// Key Innovations in Phase 19:
/// 1. 4 Calibrated Timescale Bands (Fast, Mid, Slow, Ultra-Slow):
///    - Fast: r = +1.5 -> t_{1/2} ≈ 0.35 bytes (sub-byte / UTF-8 continuation)
///    - Mid:  r = -0.5 -> t_{1/2} ≈ 1.46 bytes (local morphemic letters)
///    - Slow: r = -2.5 -> t_{1/2} ≈ 8.54 bytes (words / phrases)
///    - Ultra-Slow: r = -6.5 -> t_{1/2} ≈ 460.8 bytes (discourse & sentence context up to 512B)
/// 2. Selective Input Gating (Write Filter) on Slow & Ultra-Slow bands to reject distractor noise.
/// 3. State RMSNorm scaling per band to eliminate recurrent state explosion and stabilize logit variance.
/// 4. O(log T) Parallel Associative Scan support with initial state propagation for TBPTT.
public final class PFAdaptiveStateV3: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let fastDim: Int
    public let midDim: Int
    public let slowDim: Int
    public let ultraDim: Int
    public var stateDim: Int { fastDim + midDim + slowDim + ultraDim }

    // Embedding table
    public var embedding: MLXArray // [vocabSize, embeddingDim]

    // Band 1: Fast recurrence
    public var wR_fast: MLXArray   // [embeddingDim, fastDim]
    public var bR_fast: MLXArray   // [fastDim]
    public var wB_fast: MLXArray   // [embeddingDim, fastDim]
    public var bB_fast: MLXArray   // [fastDim]
    public var normGamma_fast: MLXArray // [fastDim]

    // Cross-scale coupling: Fast -> Mid
    public var wFastToMid: MLXArray // [fastDim, midDim]

    // Band 2: Mid recurrence
    public var wR_mid: MLXArray    // [embeddingDim, midDim]
    public var bR_mid: MLXArray    // [midDim]
    public var wB_mid: MLXArray    // [embeddingDim, midDim]
    public var bB_mid: MLXArray    // [midDim]
    public var normGamma_mid: MLXArray // [midDim]

    // Cross-scale coupling: Mid -> Slow
    public var wMidToSlow: MLXArray // [midDim, slowDim]

    // Band 3: Slow recurrence with Selective Write Gating
    public var wR_slow: MLXArray   // [embeddingDim, slowDim]
    public var bR_slow: MLXArray   // [slowDim]
    public var wB_slow: MLXArray   // [embeddingDim, slowDim]
    public var bB_slow: MLXArray   // [slowDim]
    public var wWrite_slow: MLXArray // [embeddingDim, slowDim]
    public var bWrite_slow: MLXArray // [slowDim]
    public var normGamma_slow: MLXArray // [slowDim]

    // Cross-scale coupling: Slow -> Ultra-Slow
    public var wSlowToUltra: MLXArray // [slowDim, ultraDim]

    // Band 4: Ultra-Slow recurrence with Selective Write Gating (Half-Life ~460 bytes)
    public var wR_ultra: MLXArray  // [embeddingDim, ultraDim]
    public var bR_ultra: MLXArray  // [ultraDim]
    public var wB_ultra: MLXArray  // [embeddingDim, ultraDim]
    public var bB_ultra: MLXArray  // [ultraDim]
    public var wWrite_ultra: MLXArray // [embeddingDim, ultraDim]
    public var bWrite_ultra: MLXArray // [ultraDim]
    public var normGamma_ultra: MLXArray // [ultraDim]

    // 4-Way Timescale Mixing Router
    public var wMix: MLXArray      // [embeddingDim, 4]
    public var bMix: MLXArray      // [4]

    // Output Projections, Gated FFN, LayerNorm, and Output Head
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
        fastDim: Int = 128,
        midDim: Int = 128,
        slowDim: Int = 128,
        ultraDim: Int = 128
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.fastDim = fastDim
        self.midDim = midDim
        self.slowDim = slowDim
        self.ultraDim = ultraDim

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let fScale = Float(1.0 / sqrt(Double(fastDim)))
        let mScale = Float(1.0 / sqrt(Double(midDim)))
        let sScale = Float(1.0 / sqrt(Double(slowDim)))
        let totalDim = fastDim + midDim + slowDim + ultraDim
        let totalScale = Float(1.0 / sqrt(Double(totalDim)))

        // 1. Embedding
        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * embScale

        // 2. Fast Band (r = +1.5 -> softplus(1.5) = 1.701 -> retention a ≈ 0.182 -> t_{1/2} ≈ 0.40 B)
        self.wR_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bR_fast = MLXArray([Float](repeating: 1.5, count: fastDim))
        self.wB_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bB_fast = MLXArray.zeros([fastDim])
        self.normGamma_fast = MLXArray.ones([fastDim])

        // 3. Fast -> Mid Coupling
        self.wFastToMid = MLXRandom.normal([fastDim, midDim]) * fScale * 0.1

        // 4. Mid Band (r = -0.5 -> softplus(-0.5) = 0.474 -> retention a ≈ 0.622 -> t_{1/2} ≈ 1.46 B)
        self.wR_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bR_mid = MLXArray([Float](repeating: -0.5, count: midDim))
        self.wB_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bB_mid = MLXArray.zeros([midDim])
        self.normGamma_mid = MLXArray.ones([midDim])

        // 5. Mid -> Slow Coupling
        self.wMidToSlow = MLXRandom.normal([midDim, slowDim]) * mScale * 0.1

        // 6. Slow Band (r = -2.5 -> softplus(-2.5) = 0.0789 -> retention a ≈ 0.924 -> t_{1/2} ≈ 8.78 B)
        self.wR_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bR_slow = MLXArray([Float](repeating: -2.5, count: slowDim))
        self.wB_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bB_slow = MLXArray.zeros([slowDim])
        self.wWrite_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bWrite_slow = MLXArray.zeros([slowDim])
        self.normGamma_slow = MLXArray.ones([slowDim])

        // 7. Slow -> Ultra-Slow Coupling
        self.wSlowToUltra = MLXRandom.normal([slowDim, ultraDim]) * sScale * 0.1

        // 8. Ultra-Slow Band (r = -6.5 -> softplus(-6.5) = 0.001504 -> retention a ≈ 0.9985 -> t_{1/2} ≈ 460.8 B)
        self.wR_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bR_ultra = MLXArray([Float](repeating: -6.5, count: ultraDim))
        self.wB_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bB_ultra = MLXArray.zeros([ultraDim])
        self.wWrite_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bWrite_ultra = MLXArray.zeros([ultraDim])
        self.normGamma_ultra = MLXArray.ones([ultraDim])

        // 9. 4-Way Timescale Mixing Router
        self.wMix = MLXRandom.normal([embeddingDim, 4]) * embScale
        self.bMix = MLXArray.zeros([4])

        // 10. Output Gated FFN + Calibrated Output Head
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
        parameters.values.reduce(0) { $0 + $1.size }
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "embedding": embedding,
                "wR_fast": wR_fast, "bR_fast": bR_fast, "wB_fast": wB_fast, "bB_fast": bB_fast,
                "normGamma_fast": normGamma_fast,
                "wFastToMid": wFastToMid,
                "wR_mid": wR_mid, "bR_mid": bR_mid, "wB_mid": wB_mid, "bB_mid": bB_mid,
                "normGamma_mid": normGamma_mid,
                "wMidToSlow": wMidToSlow,
                "wR_slow": wR_slow, "bR_slow": bR_slow, "wB_slow": wB_slow, "bB_slow": bB_slow,
                "wWrite_slow": wWrite_slow, "bWrite_slow": bWrite_slow,
                "normGamma_slow": normGamma_slow,
                "wSlowToUltra": wSlowToUltra,
                "wR_ultra": wR_ultra, "bR_ultra": bR_ultra, "wB_ultra": wB_ultra, "bB_ultra": bB_ultra,
                "wWrite_ultra": wWrite_ultra, "bWrite_ultra": bWrite_ultra,
                "normGamma_ultra": normGamma_ultra,
                "wMix": wMix, "bMix": bMix,
                "wProj": wProj, "bProj": bProj,
                "wGate": wGate, "bGate": bGate,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wOut": wOut, "bOut": bOut
            ]
        }
        set {
            if let v = newValue["embedding"]       { embedding = v }
            if let v = newValue["wR_fast"]         { wR_fast = v }
            if let v = newValue["bR_fast"]         { bR_fast = v }
            if let v = newValue["wB_fast"]         { wB_fast = v }
            if let v = newValue["bB_fast"]         { bB_fast = v }
            if let v = newValue["normGamma_fast"]   { normGamma_fast = v }
            if let v = newValue["wFastToMid"]      { wFastToMid = v }
            if let v = newValue["wR_mid"]          { wR_mid = v }
            if let v = newValue["bR_mid"]          { bR_mid = v }
            if let v = newValue["wB_mid"]          { wB_mid = v }
            if let v = newValue["bB_mid"]          { bB_mid = v }
            if let v = newValue["normGamma_mid"]   { normGamma_mid = v }
            if let v = newValue["wMidToSlow"]      { wMidToSlow = v }
            if let v = newValue["wR_slow"]         { wR_slow = v }
            if let v = newValue["bR_slow"]         { bR_slow = v }
            if let v = newValue["wB_slow"]         { wB_slow = v }
            if let v = newValue["bB_slow"]         { bB_slow = v }
            if let v = newValue["wWrite_slow"]     { wWrite_slow = v }
            if let v = newValue["bWrite_slow"]     { bWrite_slow = v }
            if let v = newValue["normGamma_slow"]  { normGamma_slow = v }
            if let v = newValue["wSlowToUltra"]    { wSlowToUltra = v }
            if let v = newValue["wR_ultra"]        { wR_ultra = v }
            if let v = newValue["bR_ultra"]        { bR_ultra = v }
            if let v = newValue["wB_ultra"]        { wB_ultra = v }
            if let v = newValue["bB_ultra"]        { bB_ultra = v }
            if let v = newValue["wWrite_ultra"]    { wWrite_ultra = v }
            if let v = newValue["bWrite_ultra"]    { bWrite_ultra = v }
            if let v = newValue["normGamma_ultra"] { normGamma_ultra = v }
            if let v = newValue["wMix"]            { wMix = v }
            if let v = newValue["bMix"]            { bMix = v }
            if let v = newValue["wProj"]           { wProj = v }
            if let v = newValue["bProj"]           { bProj = v }
            if let v = newValue["wGate"]           { wGate = v }
            if let v = newValue["bGate"]           { bGate = v }
            if let v = newValue["lnGamma"]         { lnGamma = v }
            if let v = newValue["lnBeta"]          { lnBeta = v }
            if let v = newValue["wOut"]            { wOut = v }
            if let v = newValue["bOut"]            { bOut = v }
        }
    }

    /// Continuous softplus retention computation: a(t) = exp(-softplus(r(t)))
    private func computeRetention(r: MLXArray) -> MLXArray {
        let sp = log(MLXArray(Float(1.0)) + exp(r))
        return exp(-sp)
    }

    /// Public helper for testing effective retention factors across the 4 bands
    public func effectiveRetentionFactors() -> (fast: MLXArray, mid: MLXArray, slow: MLXArray, ultra: MLXArray) {
        let a_f = computeRetention(r: bR_fast)
        let a_m = computeRetention(r: bR_mid)
        let a_s = computeRetention(r: bR_slow)
        let a_u = computeRetention(r: bR_ultra)
        return (a_f, a_m, a_s, a_u)
    }

    /// Public helper for testing selective write gates
    public func computeWriteGates(embedded: MLXArray) -> (slow: MLXArray, ultra: MLXArray) {
        let gSlow = sigmoid(matmul(embedded, wWrite_slow) + bWrite_slow)
        let gUltra = sigmoid(matmul(embedded, wWrite_ultra) + bWrite_ultra)
        return (gSlow, gUltra)
    }

    public struct AdaptiveMultiStateV3: @unchecked Sendable {
        public var fastState: MLXArray
        public var midState: MLXArray
        public var slowState: MLXArray
        public var ultraState: MLXArray

        public init(fast: MLXArray, mid: MLXArray, slow: MLXArray, ultra: MLXArray) {
            self.fastState = fast
            self.midState = mid
            self.slowState = slow
            self.ultraState = ultra
        }
    }

    public func initialRecurrentState(batchSize: Int = 1) -> AdaptiveMultiStateV3 {
        AdaptiveMultiStateV3(
            fast: MLXArray.zeros([batchSize, fastDim]),
            mid: MLXArray.zeros([batchSize, midDim]),
            slow: MLXArray.zeros([batchSize, slowDim]),
            ultra: MLXArray.zeros([batchSize, ultraDim])
        )
    }

    /// Single O(1) step for real-time streaming inference with 4-band cross-scale coupling.
    public func step(token: Int, previousState: AdaptiveMultiStateV3) -> (newState: AdaptiveMultiStateV3, logits: MLXArray) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let x = embedding[tokArr].squeezed(axis: 1) // [1, embeddingDim]

        // 1. Fast recurrence
        let r_f = matmul(x, wR_fast) + bR_fast
        let a_f = computeRetention(r: r_f)
        let b_f = matmul(x, wB_fast) + bB_fast
        let s_f = (a_f * previousState.fastState) + b_f
        let s_f_norm = (s_f / (sqrt(mean(s_f * s_f, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_fast

        // 2. Mid recurrence with Fast -> Mid coupling
        let r_m = matmul(x, wR_mid) + bR_mid
        let a_m = computeRetention(r: r_m)
        let b_m = matmul(x, wB_mid) + bB_mid + matmul(s_f_norm, wFastToMid)
        let s_m = (a_m * previousState.midState) + b_m
        let s_m_norm = (s_m / (sqrt(mean(s_m * s_m, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_mid

        // 3. Slow recurrence with Selective Write Gating and Mid -> Slow coupling
        let r_s = matmul(x, wR_slow) + bR_slow
        let a_s = computeRetention(r: r_s)
        let gWrite_s = sigmoid(matmul(x, wWrite_slow) + bWrite_slow)
        let b_s = (matmul(x, wB_slow) + bB_slow) * gWrite_s + matmul(s_m_norm, wMidToSlow)
        let s_s = (a_s * previousState.slowState) + b_s
        let s_s_norm = (s_s / (sqrt(mean(s_s * s_s, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_slow

        // 4. Ultra-Slow recurrence with Selective Write Gating (long-range discourse retention)
        let r_u = matmul(x, wR_ultra) + bR_ultra
        let a_u = computeRetention(r: r_u)
        let gWrite_u = sigmoid(matmul(x, wWrite_ultra) + bWrite_ultra)
        let b_u = (matmul(x, wB_ultra) + bB_ultra) * gWrite_u + matmul(s_s_norm, wSlowToUltra)
        let s_u = (a_u * previousState.ultraState) + b_u
        let s_u_norm = (s_u / (sqrt(mean(s_u * s_u, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_ultra

        let newState = AdaptiveMultiStateV3(fast: s_f, mid: s_m, slow: s_s, ultra: s_u)

        // 5. Dynamic 4-Way Timescale Mixing
        let mixLogits = matmul(x, wMix) + bMix // [1, 4]
        let mixWeights = softmax(mixLogits, axis: -1) // [1, 4]
        let wF = expandedDimensions(mixWeights[0..., 0], axis: -1)
        let wM = expandedDimensions(mixWeights[0..., 1], axis: -1)
        let wS = expandedDimensions(mixWeights[0..., 2], axis: -1)
        let wU = expandedDimensions(mixWeights[0..., 3], axis: -1)

        let fusedS = concatenated([s_f_norm * wF, s_m_norm * wM, s_s_norm * wS, s_u_norm * wU], axis: -1)

        // 6. Gated FFN + LayerNorm + Logits Head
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

    /// Parallel scan forward pass evaluating 4-timescale recurrence in O(log T) steps.
    public func forwardParallelScan(
        tokens: MLXArray,
        initialState: AdaptiveMultiStateV3? = nil
    ) -> (logits: MLXArray, finalState: AdaptiveMultiStateV3) {
        let inputTokens = (tokens.ndim == 1) ? expandedDimensions(tokens, axis: 0) : tokens
        let T = inputTokens.dim(1)
        let xSeq = embedding[inputTokens] // [B, T, embeddingDim]

        // 1. Fast band
        let rSeq_f = matmul(xSeq, wR_fast) + bR_fast
        let aSeq_f = computeRetention(r: rSeq_f)
        let bSeq_f = matmul(xSeq, wB_fast) + bB_fast
        let fullFast = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_f,
            inputs: bSeq_f,
            initialState: initialState?.fastState
        )
        let fullFastNorm = (fullFast / (sqrt(mean(fullFast * fullFast, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_fast

        // 2. Mid band (conditioned on Fast)
        let fastCoupling = matmul(fullFastNorm, wFastToMid)
        let rSeq_m = matmul(xSeq, wR_mid) + bR_mid
        let aSeq_m = computeRetention(r: rSeq_m)
        let bSeq_m = matmul(xSeq, wB_mid) + bB_mid + fastCoupling
        let fullMid = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_m,
            inputs: bSeq_m,
            initialState: initialState?.midState
        )
        let fullMidNorm = (fullMid / (sqrt(mean(fullMid * fullMid, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_mid

        // 3. Slow band (Selective Write Gate + Mid Coupling)
        let midCoupling = matmul(fullMidNorm, wMidToSlow)
        let rSeq_s = matmul(xSeq, wR_slow) + bR_slow
        let aSeq_s = computeRetention(r: rSeq_s)
        let gWriteSeq_s = sigmoid(matmul(xSeq, wWrite_slow) + bWrite_slow)
        let bSeq_s = (matmul(xSeq, wB_slow) + bB_slow) * gWriteSeq_s + midCoupling
        let fullSlow = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_s,
            inputs: bSeq_s,
            initialState: initialState?.slowState
        )
        let fullSlowNorm = (fullSlow / (sqrt(mean(fullSlow * fullSlow, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_slow

        // 4. Ultra-Slow band (Selective Write Gate + Slow Coupling)
        let slowCoupling = matmul(fullSlowNorm, wSlowToUltra)
        let rSeq_u = matmul(xSeq, wR_ultra) + bR_ultra
        let aSeq_u = computeRetention(r: rSeq_u)
        let gWriteSeq_u = sigmoid(matmul(xSeq, wWrite_ultra) + bWrite_ultra)
        let bSeq_u = (matmul(xSeq, wB_ultra) + bB_ultra) * gWriteSeq_u + slowCoupling
        let fullUltra = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_u,
            inputs: bSeq_u,
            initialState: initialState?.ultraState
        )
        let fullUltraNorm = (fullUltra / (sqrt(mean(fullUltra * fullUltra, axis: -1, keepDims: true)) + MLXArray(eps))) * normGamma_ultra

        let finalMultiState = AdaptiveMultiStateV3(
            fast: fullFast[0..., T - 1, 0...],
            mid: fullMid[0..., T - 1, 0...],
            slow: fullSlow[0..., T - 1, 0...],
            ultra: fullUltra[0..., T - 1, 0...]
        )

        // 5. Dynamic 4-Way Timescale Mixing
        let mixLogits = matmul(xSeq, wMix) + bMix // [B, T, 4]
        let mixWeights = softmax(mixLogits, axis: -1) // [B, T, 4]
        let wF = expandedDimensions(mixWeights[0..., 0..., 0], axis: -1)
        let wM = expandedDimensions(mixWeights[0..., 0..., 1], axis: -1)
        let wS = expandedDimensions(mixWeights[0..., 0..., 2], axis: -1)
        let wU = expandedDimensions(mixWeights[0..., 0..., 3], axis: -1)

        let fusedSeq = concatenated([fullFastNorm * wF, fullMidNorm * wM, fullSlowNorm * wS, fullUltraNorm * wU], axis: -1)

        // 6. Gated FFN + LayerNorm + Logits Head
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
