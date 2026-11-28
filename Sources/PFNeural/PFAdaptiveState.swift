import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Multi-Timescale Adaptive State Architecture (`PFAdaptiveState`).
///
/// Theoretical Mathematical Foundation:
/// 1. Decoupled Multi-Timescale State Recurrences:
///    The hidden state is partitioned into three independent timescale bands:
///      - Fast Band:  S_fast(t) = a_fast(t) ⊙ S_fast(t-1) + b_fast(t)   [Local phonotactics / n-grams, half-life ~1 byte]
///      - Mid Band:   S_mid(t)  = a_mid(t)  ⊙ S_mid(t-1)  + b_mid(t)    [Morphology & words, half-life ~4-8 bytes]
///      - Slow Band:  S_slow(t) = a_slow(t) ⊙ S_slow(t-1) + b_slow(t)   [Syntax & long-range context, half-life ~32-128 bytes]
///
/// 2. Associative Prefix Scan Independence:
///    Because each timescale band k ∈ {fast, mid, slow} computes decay factors a_k(t) = σ(W_a,k X(t) + b_a,k)
///    and input injections b_k(t) = W_b,k X(t) + b_b,k solely from the current input token embedding X(t),
///    the recurrence within each band is strictly linear and associative.
///    Therefore, each timescale band is evaluated in parallel using logarithmic-depth prefix scans: O(log T).
///
/// 3. Dynamic Learned Timescale Mixing:
///    At each time step t, the multi-timescale states are combined via an input-dependent gating network:
///      g_mix(t) = softmax(W_mix * X(t) + b_mix) ∈ R^3
///      S_fused(t) = [ g_mix,0 * S_fast(t) ; g_mix,1 * S_mid(t) ; g_mix,2 * S_slow(t) ]
///      Y(t) = GELU(W_proj * S_fused(t) + b_proj) ⊙ σ(W_gate * X(t) + b_gate)
public final class PFAdaptiveState: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let fastDim: Int
    public let midDim: Int
    public let slowDim: Int
    public var totalStateDim: Int { fastDim + midDim + slowDim }

    // Embedding Table
    public var embedding: MLXArray            // [vocabSize, embeddingDim]

    // Fast Timescale Parameters (Prior: low retention, rapid decay)
    public var wA_fast: MLXArray              // [embeddingDim, fastDim]
    public var bA_fast: MLXArray              // [fastDim]
    public var wB_fast: MLXArray              // [embeddingDim, fastDim]
    public var bB_fast: MLXArray              // [fastDim]

    // Mid Timescale Parameters (Prior: balanced retention)
    public var wA_mid: MLXArray               // [embeddingDim, midDim]
    public var bA_mid: MLXArray               // [midDim]
    public var wB_mid: MLXArray               // [embeddingDim, midDim]
    public var bB_mid: MLXArray               // [midDim]

    // Slow Timescale Parameters (Prior: high retention near 1.0)
    public var wA_slow: MLXArray              // [embeddingDim, slowDim]
    public var bA_slow: MLXArray              // [slowDim]
    public var wB_slow: MLXArray              // [embeddingDim, slowDim]
    public var bB_slow: MLXArray              // [slowDim]

    // Learned Timescale Mixing Router
    public var wMix: MLXArray                 // [embeddingDim, 3]
    public var bMix: MLXArray                 // [3]

    // Non-linear Representation & Gate
    public var wProj: MLXArray                // [totalStateDim, totalStateDim]
    public var bProj: MLXArray                // [totalStateDim]
    public var wGate: MLXArray                // [embeddingDim, totalStateDim]
    public var bGate: MLXArray                // [totalStateDim]

    // Normalization & Output Logits
    public var lnGamma: MLXArray              // [totalStateDim]
    public var lnBeta: MLXArray               // [totalStateDim]
    public var wOut: MLXArray                 // [totalStateDim, vocabSize]
    public var bOut: MLXArray                 // [vocabSize]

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
        let totalDim = fastDim + midDim + slowDim

        let inScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let stateScale = Float(1.0 / sqrt(Double(totalDim)))

        // Embedding
        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * inScale

        // Fast band: bias initialized to -1.0 -> sigmoid(-1.0) ≈ 0.27 (rapid decay)
        self.wA_fast = MLXRandom.normal([embeddingDim, fastDim]) * inScale
        self.bA_fast = MLXArray([Float](repeating: -1.0, count: fastDim))
        self.wB_fast = MLXRandom.normal([embeddingDim, fastDim]) * inScale
        self.bB_fast = MLXArray.zeros([fastDim])

        // Mid band: bias initialized to +1.0 -> sigmoid(+1.0) ≈ 0.73 (intermediate decay)
        self.wA_mid = MLXRandom.normal([embeddingDim, midDim]) * inScale
        self.bA_mid = MLXArray([Float](repeating: 1.0, count: midDim))
        self.wB_mid = MLXRandom.normal([embeddingDim, midDim]) * inScale
        self.bB_mid = MLXArray.zeros([midDim])

        // Slow band: bias initialized to +3.5 -> sigmoid(+3.5) ≈ 0.97 (long retention)
        self.wA_slow = MLXRandom.normal([embeddingDim, slowDim]) * inScale
        self.bA_slow = MLXArray([Float](repeating: 3.5, count: slowDim))
        self.wB_slow = MLXRandom.normal([embeddingDim, slowDim]) * inScale
        self.bB_slow = MLXArray.zeros([slowDim])

        // Timescale Mixing Router (initialized uniform)
        self.wMix = MLXRandom.normal([embeddingDim, 3]) * (inScale * 0.1)
        self.bMix = MLXArray.zeros([3])

        // Representation projection & gate
        self.wProj = MLXRandom.normal([totalDim, totalDim]) * stateScale
        self.bProj = MLXArray.zeros([totalDim])
        self.wGate = MLXRandom.normal([embeddingDim, totalDim]) * inScale
        self.bGate = MLXArray.zeros([totalDim])

        // LayerNorm & Head (initialized small for well-calibrated loss)
        self.lnGamma = MLXArray.ones([totalDim])
        self.lnBeta = MLXArray.zeros([totalDim])
        self.wOut = MLXRandom.normal([totalDim, vocabSize]) * (stateScale * 0.5)
        self.bOut = MLXArray.zeros([vocabSize])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "embedding": embedding,
                "wA_fast": wA_fast, "bA_fast": bA_fast, "wB_fast": wB_fast, "bB_fast": bB_fast,
                "wA_mid": wA_mid,   "bA_mid": bA_mid,   "wB_mid": wB_mid,   "bB_mid": bB_mid,
                "wA_slow": wA_slow, "bA_slow": bA_slow, "wB_slow": wB_slow, "bB_slow": bB_slow,
                "wMix": wMix,       "bMix": bMix,
                "wProj": wProj,     "bProj": bProj,
                "wGate": wGate,     "bGate": bGate,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wOut": wOut,       "bOut": bOut
            ]
        }
        set {
            if let v = newValue["embedding"] { embedding = v }
            if let v = newValue["wA_fast"] { wA_fast = v }
            if let v = newValue["bA_fast"] { bA_fast = v }
            if let v = newValue["wB_fast"] { wB_fast = v }
            if let v = newValue["bB_fast"] { bB_fast = v }
            if let v = newValue["wA_mid"]   { wA_mid = v }
            if let v = newValue["bA_mid"]   { bA_mid = v }
            if let v = newValue["wB_mid"]   { wB_mid = v }
            if let v = newValue["bB_mid"]   { bB_mid = v }
            if let v = newValue["wA_slow"] { wA_slow = v }
            if let v = newValue["bA_slow"] { bA_slow = v }
            if let v = newValue["wB_slow"] { wB_slow = v }
            if let v = newValue["bB_slow"] { bB_slow = v }
            if let v = newValue["wMix"]     { wMix = v }
            if let v = newValue["bMix"]     { bMix = v }
            if let v = newValue["wProj"]   { wProj = v }
            if let v = newValue["bProj"]   { bProj = v }
            if let v = newValue["wGate"]   { wGate = v }
            if let v = newValue["bGate"]   { bGate = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"]  { lnBeta = v }
            if let v = newValue["wOut"]    { wOut = v }
            if let v = newValue["bOut"]    { bOut = v }
        }
    }

    public var trainableParameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    public struct AdaptiveMultiState: @unchecked Sendable {
        public var fastState: MLXArray  // [B, fastDim]
        public var midState: MLXArray   // [B, midDim]
        public var slowState: MLXArray  // [B, slowDim]

        public init(fast: MLXArray, mid: MLXArray, slow: MLXArray) {
            self.fastState = fast
            self.midState = mid
            self.slowState = slow
        }
    }

    public func initialRecurrentState(batchSize: Int = 1) -> AdaptiveMultiState {
        AdaptiveMultiState(
            fast: MLXArray.zeros([batchSize, fastDim]),
            mid: MLXArray.zeros([batchSize, midDim]),
            slow: MLXArray.zeros([batchSize, slowDim])
        )
    }

    /// Single O(1) step for real-time continuous byte streaming.
    public func step(token: Int, previousState: AdaptiveMultiState) -> (newState: AdaptiveMultiState, logits: MLXArray) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let x = embedding[tokArr].squeezed(axis: 1) // [1, embeddingDim]

        // Fast recurrence
        let a_f = sigmoid(matmul(x, wA_fast) + bA_fast)
        let b_f = matmul(x, wB_fast) + bB_fast
        let s_f = (a_f * previousState.fastState) + b_f

        // Mid recurrence
        let a_m = sigmoid(matmul(x, wA_mid) + bA_mid)
        let b_m = matmul(x, wB_mid) + bB_mid
        let s_m = (a_m * previousState.midState) + b_m

        // Slow recurrence
        let a_s = sigmoid(matmul(x, wA_slow) + bA_slow)
        let b_s = matmul(x, wB_slow) + bB_slow
        let s_s = (a_s * previousState.slowState) + b_s

        let newState = AdaptiveMultiState(fast: s_f, mid: s_m, slow: s_s)

        // Dynamic timescale mixing weights
        let mixLogits = matmul(x, wMix) + bMix // [1, 3]
        let mixWeights = softmax(mixLogits, axis: -1) // [1, 3]
        let wF = mixWeights[0..., 0...0]
        let wM = mixWeights[0..., 1...1]
        let wS = mixWeights[0..., 2...2]

        let fusedS = concatenated([s_f * wF, s_m * wM, s_s * wS], axis: -1)

        // Non-linear projection + LayerNorm + Logits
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
        initialState: AdaptiveMultiState? = nil
    ) -> (logits: MLXArray, finalState: AdaptiveMultiState) {
        let B = tokens.dim(0)
        let T = tokens.dim(1)
        let xSeq = embedding[tokens] // [B, T, embeddingDim]

        // 1. Evaluate Fast Recurrence
        let aSeq_fast = sigmoid(matmul(xSeq, wA_fast) + bA_fast)
        let bSeq_fast = matmul(xSeq, wB_fast) + bB_fast
        let fullFast = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_fast,
            inputs: bSeq_fast,
            initialState: initialState?.fastState
        )

        // 2. Evaluate Mid Recurrence
        let aSeq_mid = sigmoid(matmul(xSeq, wA_mid) + bA_mid)
        let bSeq_mid = matmul(xSeq, wB_mid) + bB_mid
        let fullMid = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_mid,
            inputs: bSeq_mid,
            initialState: initialState?.midState
        )

        // 3. Evaluate Slow Recurrence
        let aSeq_slow = sigmoid(matmul(xSeq, wA_slow) + bA_slow)
        let bSeq_slow = matmul(xSeq, wB_slow) + bB_slow
        let fullSlow = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq_slow,
            inputs: bSeq_slow,
            initialState: initialState?.slowState
        )

        let finalMultiState = AdaptiveMultiState(
            fast: fullFast[0..., T - 1, 0...],
            mid: fullMid[0..., T - 1, 0...],
            slow: fullSlow[0..., T - 1, 0...]
        )

        // 4. Dynamic Timescale Mixing across time steps
        let mixLogits = matmul(xSeq, wMix) + bMix // [B, T, 3]
        let mixWeights = softmax(mixLogits, axis: -1) // [B, T, 3]
        let wF = mixWeights[0..., 0..., 0...0]
        let wM = mixWeights[0..., 0..., 1...1]
        let wS = mixWeights[0..., 0..., 2...2]

        let fusedSeq = concatenated([fullFast * wF, fullMid * wM, fullSlow * wS], axis: -1)

        // 5. Output Projection, LayerNorm, and Logits
        let proj = matmul(fusedSeq, wProj) + bProj
        let geluProj = proj * sigmoid(MLXArray(Float(1.702)) * proj)
        let gateSeq = sigmoid(matmul(xSeq, wGate) + bGate)
        let gated = geluProj * gateSeq

        let mean = gated.mean(axis: -1, keepDims: true)
        let variance = ((gated - mean) * (gated - mean)).mean(axis: -1, keepDims: true)
        let normed = (gated - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (logits, finalMultiState)
    }
}


