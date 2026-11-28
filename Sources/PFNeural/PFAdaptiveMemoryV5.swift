import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Key-value pair definition for associative recall evaluation.
public struct AssociativeMemoryProbeResult: Codable, Sendable {
    public let horizonBytes: Int
    public let recallAccuracy: Float
    public let resetStateAccuracy: Float
    public let shuffledContextAccuracy: Float
    public let wilsonCILower: Float
    public let wilsonCIUpper: Float
}

/// PFAdaptiveMemoryV5: Advanced Multi-Timescale Associative Neural Memory.
/// Combines 4 calibrated temporal decay bands with a continuous content-dependent
/// associative key-value matrix memory M_t.
public final class PFAdaptiveMemoryV5: @unchecked Sendable {
    public let embeddingDim: Int
    public let fastDim: Int
    public let midDim: Int
    public let slowDim: Int
    public let ultraDim: Int
    public let keyDim: Int
    public let valDim: Int

    public var stateDim: Int { fastDim + midDim + slowDim + ultraDim + valDim }

    // Multi-Timescale Recurrent Parameters
    public var wR_fast: MLXArray; public var bR_fast: MLXArray
    public var wB_fast: MLXArray; public var bB_fast: MLXArray
    public var wG_fast: MLXArray; public var bG_fast: MLXArray

    public var wR_mid: MLXArray; public var bR_mid: MLXArray
    public var wB_mid: MLXArray; public var bB_mid: MLXArray
    public var wG_mid: MLXArray; public var bG_mid: MLXArray
    public var wFastToMid: MLXArray

    public var wR_slow: MLXArray; public var bR_slow: MLXArray
    public var wB_slow: MLXArray; public var bB_slow: MLXArray
    public var wG_slow: MLXArray; public var bG_slow: MLXArray
    public var wMidToSlow: MLXArray

    public var wR_ultra: MLXArray; public var bR_ultra: MLXArray
    public var wB_ultra: MLXArray; public var bB_ultra: MLXArray
    public var wG_ultra: MLXArray; public var bG_ultra: MLXArray
    public var wSlowToUltra: MLXArray

    // Associative Matrix Memory Parameters: M_t ∈ R^{keyDim x valDim}
    public var wKey: MLXArray     // [embeddingDim, keyDim]
    public var wVal: MLXArray     // [embeddingDim, valDim]
    public var wQuery: MLXArray   // [embeddingDim, keyDim]
    public var wWriteGate: MLXArray // [embeddingDim, 1]
    public var bWriteGate: MLXArray // [1]
    public var wEraseGate: MLXArray // [embeddingDim, keyDim]
    public var bEraseGate: MLXArray // [keyDim]

    // Norm and Residual
    public var normGammaState: MLXArray // [stateDim]
    public var highwayBeta: MLXArray    // [stateDim]

    private let eps: Float = 1e-5

    public init(
        embeddingDim: Int = 256,
        fastDim: Int = 64,
        midDim: Int = 64,
        slowDim: Int = 64,
        ultraDim: Int = 64,
        keyDim: Int = 64,
        valDim: Int = 64
    ) {
        self.embeddingDim = embeddingDim
        self.fastDim = fastDim
        self.midDim = midDim
        self.slowDim = slowDim
        self.ultraDim = ultraDim
        self.keyDim = keyDim
        self.valDim = valDim

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let fScale = Float(1.0 / sqrt(Double(fastDim)))
        let mScale = Float(1.0 / sqrt(Double(midDim)))
        let sScale = Float(1.0 / sqrt(Double(slowDim)))
        let uScale = Float(1.0 / sqrt(Double(ultraDim)))
        let kScale = Float(1.0 / sqrt(Double(keyDim)))
        let totalDim = fastDim + midDim + slowDim + ultraDim + valDim

        // 1. Fast Band (t_{1/2} = 0.407 B, b_r = +1.5)
        self.wR_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bR_fast = MLXArray([Float](repeating: 1.5, count: fastDim))
        self.wB_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bB_fast = MLXArray.zeros([fastDim])
        self.wG_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bG_fast = MLXArray.zeros([fastDim])

        // 2. Mid Band (t_{1/2} = 1.462 B, b_r = -0.5)
        self.wFastToMid = MLXRandom.normal([fastDim, midDim]) * fScale * 0.05
        self.wR_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bR_mid = MLXArray([Float](repeating: -0.5, count: midDim))
        self.wB_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bB_mid = MLXArray.zeros([midDim])
        self.wG_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bG_mid = MLXArray.zeros([midDim])

        // 3. Slow Band (t_{1/2} = 8.786 B, b_r = -2.5)
        self.wMidToSlow = MLXRandom.normal([midDim, slowDim]) * mScale * 0.05
        self.wR_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bR_slow = MLXArray([Float](repeating: -2.5, count: slowDim))
        self.wB_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bB_slow = MLXArray.zeros([slowDim])
        self.wG_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bG_slow = MLXArray.zeros([slowDim])

        // 4. Ultra-Slow Band (t_{1/2} = 2,980.0 B, b_r = -8.366)
        self.wSlowToUltra = MLXRandom.normal([slowDim, ultraDim]) * sScale * 0.05
        self.wR_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bR_ultra = MLXArray([Float](repeating: -8.366, count: ultraDim))
        self.wB_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bB_ultra = MLXArray.zeros([ultraDim])
        self.wG_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bG_ultra = MLXArray.zeros([ultraDim])

        // 5. Associative Matrix Projections
        self.wKey = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.wVal = MLXRandom.normal([embeddingDim, valDim]) * embScale
        self.wQuery = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.wWriteGate = MLXRandom.normal([embeddingDim, 1]) * embScale
        self.bWriteGate = MLXArray([Float(-1.0)]) // Sparsely write
        self.wEraseGate = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.bEraseGate = MLXArray.zeros([keyDim])

        self.normGammaState = MLXArray.ones([totalDim])
        self.highwayBeta = MLXArray([Float](repeating: 0.05, count: totalDim))
    }

    public func computeRetention(r: MLXArray) -> MLXArray {
        // Mathematically exact identity: exp(-softplus(r)) = exp(-ln(1 + e^r)) = 1 / (1 + e^r) = sigmoid(-r)
        // Completely eliminates exp(r) float32 overflow (>88.0 -> inf -> NaN in backprop)
        sigmoid(-r)
    }

    public typealias MemoryState = (
        sFast: MLXArray,
        sMid: MLXArray,
        sSlow: MLXArray,
        sUltra: MLXArray,
        matrixMem: MLXArray // [Batch, keyDim, valDim]
    )

    public func initialMemoryState(batchSize: Int = 1) -> MemoryState {
        (
            sFast: MLXArray.zeros([batchSize, fastDim]),
            sMid: MLXArray.zeros([batchSize, midDim]),
            sSlow: MLXArray.zeros([batchSize, slowDim]),
            sUltra: MLXArray.zeros([batchSize, ultraDim]),
            matrixMem: MLXArray.zeros([batchSize, keyDim, valDim])
        )
    }

    /// Single sequential step updating both temporal bands and associative matrix memory.
    public func step(
        x: MLXArray, // [Batch, embeddingDim]
        state: MemoryState
    ) -> (output: MLXArray, nextState: MemoryState) {
        let B = x.shape[0]

        // 1. Fast Band
        let r_f = matmul(x, wR_fast) + bR_fast
        let a_f = computeRetention(r: r_f)
        let b_f = tanh(matmul(x, wB_fast) + bB_fast)
        let g_f = sigmoid(matmul(x, wG_fast) + bG_fast)
        let s_f_unnorm = (a_f * state.sFast) + (g_f * b_f)
        let s_f = s_f_unnorm / sqrt((s_f_unnorm * s_f_unnorm).mean(axis: -1, keepDims: true) + eps)

        // 2. Mid Band
        let r_m = matmul(x, wR_mid) + bR_mid + matmul(s_f, wFastToMid)
        let a_m = computeRetention(r: r_m)
        let b_m = tanh(matmul(x, wB_mid) + bB_mid)
        let g_m = sigmoid(matmul(x, wG_mid) + bG_mid)
        let s_m_unnorm = (a_m * state.sMid) + (g_m * b_m)
        let s_m = s_m_unnorm / sqrt((s_m_unnorm * s_m_unnorm).mean(axis: -1, keepDims: true) + eps)

        // 3. Slow Band
        let r_s = matmul(x, wR_slow) + bR_slow + matmul(s_m, wMidToSlow)
        let a_s = computeRetention(r: r_s)
        let b_s = tanh(matmul(x, wB_slow) + bB_slow)
        let g_s = sigmoid(matmul(x, wG_slow) + bG_slow)
        let s_s_unnorm = (a_s * state.sSlow) + (g_s * b_s)
        let s_s = s_s_unnorm / sqrt((s_s_unnorm * s_s_unnorm).mean(axis: -1, keepDims: true) + eps)

        // 4. Ultra-Slow Band
        let r_u = matmul(x, wR_ultra) + bR_ultra + matmul(s_s, wSlowToUltra)
        let a_u = computeRetention(r: r_u)
        let b_u = tanh(matmul(x, wB_ultra) + bB_ultra)
        let g_u = sigmoid(matmul(x, wG_ultra) + bG_ultra)
        let s_u_unnorm = (a_u * state.sUltra) + (g_u * b_u)
        let s_u = s_u_unnorm / sqrt((s_u_unnorm * s_u_unnorm).mean(axis: -1, keepDims: true) + eps)

        // 5. Associative Matrix Memory Write & Retrieve
        let key = tanh(matmul(x, wKey)) // [B, keyDim]
        let val = tanh(matmul(x, wVal)) // [B, valDim]
        let query = tanh(matmul(x, wQuery)) // [B, keyDim]

        let writeGate = sigmoid(matmul(x, wWriteGate) + bWriteGate) // [B, 1]
        let eraseGate = sigmoid(matmul(x, wEraseGate) + bEraseGate) // [B, keyDim]

        // Outer product key ⊗ val: [B, keyDim, 1] * [B, 1, valDim] -> [B, keyDim, valDim]
        let keyExpanded = key.reshaped([B, keyDim, 1])
        let valExpanded = val.reshaped([B, 1, valDim])
        let writeTensor = matmul(keyExpanded, valExpanded) // [B, keyDim, valDim]

        let eraseFactor = MLXArray(Float(1.0)) - (eraseGate.reshaped([B, keyDim, 1]) * writeGate.reshaped([B, 1, 1]))
        let updatedMatrix = (state.matrixMem * eraseFactor) + (writeTensor * writeGate.reshaped([B, 1, 1]))

        // Associative Retrieval: r = query^T * M_t -> [B, 1, keyDim] * [B, keyDim, valDim] -> [B, valDim]
        let queryNorm = query / sqrt(Float(keyDim))
        let retrievedVal = matmul(queryNorm.reshaped([B, 1, keyDim]), updatedMatrix).reshaped([B, valDim])

        // 6. Concatenate state representation
        let combined = concatenated([s_f, s_m, s_s, s_u, retrievedVal], axis: -1) // [B, stateDim]
        let sPrev = concatenated([state.sFast, state.sMid, state.sSlow, state.sUltra, state.matrixMem.mean(axis: 1)], axis: -1)
        let outState = combined + (sPrev * highwayBeta)

        let nextMemState: MemoryState = (
            sFast: s_f,
            sMid: s_m,
            sSlow: s_s,
            sUltra: s_u,
            matrixMem: updatedMatrix
        )

        return (output: outState, nextState: nextMemState)
    }

    /// High-throughput Metal GPU sequence unrolling that fuses all 17 input-dependent linear projections
    /// into a single [B, T, embeddingDim] x [embeddingDim, totalProjDim] GEMM before the recurrent step loop,
    /// and applies <DOC_RESET> state masking directly on GPU without CPU synchronization stalls.
    /// Mathematically equivalent (MaxDiff < 1e-5) to calling `step(x:state:)` sequentially.
    public func forwardSequenceFused(
        xSeq: MLXArray, // [B, T, embeddingDim]
        initialState: MemoryState,
        resetMask: MLXArray? = nil // [B, T] Float32: 0.0 if token == resetTokenId (258), else 1.0
    ) -> (outputSeq: MLXArray, finalState: MemoryState) {
        let B = xSeq.shape[0]
        let T = xSeq.shape[1]

        // Fuse all 17 input weight matrices along output feature axis:
        // Total output cols = 3*fastDim + 3*midDim + 3*slowDim + 3*ultraDim + keyDim + valDim + keyDim + 1 + keyDim
        let wFused = concatenated([
            wR_fast, wB_fast, wG_fast,
            wR_mid, wB_mid, wG_mid,
            wR_slow, wB_slow, wG_slow,
            wR_ultra, wB_ultra, wG_ultra,
            wKey, wVal, wQuery, wWriteGate, wEraseGate
        ], axis: -1)

        let projAll = matmul(xSeq, wFused) // [B, T, totalProjDim] - ONE batched GPU GEMM!

        var col = 0
        func sliceProj(_ width: Int) -> MLXArray {
            let s = projAll[0..., 0..., col..<(col + width)]
            col += width
            return s
        }

        let pRf = sliceProj(fastDim) + bR_fast
        let pBf = tanh(sliceProj(fastDim) + bB_fast)
        let pGf = sigmoid(sliceProj(fastDim) + bG_fast)
        let pAf = computeRetention(r: pRf)
        let uFastSeq = pGf * pBf

        let pRmBase = sliceProj(midDim) + bR_mid
        let pBm = tanh(sliceProj(midDim) + bB_mid)
        let pGm = sigmoid(sliceProj(midDim) + bG_mid)
        let uMidSeq = pGm * pBm

        let pRsBase = sliceProj(slowDim) + bR_slow
        let pBs = tanh(sliceProj(slowDim) + bB_slow)
        let pGs = sigmoid(sliceProj(slowDim) + bG_slow)
        let uSlowSeq = pGs * pBs

        let pRuBase = sliceProj(ultraDim) + bR_ultra
        let pBu = tanh(sliceProj(ultraDim) + bB_ultra)
        let pGu = sigmoid(sliceProj(ultraDim) + bG_ultra)
        let uUltraSeq = pGu * pBu

        let keySeq = tanh(sliceProj(keyDim))
        let valSeq = tanh(sliceProj(valDim))
        let querySeq = tanh(sliceProj(keyDim)) / sqrt(Float(keyDim))
        let writeGateSeq = sigmoid(sliceProj(1) + bWriteGate)
        let eraseGateSeq = sigmoid(sliceProj(keyDim) + bEraseGate)

        var sFast = initialState.sFast
        var sMid = initialState.sMid
        var sSlow = initialState.sSlow
        var sUltra = initialState.sUltra
        var matMem = initialState.matrixMem

        var outputs: [MLXArray] = []
        outputs.reserveCapacity(T)

        for t in 0..<T {
            if let rMask = resetMask {
                let m2D = rMask[0..., t].reshaped([B, 1])
                let m3D = rMask[0..., t].reshaped([B, 1, 1])
                sFast = sFast * m2D
                sMid = sMid * m2D
                sSlow = sSlow * m2D
                sUltra = sUltra * m2D
                matMem = matMem * m3D
            }

            let prevFast = sFast
            let prevMid = sMid
            let prevSlow = sSlow
            let prevUltra = sUltra
            let prevMatMean = matMem.mean(axis: 1)

            // 1. Fast Band
            let sfUn = (pAf[0..., t, 0...] * sFast) + uFastSeq[0..., t, 0...]
            sFast = sfUn / sqrt((sfUn * sfUn).mean(axis: -1, keepDims: true) + eps)

            // 2. Mid Band
            let a_m = computeRetention(r: pRmBase[0..., t, 0...] + matmul(sFast, wFastToMid))
            let smUn = (a_m * sMid) + uMidSeq[0..., t, 0...]
            sMid = smUn / sqrt((smUn * smUn).mean(axis: -1, keepDims: true) + eps)

            // 3. Slow Band
            let a_s = computeRetention(r: pRsBase[0..., t, 0...] + matmul(sMid, wMidToSlow))
            let ssUn = (a_s * sSlow) + uSlowSeq[0..., t, 0...]
            sSlow = ssUn / sqrt((ssUn * ssUn).mean(axis: -1, keepDims: true) + eps)

            // 4. Ultra Band
            let a_u = computeRetention(r: pRuBase[0..., t, 0...] + matmul(sSlow, wSlowToUltra))
            let suUn = (a_u * sUltra) + uUltraSeq[0..., t, 0...]
            sUltra = suUn / sqrt((suUn * suUn).mean(axis: -1, keepDims: true) + eps)

            // 5. Associative Matrix Memory
            let kExp = keySeq[0..., t, 0...].reshaped([B, keyDim, 1])
            let vExp = valSeq[0..., t, 0...].reshaped([B, 1, valDim])
            let wg = writeGateSeq[0..., t, 0...].reshaped([B, 1, 1])
            let eg = eraseGateSeq[0..., t, 0...].reshaped([B, keyDim, 1])
            let writeTensor = matmul(kExp, vExp)
            let eraseFactor = MLXArray(Float(1.0)) - (eg * wg)
            matMem = (matMem * eraseFactor) + (writeTensor * wg)

            let qExp = querySeq[0..., t, 0...].reshaped([B, 1, keyDim])
            let retrievedVal = matmul(qExp, matMem).reshaped([B, valDim])

            let combined = concatenated([sFast, sMid, sSlow, sUltra, retrievedVal], axis: -1)
            let sPrev = concatenated([prevFast, prevMid, prevSlow, prevUltra, prevMatMean], axis: -1)
            let outState = combined + (sPrev * highwayBeta)
            outputs.append(outState.reshaped([B, 1, stateDim]))
        }

        let outSeq = concatenated(outputs, axis: 1)
        let finalMemState: MemoryState = (
            sFast: sFast,
            sMid: sMid,
            sSlow: sSlow,
            sUltra: sUltra,
            matrixMem: matMem
        )
        return (outputSeq: outSeq, finalState: finalMemState)
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wR_fast": wR_fast, "bR_fast": bR_fast, "wB_fast": wB_fast, "bB_fast": bB_fast, "wG_fast": wG_fast, "bG_fast": bG_fast,
                "wFastToMid": wFastToMid, "wR_mid": wR_mid, "bR_mid": bR_mid, "wB_mid": wB_mid, "bB_mid": bB_mid, "wG_mid": wG_mid, "bG_mid": bG_mid,
                "wMidToSlow": wMidToSlow, "wR_slow": wR_slow, "bR_slow": bR_slow, "wB_slow": wB_slow, "bB_slow": bB_slow, "wG_slow": wG_slow, "bG_slow": bG_slow,
                "wSlowToUltra": wSlowToUltra, "wR_ultra": wR_ultra, "bR_ultra": bR_ultra, "wB_ultra": wB_ultra, "bB_ultra": bB_ultra, "wG_ultra": wG_ultra, "bG_ultra": bG_ultra,
                "wKey": wKey, "wVal": wVal, "wQuery": wQuery, "wWriteGate": wWriteGate, "bWriteGate": bWriteGate, "wEraseGate": wEraseGate, "bEraseGate": bEraseGate,
                "normGammaState": normGammaState, "highwayBeta": highwayBeta
            ]
        }
        set {
            if let v = newValue["wR_fast"] { wR_fast = v }
            if let v = newValue["bR_fast"] { bR_fast = v }
            if let v = newValue["wB_fast"] { wB_fast = v }
            if let v = newValue["bB_fast"] { bB_fast = v }
            if let v = newValue["wG_fast"] { wG_fast = v }
            if let v = newValue["bG_fast"] { bG_fast = v }
            if let v = newValue["wFastToMid"] { wFastToMid = v }
            if let v = newValue["wR_mid"] { wR_mid = v }
            if let v = newValue["bR_mid"] { bR_mid = v }
            if let v = newValue["wB_mid"] { wB_mid = v }
            if let v = newValue["bB_mid"] { bB_mid = v }
            if let v = newValue["wG_mid"] { wG_mid = v }
            if let v = newValue["bG_mid"] { bG_mid = v }
            if let v = newValue["wMidToSlow"] { wMidToSlow = v }
            if let v = newValue["wR_slow"] { wR_slow = v }
            if let v = newValue["bR_slow"] { bR_slow = v }
            if let v = newValue["wB_slow"] { wB_slow = v }
            if let v = newValue["bB_slow"] { bB_slow = v }
            if let v = newValue["wG_slow"] { wG_slow = v }
            if let v = newValue["bG_slow"] { bG_slow = v }
            if let v = newValue["wSlowToUltra"] { wSlowToUltra = v }
            if let v = newValue["wR_ultra"] { wR_ultra = v }
            if let v = newValue["bR_ultra"] { bR_ultra = v }
            if let v = newValue["wB_ultra"] { wB_ultra = v }
            if let v = newValue["bB_ultra"] { bB_ultra = v }
            if let v = newValue["wG_ultra"] { wG_ultra = v }
            if let v = newValue["bG_ultra"] { bG_ultra = v }
            if let v = newValue["wKey"] { wKey = v }
            if let v = newValue["wVal"] { wVal = v }
            if let v = newValue["wQuery"] { wQuery = v }
            if let v = newValue["wWriteGate"] { wWriteGate = v }
            if let v = newValue["bWriteGate"] { bWriteGate = v }
            if let v = newValue["wEraseGate"] { wEraseGate = v }
            if let v = newValue["bEraseGate"] { bEraseGate = v }
            if let v = newValue["normGammaState"] { normGammaState = v }
            if let v = newValue["highwayBeta"] { highwayBeta = v }
        }
    }
}
