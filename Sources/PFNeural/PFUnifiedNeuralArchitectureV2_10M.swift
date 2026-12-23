import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// PFAdaptiveMemoryV6: 5-Band Multi-Timescale Associative Neural Memory for the 10M Unified Scale.
/// Bridges the timescale gap between word-level (8.8B) and discourse-level (2,980B) by introducing
/// a dedicated Syntactic Phrase Band (t_{1/2} ≈ 24.0 bytes) alongside an expanded [128 x 256]
/// content-addressed associative matrix memory M_t.
public final class PFAdaptiveMemoryV6: @unchecked Sendable {
    public let embeddingDim: Int
    public let fastDim: Int
    public let midDim: Int
    public let phraseDim: Int
    public let slowDim: Int
    public let ultraDim: Int
    public let keyDim: Int
    public let valDim: Int

    /// Output dimension matches 4 * 320 = 1280 for exact k=4 subspace compatibility with V1.
    public var stateDim: Int { fastDim + midDim + slowDim + ultraDim + valDim }

    // 5 Temporal Decay Bands
    public var wR_fast: MLXArray; public var bR_fast: MLXArray
    public var wB_fast: MLXArray; public var bB_fast: MLXArray
    public var wG_fast: MLXArray; public var bG_fast: MLXArray

    public var wFastToMid: MLXArray
    public var wR_mid: MLXArray; public var bR_mid: MLXArray
    public var wB_mid: MLXArray; public var bB_mid: MLXArray
    public var wG_mid: MLXArray; public var bG_mid: MLXArray

    // New Band 3: Phrase / Clause Band (t_{1/2} ≈ 24.0B, b_r = -3.32)
    public var wMidToPhrase: MLXArray
    public var wR_phrase: MLXArray; public var bR_phrase: MLXArray
    public var wB_phrase: MLXArray; public var bB_phrase: MLXArray
    public var wG_phrase: MLXArray; public var bG_phrase: MLXArray
    public var wPhraseOut: MLXArray // [phraseDim, stateDim] residual contribution

    public var wMidToSlow: MLXArray
    public var wPhraseToSlow: MLXArray
    public var wR_slow: MLXArray; public var bR_slow: MLXArray
    public var wB_slow: MLXArray; public var bB_slow: MLXArray
    public var wG_slow: MLXArray; public var bG_slow: MLXArray

    public var wSlowToUltra: MLXArray
    public var wR_ultra: MLXArray; public var bR_ultra: MLXArray
    public var wB_ultra: MLXArray; public var bB_ultra: MLXArray
    public var wG_ultra: MLXArray; public var bG_ultra: MLXArray

    // Associative Key-Value Matrix Memory M_t ∈ R^{keyDim x valDim}
    public var wKey: MLXArray
    public var wVal: MLXArray
    public var wQuery: MLXArray
    public var wWriteGate: MLXArray
    public var bWriteGate: MLXArray
    public var wEraseGate: MLXArray
    public var bEraseGate: MLXArray

    public var normGammaState: MLXArray
    public var highwayBeta: MLXArray

    /// Enables Phase 26 native Metal associative matrix scan + threadgroup-resident RMS-band kernels
    /// after numerical forward & VJP validation passes. Preserves sequential fallback when false.
    public var useAcceleratedMetalKernels: Bool = true

    /// Experimental Phase 28A-R1 projection modes. The default preserves the
    /// checkpoint's accelerated training graph and existing production behavior.
    public enum ProjectionExecution { case fused, separateSequence, separateToken }
    public var projectionExecution: ProjectionExecution = .fused

    private let eps: Float = 1e-5

    public typealias MemoryStateV6 = (
        sFast: MLXArray,
        sMid: MLXArray,
        sPhrase: MLXArray,
        sSlow: MLXArray,
        sUltra: MLXArray,
        matrixMem: MLXArray
    )

    public init(
        embeddingDim: Int = 512,
        fastDim: Int = 256,
        midDim: Int = 256,
        phraseDim: Int = 256,
        slowDim: Int = 256,
        ultraDim: Int = 256,
        keyDim: Int = 128,
        valDim: Int = 256
    ) {
        self.embeddingDim = embeddingDim
        self.fastDim = fastDim
        self.midDim = midDim
        self.phraseDim = phraseDim
        self.slowDim = slowDim
        self.ultraDim = ultraDim
        self.keyDim = keyDim
        self.valDim = valDim

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let fScale = Float(1.0 / sqrt(Double(fastDim)))
        let mScale = Float(1.0 / sqrt(Double(midDim)))
        let pScale = Float(1.0 / sqrt(Double(phraseDim)))
        let sScale = Float(1.0 / sqrt(Double(slowDim)))
        let totalDim = fastDim + midDim + slowDim + ultraDim + valDim

        // 1. Fast Band (t_{1/2} ≈ 0.41B)
        self.wR_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bR_fast = MLXArray([Float](repeating: 1.5, count: fastDim))
        self.wB_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bB_fast = MLXArray.zeros([fastDim])
        self.wG_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bG_fast = MLXArray.zeros([fastDim])

        // 2. Mid Band (t_{1/2} ≈ 1.46B)
        self.wFastToMid = MLXRandom.normal([fastDim, midDim]) * fScale * 0.05
        self.wR_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bR_mid = MLXArray([Float](repeating: -0.5, count: midDim))
        self.wB_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bB_mid = MLXArray.zeros([midDim])
        self.wG_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bG_mid = MLXArray.zeros([midDim])

        // 3. Phrase Band (t_{1/2} ≈ 24.0B, fills syntactic clause horizon)
        self.wMidToPhrase = MLXRandom.normal([midDim, phraseDim]) * mScale * 0.05
        self.wR_phrase = MLXRandom.normal([embeddingDim, phraseDim]) * embScale
        self.bR_phrase = MLXArray([Float](repeating: -3.52, count: phraseDim))
        self.wB_phrase = MLXRandom.normal([embeddingDim, phraseDim]) * embScale
        self.bB_phrase = MLXArray.zeros([phraseDim])
        self.wG_phrase = MLXRandom.normal([embeddingDim, phraseDim]) * embScale
        self.bG_phrase = MLXArray.zeros([phraseDim])
        self.wPhraseOut = MLXRandom.normal([phraseDim, totalDim]) * (pScale * 0.05)

        // 4. Slow Band (t_{1/2} ≈ 8.79B base / coupled up to sentence horizon)
        self.wMidToSlow = MLXRandom.normal([midDim, slowDim]) * mScale * 0.05
        self.wPhraseToSlow = MLXRandom.normal([phraseDim, slowDim]) * pScale * 0.02
        self.wR_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bR_slow = MLXArray([Float](repeating: -2.5, count: slowDim))
        self.wB_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bB_slow = MLXArray.zeros([slowDim])
        self.wG_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bG_slow = MLXArray.zeros([slowDim])

        // 5. Ultra-Slow Band (t_{1/2} ≈ 2,980.0B)
        self.wSlowToUltra = MLXRandom.normal([slowDim, ultraDim]) * sScale * 0.05
        self.wR_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bR_ultra = MLXArray([Float](repeating: -8.366, count: ultraDim))
        self.wB_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bB_ultra = MLXArray.zeros([ultraDim])
        self.wG_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bG_ultra = MLXArray.zeros([ultraDim])

        // Associative Matrix Memory
        self.wKey = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.wVal = MLXRandom.normal([embeddingDim, valDim]) * embScale
        self.wQuery = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.wWriteGate = MLXRandom.normal([embeddingDim, 1]) * embScale
        self.bWriteGate = MLXArray([Float(-1.0)])
        self.wEraseGate = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.bEraseGate = MLXArray.zeros([keyDim])

        self.normGammaState = MLXArray.ones([totalDim])
        self.highwayBeta = MLXArray([Float](repeating: 0.05, count: totalDim))
    }

    public func initialMemoryState(batchSize: Int = 1) -> MemoryStateV6 {
        (
            sFast: MLXArray.zeros([batchSize, fastDim]),
            sMid: MLXArray.zeros([batchSize, midDim]),
            sPhrase: MLXArray.zeros([batchSize, phraseDim]),
            sSlow: MLXArray.zeros([batchSize, slowDim]),
            sUltra: MLXArray.zeros([batchSize, ultraDim]),
            matrixMem: MLXArray.zeros([batchSize, keyDim, valDim])
        )
    }

    public func step(
        x: MLXArray, // [B, embeddingDim]
        state: MemoryStateV6
    ) -> (output: MLXArray, nextState: MemoryStateV6) {
        let B = x.shape[0]

        let a_f = sigmoid(-(matmul(x, wR_fast) + bR_fast))
        let b_f = tanh(matmul(x, wB_fast) + bB_fast)
        let g_f = sigmoid(matmul(x, wG_fast) + bG_fast)
        let sfUn = (a_f * state.sFast) + (g_f * b_f)
        let s_f = sfUn / sqrt((sfUn * sfUn).mean(axis: -1, keepDims: true) + eps)

        let a_m = sigmoid(-(matmul(x, wR_mid) + bR_mid + matmul(s_f, wFastToMid)))
        let b_m = tanh(matmul(x, wB_mid) + bB_mid)
        let g_m = sigmoid(matmul(x, wG_mid) + bG_mid)
        let smUn = (a_m * state.sMid) + (g_m * b_m)
        let s_m = smUn / sqrt((smUn * smUn).mean(axis: -1, keepDims: true) + eps)

        let a_p = sigmoid(-(matmul(x, wR_phrase) + bR_phrase + matmul(s_m, wMidToPhrase)))
        let b_p = tanh(matmul(x, wB_phrase) + bB_phrase)
        let g_p = sigmoid(matmul(x, wG_phrase) + bG_phrase)
        let spUn = (a_p * state.sPhrase) + (g_p * b_p)
        let s_p = spUn / sqrt((spUn * spUn).mean(axis: -1, keepDims: true) + eps)

        let a_s = sigmoid(-(matmul(x, wR_slow) + bR_slow + matmul(s_m, wMidToSlow) + matmul(s_p, wPhraseToSlow)))
        let b_s = tanh(matmul(x, wB_slow) + bB_slow)
        let g_s = sigmoid(matmul(x, wG_slow) + bG_slow)
        let ssUn = (a_s * state.sSlow) + (g_s * b_s)
        let s_s = ssUn / sqrt((ssUn * ssUn).mean(axis: -1, keepDims: true) + eps)

        let a_u = sigmoid(-(matmul(x, wR_ultra) + bR_ultra + matmul(s_s, wSlowToUltra)))
        let b_u = tanh(matmul(x, wB_ultra) + bB_ultra)
        let g_u = sigmoid(matmul(x, wG_ultra) + bG_ultra)
        let suUn = (a_u * state.sUltra) + (g_u * b_u)
        let s_u = suUn / sqrt((suUn * suUn).mean(axis: -1, keepDims: true) + eps)

        let key = tanh(matmul(x, wKey))
        let val = tanh(matmul(x, wVal))
        let query = tanh(matmul(x, wQuery)) / sqrt(Float(keyDim))
        let wg = sigmoid(matmul(x, wWriteGate) + bWriteGate).reshaped([B, 1, 1])
        let eg = sigmoid(matmul(x, wEraseGate) + bEraseGate).reshaped([B, keyDim, 1])

        // A rank-one outer product has no reduction. Elementwise broadcast retains
        // FP32 precision and matches the native Metal matrix-memory kernel.
        let writeTensor = key.reshaped([B, keyDim, 1]) * val.reshaped([B, 1, valDim])
        let eraseFactor = MLXArray(Float(1.0)) - (eg * wg)
        let updatedMat = (state.matrixMem * eraseFactor) + (writeTensor * wg)
        let retrievedVal = matmul(query.reshaped([B, 1, keyDim]), updatedMat).reshaped([B, valDim])

        let combined = concatenated([s_f, s_m, s_s, s_u, retrievedVal], axis: -1)
        let sPrev = concatenated([state.sFast, state.sMid, state.sSlow, state.sUltra, state.matrixMem.mean(axis: 1)], axis: -1)
        let phraseContribution = matmul(s_p, wPhraseOut)
        let outState = (combined * normGammaState) + (sPrev * highwayBeta) + phraseContribution

        let nextMem: MemoryStateV6 = (
            sFast: s_f, sMid: s_m, sPhrase: s_p, sSlow: s_s, sUltra: s_u, matrixMem: updatedMat
        )
        return (output: outState, nextState: nextMem)
    }

    /// Fused Metal GPU sequence unrolling across [B, T, embeddingDim].
    public func forwardSequenceFused(
        xSeq: MLXArray,
        initialState: MemoryStateV6,
        resetMask: MLXArray? = nil
    ) -> (outputSeq: MLXArray, finalState: MemoryStateV6) {
        let B = xSeq.shape[0]
        let T = xSeq.shape[1]

        let projectionWeights = [
            wR_fast, wB_fast, wG_fast,
            wR_mid, wB_mid, wG_mid,
            wR_phrase, wB_phrase, wG_phrase,
            wR_slow, wB_slow, wG_slow,
            wR_ultra, wB_ultra, wG_ultra,
            wKey, wVal, wQuery, wWriteGate, wEraseGate
        ]
        let projAll: MLXArray
        switch projectionExecution {
        case .fused:
            projAll = matmul(xSeq, concatenated(projectionWeights, axis: -1))
        case .separateSequence:
            projAll = concatenated(projectionWeights.map { matmul(xSeq, $0) }, axis: -1)
        case .separateToken:
            let totalWidth = projectionWeights.reduce(0) { $0 + $1.shape[1] }
            var rows: [MLXArray] = []
            rows.reserveCapacity(T)
            for t in 0..<T {
                let x = xSeq[0..., t, 0...].reshaped([B, embeddingDim])
                let row = concatenated(projectionWeights.map { matmul(x, $0) }, axis: -1)
                rows.append(row.reshaped([B, 1, totalWidth]))
            }
            projAll = concatenated(rows, axis: 1)
        }
        var col = 0
        func sliceProj(_ width: Int) -> MLXArray {
            let s = projAll[0..., 0..., col..<(col + width)]
            col += width
            return s
        }

        let pAf = sigmoid(-(sliceProj(fastDim) + bR_fast))
        let uFast = tanh(sliceProj(fastDim) + bB_fast) * sigmoid(sliceProj(fastDim) + bG_fast)

        let pRmBase = sliceProj(midDim) + bR_mid
        let uMid = tanh(sliceProj(midDim) + bB_mid) * sigmoid(sliceProj(midDim) + bG_mid)

        let pRpBase = sliceProj(phraseDim) + bR_phrase
        let uPhrase = tanh(sliceProj(phraseDim) + bB_phrase) * sigmoid(sliceProj(phraseDim) + bG_phrase)

        let pRsBase = sliceProj(slowDim) + bR_slow
        let uSlow = tanh(sliceProj(slowDim) + bB_slow) * sigmoid(sliceProj(slowDim) + bG_slow)

        let pRuBase = sliceProj(ultraDim) + bR_ultra
        let uUltra = tanh(sliceProj(ultraDim) + bB_ultra) * sigmoid(sliceProj(ultraDim) + bG_ultra)

        let keySeq = tanh(sliceProj(keyDim))
        let valSeq = tanh(sliceProj(valDim))
        let querySeq = tanh(sliceProj(keyDim)) / sqrt(Float(keyDim))
        let wgSeq = sigmoid(sliceProj(1) + bWriteGate)
        let egSeq = sigmoid(sliceProj(keyDim) + bEraseGate)

        if useAcceleratedMetalKernels {
            let rMask = resetMask ?? MLXArray.ones([B, T])

            // 1. Band 1 (Fast) — Threadgroup-resident exact SIMD RMS scan
            let (sFastSeq, prevFastSeq, sFastFinal) = PFMetalAssociativeScan.scanRMSBandExact(
                aSeq: pAf, uSeq: uFast, s0: initialState.sFast, resetMask: rMask
            )

            // 2. Band 2 (Mid) — Fused inter-band GEMM + exact SIMD RMS scan
            let aMidSeq = sigmoid(-(pRmBase + matmul(sFastSeq, wFastToMid)))
            let (sMidSeq, prevMidSeq, sMidFinal) = PFMetalAssociativeScan.scanRMSBandExact(
                aSeq: aMidSeq, uSeq: uMid, s0: initialState.sMid, resetMask: rMask
            )

            // 3. Band 3 (Phrase) — Fused [wMidToPhrase | wMidToSlow] GEMM + exact SIMD RMS scan
            let midCoupled = matmul(sMidSeq, concatenated([wMidToPhrase, wMidToSlow], axis: -1))
            let midToPhraseSeq = midCoupled[0..., 0..., 0..<phraseDim]
            let midToSlowSeq = midCoupled[0..., 0..., phraseDim..<(phraseDim + slowDim)]

            let aPhraseSeq = sigmoid(-(pRpBase + midToPhraseSeq))
            let (sPhraseSeq, _, sPhraseFinal) = PFMetalAssociativeScan.scanRMSBandExact(
                aSeq: aPhraseSeq, uSeq: uPhrase, s0: initialState.sPhrase, resetMask: rMask
            )

            // 4. Band 4 (Slow) — Fused [wPhraseToSlow | wPhraseOut] GEMM + exact SIMD RMS scan
            let phraseCoupled = matmul(sPhraseSeq, concatenated([wPhraseToSlow, wPhraseOut], axis: -1))
            let phraseToSlowSeq = phraseCoupled[0..., 0..., 0..<slowDim]
            let phraseContribSeq = phraseCoupled[0..., 0..., slowDim..<(slowDim + stateDim)]

            let aSlowSeq = sigmoid(-(pRsBase + midToSlowSeq + phraseToSlowSeq))
            let (sSlowSeq, prevSlowSeq, sSlowFinal) = PFMetalAssociativeScan.scanRMSBandExact(
                aSeq: aSlowSeq, uSeq: uSlow, s0: initialState.sSlow, resetMask: rMask
            )

            // 5. Band 5 (Ultra-Slow) — Batched GEMM + exact SIMD RMS scan
            let aUltraSeq = sigmoid(-(pRuBase + matmul(sSlowSeq, wSlowToUltra)))
            let (sUltraSeq, prevUltraSeq, sUltraFinal) = PFMetalAssociativeScan.scanRMSBandExact(
                aSeq: aUltraSeq, uSeq: uUltra, s0: initialState.sUltra, resetMask: rMask
            )

            // 6. Associative Matrix Memory [B, 128, 256] — Fused Metal associative scan + VJP
            let (retrievedSeq, prevMatMeanSeq, finalMat) = PFMetalAssociativeScan.scanAssociativeMatrixMemoryV6(
                keySeq: keySeq, valSeq: valSeq, querySeq: querySeq,
                wgSeq: wgSeq, egSeq: egSeq, initMat: initialState.matrixMem, resetMask: rMask
            )

            let combinedSeq = concatenated([sFastSeq, sMidSeq, sSlowSeq, sUltraSeq, retrievedSeq], axis: -1)
            let sPrevSeq = concatenated([prevFastSeq, prevMidSeq, prevSlowSeq, prevUltraSeq, prevMatMeanSeq], axis: -1)
            let outSeq = (combinedSeq * normGammaState) + (sPrevSeq * highwayBeta) + phraseContribSeq

            let finalMem: MemoryStateV6 = (
                sFast: sFastFinal, sMid: sMidFinal, sPhrase: sPhraseFinal,
                sSlow: sSlowFinal, sUltra: sUltraFinal, matrixMem: finalMat
            )
            return (outputSeq: outSeq, finalState: finalMem)
        }

        // Trusted Sequential Reference Fallback
        var sFast = initialState.sFast
        var sMid = initialState.sMid
        var sPhrase = initialState.sPhrase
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
                sPhrase = sPhrase * m2D
                sSlow = sSlow * m2D
                sUltra = sUltra * m2D
                matMem = matMem * m3D
            }

            let prevFast = sFast
            let prevMid = sMid
            let prevSlow = sSlow
            let prevUltra = sUltra
            let prevMatMean = matMem.mean(axis: 1)

            let sfUn = (pAf[0..., t, 0...] * sFast) + uFast[0..., t, 0...]
            sFast = sfUn / sqrt((sfUn * sfUn).mean(axis: -1, keepDims: true) + eps)

            let a_m = sigmoid(-(pRmBase[0..., t, 0...] + matmul(sFast, wFastToMid)))
            let smUn = (a_m * sMid) + uMid[0..., t, 0...]
            sMid = smUn / sqrt((smUn * smUn).mean(axis: -1, keepDims: true) + eps)

            let a_p = sigmoid(-(pRpBase[0..., t, 0...] + matmul(sMid, wMidToPhrase)))
            let spUn = (a_p * sPhrase) + uPhrase[0..., t, 0...]
            sPhrase = spUn / sqrt((spUn * spUn).mean(axis: -1, keepDims: true) + eps)

            let a_s = sigmoid(-(pRsBase[0..., t, 0...] + matmul(sMid, wMidToSlow) + matmul(sPhrase, wPhraseToSlow)))
            let ssUn = (a_s * sSlow) + uSlow[0..., t, 0...]
            sSlow = ssUn / sqrt((ssUn * ssUn).mean(axis: -1, keepDims: true) + eps)

            let a_u = sigmoid(-(pRuBase[0..., t, 0...] + matmul(sSlow, wSlowToUltra)))
            let suUn = (a_u * sUltra) + uUltra[0..., t, 0...]
            sUltra = suUn / sqrt((suUn * suUn).mean(axis: -1, keepDims: true) + eps)

            let kExp = keySeq[0..., t, 0...].reshaped([B, keyDim, 1])
            let vExp = valSeq[0..., t, 0...].reshaped([B, 1, valDim])
            let wg = wgSeq[0..., t, 0...].reshaped([B, 1, 1])
            let eg = egSeq[0..., t, 0...].reshaped([B, keyDim, 1])
            let writeTensor = kExp * vExp
            matMem = (matMem * (MLXArray(Float(1.0)) - (eg * wg))) + (writeTensor * wg)

            let qExp = querySeq[0..., t, 0...].reshaped([B, 1, keyDim])
            let retrievedVal = matmul(qExp, matMem).reshaped([B, valDim])

            let combined = concatenated([sFast, sMid, sSlow, sUltra, retrievedVal], axis: -1)
            let sPrev = concatenated([prevFast, prevMid, prevSlow, prevUltra, prevMatMean], axis: -1)
            let phraseContrib = matmul(sPhrase, wPhraseOut)
            let outState = (combined * normGammaState) + (sPrev * highwayBeta) + phraseContrib
            outputs.append(outState.reshaped([B, 1, stateDim]))
        }

        let outSeq = concatenated(outputs, axis: 1)
        let finalMem: MemoryStateV6 = (
            sFast: sFast, sMid: sMid, sPhrase: sPhrase, sSlow: sSlow, sUltra: sUltra, matrixMem: matMem
        )
        return (outputSeq: outSeq, finalState: finalMem)
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wR_fast": wR_fast, "bR_fast": bR_fast, "wB_fast": wB_fast, "bB_fast": bB_fast, "wG_fast": wG_fast, "bG_fast": bG_fast,
                "wFastToMid": wFastToMid, "wR_mid": wR_mid, "bR_mid": bR_mid, "wB_mid": wB_mid, "bB_mid": bB_mid, "wG_mid": wG_mid, "bG_mid": bG_mid,
                "wMidToPhrase": wMidToPhrase, "wR_phrase": wR_phrase, "bR_phrase": bR_phrase, "wB_phrase": wB_phrase, "bB_phrase": bB_phrase, "wG_phrase": wG_phrase, "bG_phrase": bG_phrase, "wPhraseOut": wPhraseOut,
                "wMidToSlow": wMidToSlow, "wPhraseToSlow": wPhraseToSlow, "wR_slow": wR_slow, "bR_slow": bR_slow, "wB_slow": wB_slow, "bB_slow": bB_slow, "wG_slow": wG_slow, "bG_slow": bG_slow,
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
            if let v = newValue["wMidToPhrase"] { wMidToPhrase = v }
            if let v = newValue["wR_phrase"] { wR_phrase = v }
            if let v = newValue["bR_phrase"] { bR_phrase = v }
            if let v = newValue["wB_phrase"] { wB_phrase = v }
            if let v = newValue["bB_phrase"] { bB_phrase = v }
            if let v = newValue["wG_phrase"] { wG_phrase = v }
            if let v = newValue["bG_phrase"] { bG_phrase = v }
            if let v = newValue["wPhraseOut"] { wPhraseOut = v }
            if let v = newValue["wMidToSlow"] { wMidToSlow = v }
            if let v = newValue["wPhraseToSlow"] { wPhraseToSlow = v }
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

/// PFUnifiedNeuralArchitectureV2_10M: Phase 25 ~10M-Parameter Scalable Unified Architecture.
/// Registered Trainable Parameters: 10,130,329 (Target window: 9,500,000 - 10,500,000).
/// Advances PFUnifiedNeuralArchitectureV1 via:
/// 1. 512-dim 264-symbol byte embedding.
/// 2. PFAdaptiveMemoryV6 (5 temporal bands spanning 0.4B..2,980B + 128x256 associative matrix memory).
/// 3. Context-Modulated Hierarchical Stages (768 -> 1152 -> 1536) where multi-timescale memory
///    actively conditions every stage rather than leaving hierarchical stages context-blind.
/// 4. Supervised entropy-guided early-exit heads and calibrated LayerNorm output head.
/// 5. Exact k=4 subspace algebraic compatibility with PFUnifiedNeuralArchitectureV1 for lossless
///    knowledge-preserving neural expansion.
public final class PFUnifiedNeuralArchitectureV2_10M: PFUnifiedArchitectureModeling, @unchecked Sendable {
    public let architectureIdentifier: String = "PFUnifiedNeuralArchitectureV2-10M"
    public let vocabSize: Int
    public let embeddingDim: Int
    public let stage1Dim: Int
    public let stage2Dim: Int
    public let stage3Dim: Int
    public let ctxBottleneckDim: Int

    public var embedding: MLXArray
    public var memoryV6: PFAdaptiveMemoryV6

    // Hierarchical Stage Projections
    public var wStage1: MLXArray; public var bStage1: MLXArray
    public var wStage1To2: MLXArray; public var bStage1To2: MLXArray
    public var wStage2To3: MLXArray; public var bStage2To3: MLXArray

    // Context-Conditioned Modulation Pathways (memOut -> Stages 1, 2, 3)
    public var wMemToStage1: MLXArray; public var gateStage1: MLXArray
    public var wMemToStage2: MLXArray; public var gateStage2: MLXArray
    public var wMemCtxBottleneck: MLXArray // [memStateDim, ctxBottleneckDim]
    public var wCtxToStage3: MLXArray      // [ctxBottleneckDim, stage3Dim]
    public var gateStage3: MLXArray

    // Early-Exit Prediction Heads
    public var wExitStage1: MLXArray; public var bExitStage1: MLXArray
    public var wExitStage2: MLXArray; public var bExitStage2: MLXArray

    // Final LayerNorm + Calibrated Output Head
    public var lnGamma: MLXArray; public var lnBeta: MLXArray
    public var wFinalOut: MLXArray; public var bFinalOut: MLXArray

    public var earlyExitThreshold: Float = 1.10
    public var earlyExitLossWeight: Float = 0.05
    private let eps: Float = 1e-5

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 512,
        stage1Dim: Int = 768,
        stage2Dim: Int = 1152,
        stage3Dim: Int = 1536,
        ctxBottleneckDim: Int = 96
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.stage1Dim = stage1Dim
        self.stage2Dim = stage2Dim
        self.stage3Dim = stage3Dim
        self.ctxBottleneckDim = ctxBottleneckDim

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let s1Scale = Float(1.0 / sqrt(Double(stage1Dim)))
        let s2Scale = Float(1.0 / sqrt(Double(stage2Dim)))

        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * embScale
        self.memoryV6 = PFAdaptiveMemoryV6(
            embeddingDim: embeddingDim,
            fastDim: 256,
            midDim: 256,
            phraseDim: 256,
            slowDim: 256,
            ultraDim: 256,
            keyDim: 128,
            valDim: 256
        )

        let memDim = memoryV6.stateDim // 1280
        let memScale = Float(1.0 / sqrt(Double(memDim)))
        let ctxScale = Float(1.0 / sqrt(Double(ctxBottleneckDim)))

        self.wStage1 = MLXRandom.normal([embeddingDim, stage1Dim]) * embScale
        self.bStage1 = MLXArray.zeros([stage1Dim])
        self.wStage1To2 = MLXRandom.normal([stage1Dim, stage2Dim]) * s1Scale
        self.bStage1To2 = MLXArray.zeros([stage2Dim])
        self.wStage2To3 = MLXRandom.normal([stage2Dim, stage3Dim]) * s2Scale
        self.bStage2To3 = MLXArray.zeros([stage3Dim])

        // Context modulation pathways
        self.wMemToStage1 = MLXRandom.normal([memDim, stage1Dim]) * memScale
        self.gateStage1 = MLXArray([Float](repeating: 0.15, count: stage1Dim))
        self.wMemToStage2 = MLXRandom.normal([memDim, stage2Dim]) * memScale
        self.gateStage2 = MLXArray([Float](repeating: 0.15, count: stage2Dim))
        self.wMemCtxBottleneck = MLXRandom.normal([memDim, ctxBottleneckDim]) * memScale
        self.wCtxToStage3 = MLXRandom.normal([ctxBottleneckDim, stage3Dim]) * ctxScale
        self.gateStage3 = MLXArray([Float](repeating: 0.15, count: stage3Dim))

        self.wExitStage1 = MLXRandom.normal([stage1Dim, vocabSize]) * (s1Scale * 0.05)
        self.bExitStage1 = MLXArray.zeros([vocabSize])
        self.wExitStage2 = MLXRandom.normal([stage2Dim, vocabSize]) * (s2Scale * 0.05)
        self.bExitStage2 = MLXArray.zeros([vocabSize])

        let finalInDim = stage3Dim + memDim // 1536 + 1280 = 2816
        let finalScale = Float(1.0 / sqrt(Double(finalInDim)))
        self.lnGamma = MLXArray.ones([finalInDim])
        self.lnBeta = MLXArray.zeros([finalInDim])
        self.wFinalOut = MLXRandom.normal([finalInDim, vocabSize]) * (finalScale * 0.05)
        self.bFinalOut = MLXArray.zeros([vocabSize])
    }

    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict: [String: MLXArray] = [
                "embedding": embedding,
                "wStage1": wStage1, "bStage1": bStage1,
                "wStage1To2": wStage1To2, "bStage1To2": bStage1To2,
                "wStage2To3": wStage2To3, "bStage2To3": bStage2To3,
                "wMemToStage1": wMemToStage1, "gateStage1": gateStage1,
                "wMemToStage2": wMemToStage2, "gateStage2": gateStage2,
                "wMemCtxBottleneck": wMemCtxBottleneck, "wCtxToStage3": wCtxToStage3, "gateStage3": gateStage3,
                "wExitStage1": wExitStage1, "bExitStage1": bExitStage1,
                "wExitStage2": wExitStage2, "bExitStage2": bExitStage2,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wFinalOut": wFinalOut, "bFinalOut": bFinalOut
            ]
            for (k, v) in memoryV6.parameters {
                dict["mem_" + k] = v
            }
            return dict
        }
        set {
            if let v = newValue["embedding"] { embedding = v }
            if let v = newValue["wStage1"] { wStage1 = v }
            if let v = newValue["bStage1"] { bStage1 = v }
            if let v = newValue["wStage1To2"] { wStage1To2 = v }
            if let v = newValue["bStage1To2"] { bStage1To2 = v }
            if let v = newValue["wStage2To3"] { wStage2To3 = v }
            if let v = newValue["bStage2To3"] { bStage2To3 = v }
            if let v = newValue["wMemToStage1"] { wMemToStage1 = v }
            if let v = newValue["gateStage1"] { gateStage1 = v }
            if let v = newValue["wMemToStage2"] { wMemToStage2 = v }
            if let v = newValue["gateStage2"] { gateStage2 = v }
            if let v = newValue["wMemCtxBottleneck"] { wMemCtxBottleneck = v }
            if let v = newValue["wCtxToStage3"] { wCtxToStage3 = v }
            if let v = newValue["gateStage3"] { gateStage3 = v }
            if let v = newValue["wExitStage1"] { wExitStage1 = v }
            if let v = newValue["bExitStage1"] { bExitStage1 = v }
            if let v = newValue["wExitStage2"] { wExitStage2 = v }
            if let v = newValue["bExitStage2"] { bExitStage2 = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"] { lnBeta = v }
            if let v = newValue["wFinalOut"] { wFinalOut = v }
            if let v = newValue["bFinalOut"] { bFinalOut = v }

            var memDict: [String: MLXArray] = [:]
            for (k, v) in newValue where k.hasPrefix("mem_") {
                memDict[String(k.dropFirst(4))] = v
            }
            if !memDict.isEmpty {
                memoryV6.parameters = memDict
            }
        }
    }

    public func forwardStep(
        tokenID: Int32,
        state: PFAdaptiveMemoryV6.MemoryStateV6?,
        allowEarlyExit: Bool = false,
        computeEntropy: Bool = false
    ) -> (logits: MLXArray, nextState: PFAdaptiveMemoryV6.MemoryStateV6, exitStage: Int, entropy: Float, hiddenSummary: MLXArray) {
        let curState: PFAdaptiveMemoryV6.MemoryStateV6
        if tokenID == Int32(ByteEncoder.resetTokenId) || state == nil {
            curState = memoryV6.initialMemoryState(batchSize: 1)
        } else {
            curState = state!
        }

        let x = embedding[Int(tokenID)].reshaped([1, embeddingDim])
        let (memOut, nextMemState) = memoryV6.step(x: x, state: curState)

        let ctx1 = tanh(matmul(memOut, wMemToStage1)) * gateStage1
        let h1 = maximum(matmul(x, wStage1) + bStage1 + ctx1, MLXArray(Float(0.0)))

        if allowEarlyExit {
            let logits1 = matmul(h1, wExitStage1) + bExitStage1
            let p1 = softmax(logits1, axis: -1)
            let ent1 = -(p1 * log(p1 + 1e-9)).sum().item(Float.self)
            if ent1 <= earlyExitThreshold {
                return (logits1, nextMemState, 1, ent1, memOut)
            }
        }

        let ctx2 = tanh(matmul(memOut, wMemToStage2)) * gateStage2
        let h2 = maximum(matmul(h1, wStage1To2) + bStage1To2 + ctx2, MLXArray(Float(0.0)))

        if allowEarlyExit {
            let logits2 = matmul(h2, wExitStage2) + bExitStage2
            let p2 = softmax(logits2, axis: -1)
            let ent2 = -(p2 * log(p2 + 1e-9)).sum().item(Float.self)
            if ent2 <= earlyExitThreshold {
                return (logits2, nextMemState, 2, ent2, memOut)
            }
        }

        let ctxLatent = tanh(matmul(memOut, wMemCtxBottleneck))
        let ctx3 = matmul(ctxLatent, wCtxToStage3) * gateStage3
        let h3 = maximum(matmul(h2, wStage2To3) + bStage2To3 + ctx3, MLXArray(Float(0.0)))

        let fused = concatenated([h3, memOut], axis: -1)
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let norm = ((fused - mean) / sqrt(variance + eps)) * lnGamma + lnBeta

        let finalLogits = matmul(norm, wFinalOut) + bFinalOut
        let entFinal: Float
        if computeEntropy || allowEarlyExit {
            let pFinal = softmax(finalLogits, axis: -1)
            entFinal = -(pFinal * log(pFinal + 1e-9)).sum().item(Float.self)
        } else {
            entFinal = .nan
        }

        return (finalLogits, nextMemState, 3, entFinal, norm)
    }

    /// Phase 28A-R1 canonical recurrence: one checkpoint-compatible token step
    /// per position. This intentionally does not use the fused sequence GEMMs.
    /// Input tokens are discrete; gradients flow through model parameters.
    public func forwardSequenceCanonical(
        tokens: MLXArray,
        initialState: PFAdaptiveMemoryV6.MemoryStateV6? = nil,
        isDocumentStart: Bool = false
    ) -> (logits: MLXArray, finalState: PFAdaptiveMemoryV6.MemoryStateV6) {
        precondition(tokens.shape.count == 2 && tokens.shape[0] == 1 && tokens.shape[1] > 0)
        let ids = tokens.asArray(Int32.self)
        var state = isDocumentStart ? nil : initialState
        var rows: [MLXArray] = []
        rows.reserveCapacity(ids.count)
        for id in ids {
            let (logits, next, _, _, _) = forwardStep(
                tokenID: id, state: state, allowEarlyExit: false, computeEntropy: false)
            rows.append(logits.reshaped([1, 1, vocabSize]))
            state = next
        }
        return (concatenated(rows, axis: 1), state!)
    }

    public func canonicalLoss(
        tokens: MLXArray,
        lossMask: MLXArray? = nil,
        isDocumentStart: Bool = false
    ) -> MLXArray {
        let count = tokens.shape[1]
        precondition(count >= 2)
        let inputs = tokens[0..., 0..<(count - 1)]
        let targets = tokens[0..., 1..<count]
        let (logits, _) = forwardSequenceCanonical(tokens: inputs, isDocumentStart: isDocumentStart)
        let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
        let tokenNLL = -takeAlong(logProbs, targets.reshaped([1, count - 1, 1]), axis: -1).squeezed(axis: -1)
        if let mask = lossMask {
            let targetMask = mask[0..., 1..<count]
            return (tokenNLL * targetMask).sum() / maximum(targetMask.sum(), MLXArray(Float(1.0)))
        }
        return tokenNLL.mean()
    }

    public func forwardSequence(
        tokens: MLXArray, // [B, T]
        initialState: PFAdaptiveMemoryV6.MemoryStateV6? = nil,
        isDocumentStart: Bool = false
    ) -> (logits: MLXArray, stage1Logits: MLXArray?, stage2Logits: MLXArray?, finalState: PFAdaptiveMemoryV6.MemoryStateV6) {
        let B = tokens.shape[0]
        let startState = (isDocumentStart || initialState == nil) ? memoryV6.initialMemoryState(batchSize: B) : initialState!
        let resetMask = (tokens .!= MLXArray(Int32(ByteEncoder.resetTokenId))).asType(.float32)

        let xSeq = embedding[tokens] // [B, T, E]
        let (memSeq, finalMem) = memoryV6.forwardSequenceFused(xSeq: xSeq, initialState: startState, resetMask: resetMask)

        let ctx1 = tanh(matmul(memSeq, wMemToStage1)) * gateStage1
        let h1Seq = maximum(matmul(xSeq, wStage1) + bStage1 + ctx1, MLXArray(Float(0.0)))

        let ctx2 = tanh(matmul(memSeq, wMemToStage2)) * gateStage2
        let h2Seq = maximum(matmul(h1Seq, wStage1To2) + bStage1To2 + ctx2, MLXArray(Float(0.0)))

        let ctxLatent = tanh(matmul(memSeq, wMemCtxBottleneck))
        let ctx3 = matmul(ctxLatent, wCtxToStage3) * gateStage3
        let h3Seq = maximum(matmul(h2Seq, wStage2To3) + bStage2To3 + ctx3, MLXArray(Float(0.0)))

        let fused = concatenated([h3Seq, memSeq], axis: -1)
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let norm = ((fused - mean) / sqrt(variance + eps)) * lnGamma + lnBeta

        let finalLogits = matmul(norm, wFinalOut) + bFinalOut
        let s1Logits = earlyExitLossWeight > 0 ? (matmul(h1Seq, wExitStage1) + bExitStage1) : nil
        let s2Logits = earlyExitLossWeight > 0 ? (matmul(h2Seq, wExitStage2) + bExitStage2) : nil

        return (finalLogits, s1Logits, s2Logits, finalMem)
    }

    public func loss(
        tokens: MLXArray,
        lossMask: MLXArray? = nil,
        initialState: PFAdaptiveMemoryV6.MemoryStateV6? = nil,
        isDocumentStart: Bool = false,
        includeAuxiliaryLoss: Bool = false
    ) -> (loss: MLXArray, finalState: PFAdaptiveMemoryV6.MemoryStateV6) {
        let T = tokens.shape[1]
        let inputs = tokens[0..., 0..<(T - 1)]
        let targets = tokens[0..., 1..<T]

        let (logits, s1Logits, s2Logits, nextState) = forwardSequence(
            tokens: inputs,
            initialState: initialState,
            isDocumentStart: isDocumentStart
        )

        func maskedNLL(_ z: MLXArray) -> MLXArray {
            let logProbs = z - logSumExp(z, axis: -1, keepDims: true)
            let tExp = targets.reshaped([targets.shape[0], targets.shape[1], 1])
            let tokNLL = -takeAlong(logProbs, tExp, axis: -1).squeezed(axis: -1)
            if let m = lossMask {
                let targetMask = m[0..., 1..<T]
                let denom = maximum(targetMask.sum(), MLXArray(Float(1.0)))
                return (tokNLL * targetMask).sum() / denom
            } else {
                return tokNLL.mean()
            }
        }

        var totalLoss = maskedNLL(logits)
        if includeAuxiliaryLoss, let z1 = s1Logits, let z2 = s2Logits, earlyExitLossWeight > 0 {
            totalLoss = totalLoss + MLXArray(earlyExitLossWeight) * 0.5 * (maskedNLL(z1) + maskedNLL(z2))
        }
        return (totalLoss, nextState)
    }

    // MARK: - PFUnifiedArchitectureModeling Conformance

    public static func packState(_ st: PFAdaptiveMemoryV6.MemoryStateV6) -> [String: MLXArray] {
        [
            "sFast": st.sFast, "sMid": st.sMid, "sPhrase": st.sPhrase,
            "sSlow": st.sSlow, "sUltra": st.sUltra, "matrixMem": st.matrixMem
        ]
    }

    public func unpackState(_ dict: [String: MLXArray]?, batchSize: Int = 1) -> PFAdaptiveMemoryV6.MemoryStateV6 {
        guard let d = dict,
              let sf = d["sFast"], let sm = d["sMid"], let sp = d["sPhrase"],
              let ss = d["sSlow"], let su = d["sUltra"], let mm = d["matrixMem"] else {
            return memoryV6.initialMemoryState(batchSize: batchSize)
        }
        return (sFast: sf, sMid: sm, sPhrase: sp, sSlow: ss, sUltra: su, matrixMem: mm)
    }

    public func resetOpaqueState(batchSize: Int = 1) -> [String: MLXArray] {
        Self.packState(memoryV6.initialMemoryState(batchSize: batchSize))
    }

    public func detachOpaqueState(_ state: [String: MLXArray]) -> [String: MLXArray] {
        let vals = Array(state.values)
        eval(vals)
        var out: [String: MLXArray] = [:]
        for (k, v) in state { out[k] = stopGradient(v) }
        return out
    }

    public func forwardStepOpaque(
        tokenID: Int32,
        state: [String: MLXArray]?,
        allowEarlyExit: Bool = false
    ) -> (logits: MLXArray, nextState: [String: MLXArray], exitStage: Int, entropy: Float, hiddenSummary: MLXArray) {
        let unpacked = state == nil ? nil : unpackState(state, batchSize: 1)
        let (logits, nextSt, stage, ent, hid) = forwardStep(
            tokenID: tokenID,
            state: unpacked,
            allowEarlyExit: allowEarlyExit,
            computeEntropy: allowEarlyExit
        )
        return (logits, Self.packState(nextSt), stage, ent, hid)
    }

    public func forwardSequenceOpaque(
        tokens: MLXArray,
        initialState: [String: MLXArray]?,
        isDocumentStart: Bool
    ) -> (logits: MLXArray, finalState: [String: MLXArray]) {
        let B = tokens.shape[0]
        let unpacked = initialState == nil ? nil : unpackState(initialState, batchSize: B)
        let (logits, _, _, nextSt) = forwardSequence(tokens: tokens, initialState: unpacked, isDocumentStart: isDocumentStart)
        return (logits, Self.packState(nextSt))
    }

    public func lossOpaque(
        tokens: MLXArray,
        lossMask: MLXArray? = nil,
        initialState: [String: MLXArray]?,
        isDocumentStart: Bool = false
    ) -> (loss: MLXArray, finalState: [String: MLXArray]) {
        let B = tokens.shape[0]
        let unpacked = initialState == nil ? nil : unpackState(initialState, batchSize: B)
        let (l, nextSt) = loss(tokens: tokens, lossMask: lossMask, initialState: unpacked, isDocumentStart: isDocumentStart)
        return (l, Self.packState(nextSt))
    }
}

/// Scalable Unified Architecture Roadmap distinguishing genuinely implemented unified architectures
/// from registered parallel-state foundation profiles.
public struct UnifiedScalingRoadmapEntry: Codable, Sendable {
    public let profileName: String
    public let architectureFamily: String // "Unified" or "ParallelDense"
    public let implementationStatus: String // "Implemented & Verified", "Registered Parallel Profile", "Planned Unified Scale"
    public let targetParameters: Int
    public let exactParameters: Int
    public let embeddingDim: Int
    public let temporalBands: Int
    public let stateVectorDim: Int
    public let matrixMemoryShape: String
    public let hierarchicalStages: [Int]
    public let estimated8BitTrainRAM_MB: Double
}

public enum PFUnifiedScalingRoadmap {
    public static func generateRoadmap(
        actualV1Params: Int,
        actualV2Params: Int,
        actual1BParams: Int,
        actualV3DeltaParams: Int? = nil
    ) -> [UnifiedScalingRoadmapEntry] {
        var list: [UnifiedScalingRoadmapEntry] = [
            UnifiedScalingRoadmapEntry(
                profileName: "PFUnifiedNeuralArchitectureV1",
                architectureFamily: "Unified",
                implementationStatus: "Implemented & Production Trained (Step 44,100+)",
                targetParameters: 1_000_000,
                exactParameters: actualV1Params,
                embeddingDim: 256,
                temporalBands: 4,
                stateVectorDim: 256,
                matrixMemoryShape: "64x64",
                hierarchicalStages: [192, 288, 384],
                estimated8BitTrainRAM_MB: 18.5
            ),
            UnifiedScalingRoadmapEntry(
                profileName: "PFUnifiedNeuralArchitectureV2-10M",
                architectureFamily: "Unified",
                implementationStatus: "Implemented & Verified in Phase 25–27 (Step 176,382)",
                targetParameters: 10_000_000,
                exactParameters: actualV2Params,
                embeddingDim: 512,
                temporalBands: 5,
                stateVectorDim: 1280,
                matrixMemoryShape: "128x256",
                hierarchicalStages: [768, 1152, 1536],
                estimated8BitTrainRAM_MB: 142.0
            )
        ]
        if let v3 = actualV3DeltaParams {
            list.append(UnifiedScalingRoadmapEntry(
                profileName: "PFUnifiedNeuralArchitectureV3-10M-Delta",
                architectureFamily: "Unified",
                implementationStatus: "Implemented & Verified in Phase 28 (Delta-Rule Relational Memory)",
                targetParameters: 10_130_000,
                exactParameters: v3,
                embeddingDim: 512,
                temporalBands: 5,
                stateVectorDim: 1280,
                matrixMemoryShape: "256x128 (Delta-Rule)",
                hierarchicalStages: [768, 1152, 1536],
                estimated8BitTrainRAM_MB: 148.0
            ))
        }
        list.append(contentsOf: [
            UnifiedScalingRoadmapEntry(
                profileName: "PFUnified-50M (Roadmap)",
                architectureFamily: "Unified",
                implementationStatus: "Planned Unified Scale (Parallel 50,407,016 Registered)",
                targetParameters: 50_000_000,
                exactParameters: 50_184_456,
                embeddingDim: 768,
                temporalBands: 5,
                stateVectorDim: 2560,
                matrixMemoryShape: "256x512",
                hierarchicalStages: [1536, 2304, 3072],
                estimated8BitTrainRAM_MB: 620.0
            ),
            UnifiedScalingRoadmapEntry(
                profileName: "PFUnified-124M (Roadmap)",
                architectureFamily: "Unified",
                implementationStatus: "Planned Unified Scale (Parallel 124M Registered)",
                targetParameters: 124_000_000,
                exactParameters: 124_862_216,
                embeddingDim: 1024,
                temporalBands: 6,
                stateVectorDim: 3840,
                matrixMemoryShape: "384x768",
                hierarchicalStages: [2304, 3456, 4608],
                estimated8BitTrainRAM_MB: 1480.0
            ),
            UnifiedScalingRoadmapEntry(
                profileName: "PFUnified-250M (Roadmap)",
                architectureFamily: "Unified",
                implementationStatus: "Planned Unified Intermediate Scale",
                targetParameters: 250_000_000,
                exactParameters: 251_412_744,
                embeddingDim: 1280,
                temporalBands: 6,
                stateVectorDim: 5120,
                matrixMemoryShape: "512x1024",
                hierarchicalStages: [3072, 4608, 6144],
                estimated8BitTrainRAM_MB: 2890.0
            ),
            UnifiedScalingRoadmapEntry(
                profileName: "PFUnified-500M (Roadmap)",
                architectureFamily: "Unified",
                implementationStatus: "Planned Unified Scale (Parallel 510,778,632 Registered)",
                targetParameters: 500_000_000,
                exactParameters: 503_884_040,
                embeddingDim: 1536,
                temporalBands: 6,
                stateVectorDim: 6144,
                matrixMemoryShape: "512x1536",
                hierarchicalStages: [4096, 6144, 8192],
                estimated8BitTrainRAM_MB: 5640.0
            ),
            UnifiedScalingRoadmapEntry(
                profileName: "PFRT-1B-Parallel-Dense-27L",
                architectureFamily: "ParallelDense",
                implementationStatus: "Implemented & Certified on 24 GiB M5 (Registered 1B Target)",
                targetParameters: 1_020_836_616,
                exactParameters: actual1BParams,
                embeddingDim: 2048,
                temporalBands: 27,
                stateVectorDim: 4608,
                matrixMemoryShape: "N/A (27L Affine State)",
                hierarchicalStages: [4608],
                estimated8BitTrainRAM_MB: 11088.0
            ),
            UnifiedScalingRoadmapEntry(
                profileName: "PFUnified-1B (Long-Term Target)",
                architectureFamily: "Unified",
                implementationStatus: "Planned Unified 1.02B Convergence Target",
                targetParameters: 1_020_836_616,
                exactParameters: 1_020_836_616,
                embeddingDim: 2048,
                temporalBands: 6,
                stateVectorDim: 8192,
                matrixMemoryShape: "768x2048",
                hierarchicalStages: [6144, 8192, 12288],
                estimated8BitTrainRAM_MB: 11420.0
            )
        ])
        return list
    }
}
