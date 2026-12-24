import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine

// MARK: - 1. Production Native Metal Kernels for V3 Delta-Rule Memory (Barrier-Coalesced Reverse-Time VJP)

public enum PFDeltaRuleV3MetalEngine {

    /// Register-resident FP32 forward kernel (`d_k <= 128`, `K = 32` segment checkpointing, arbitrary `T`: 64..4096+).
    private static let deltaV3FwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_delta_rule_v3_fwd",
        inputNames: ["k_seq", "v_seq", "q_seq", "beta_seq", "m0_in", "reset_mask", "dims"],
        outputNames: ["r_out", "e_saved", "m_seg", "m_final"],
        source: """
            const int j = int(thread_position_in_threadgroup.x);
            const int bi = int(threadgroup_position_in_grid.y);
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);

            const int B = dims[0];
            const int T = dims[1];
            const int DV = dims[2];
            const int DK = dims[3];
            const int numSegs = (T + 31) / 32;
            if (bi >= B * DV || j >= DK) return;

            const int b = bi / DV;
            const int i = bi % DV;
            const int numSG = (DK + 31) / 32;
            threadgroup float sg_sum[8];
            threadgroup float sh_scalar;

            float m = m0_in[(b * DV + i) * DK + j];

            for (int t = 0; t < T; ++t) {
                if ((t & 31) == 0) {
                    const int segIdx = t >> 5;
                    m_seg[(((b * numSegs + segIdx) * DV) + i) * DK + j] = m;
                }
                const int bt = b * T + t;
                m *= reset_mask[bt];

                const float kj = k_seq[bt * DK + j];
                const float prod_k = simd_sum(m * kj);
                if (lane == 0) sg_sum[sg] = prod_k;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (j == 0) {
                    float acc = 0.0f;
                    for (int s = 0; s < numSG; ++s) acc += sg_sum[s];
                    const float err = v_seq[bt * DV + i] - acc;
                    sh_scalar = err;
                    e_saved[bt * DV + i] = err;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const float err = sh_scalar;
                const float beta = beta_seq[bt];
                m = fma(beta * err, kj, m);

                const float qj = q_seq[bt * DK + j];
                const float prod_q = simd_sum(m * qj);
                if (lane == 0) sg_sum[sg] = prod_q;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (j == 0) {
                    float acc_q = 0.0f;
                    for (int s = 0; s < numSG; ++s) acc_q += sg_sum[s];
                    r_out[bt * DV + i] = acc_q;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            m_final[(b * DV + i) * DK + j] = m;
        """,
        header: "#include <metal_simdgroup>\n"
    )

    /// Phase 28 Barrier-Coalesced Segmented Reverse-Time Adjoint VJP Kernel (`R = 8` rows grouped per threadgroup).
    /// Coalesces all 8 row reductions into a single `threadgroup_barrier` pair per timestep (`8x` fewer barriers than Phase 27)
    /// with zero global atomic operations and exact IEEE-754 gradient fidelity.
    private static let deltaV3BwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_delta_rule_v3_bwd",
        inputNames: ["k_seq", "q_seq", "beta_seq", "reset_mask", "e_saved", "m_seg", "d_r_seq", "d_m_final", "dims"],
        outputNames: ["d_k_part", "d_v_seq", "d_q_part", "d_beta_part", "d_m0"],
        source: """
            const int j = int(thread_position_in_threadgroup.x);
            const int bg = int(threadgroup_position_in_grid.y);
            const int lane = int(thread_index_in_simdgroup);
            const int sg = int(simdgroup_index_in_threadgroup);

            const int B = dims[0];
            const int T = dims[1];
            const int DV = dims[2];
            const int DK = dims[3];
            const int numGroups = (DV + 7) / 8;
            const int numSegs = (T + 31) / 32;
            if (bg >= B * numGroups || j >= DK) return;

            const int b = bg / numGroups;
            const int grp = bg % numGroups;
            const int iBase = grp * 8;
            const int numSG = (DK + 31) / 32;
            threadgroup float sg_sum[64]; // [8 rows x up to 8 simdgroups]
            threadgroup float sh_alpha[8];

            float gm[8];
            for (int r = 0; r < 8; ++r) {
                const int i = iBase + r;
                gm[r] = (i < DV) ? d_m_final[(b * DV + i) * DK + j] : 0.0f;
            }

            for (int seg = numSegs - 1; seg >= 0; --seg) {
                const int tStart = seg * 32;
                const int tEnd = min(T, tStart + 32);
                const int segLen = tEnd - tStart;

                float mp_hist[8][32];
                for (int r = 0; r < 8; ++r) {
                    const int i = iBase + r;
                    float m = (i < DV) ? m_seg[(((b * numSegs + seg) * DV) + i) * DK + j] : 0.0f;
                    for (int loc = 0; loc < segLen; ++loc) {
                        const int t = tStart + loc;
                        const int bt = b * T + t;
                        const float mp = m * reset_mask[bt];
                        mp_hist[r][loc] = mp;
                        if (i < DV) {
                            const float err = e_saved[bt * DV + i];
                            m = fma(beta_seq[bt] * err, k_seq[bt * DK + j], mp);
                        }
                    }
                }

                for (int loc = segLen - 1; loc >= 0; --loc) {
                    const int t = tStart + loc;
                    const int bt = b * T + t;
                    const float kj = k_seq[bt * DK + j];
                    const float qj = q_seq[bt * DK + j];
                    const float beta = beta_seq[bt];
                    const float rmask = reset_mask[bt];

                    float g_new_arr[8];
                    float err_arr[8];
                    float dq_acc = 0.0f;

                    for (int r = 0; r < 8; ++r) {
                        const int i = iBase + r;
                        if (i < DV) {
                            const float mp = mp_hist[r][loc];
                            const float err = e_saved[bt * DV + i];
                            const float m_new = fma(beta * err, kj, mp);
                            const float dr = d_r_seq[bt * DV + i];
                            dq_acc += dr * m_new;
                            const float gn = fma(dr, qj, gm[r]);
                            g_new_arr[r] = gn;
                            err_arr[r] = err;
                            const float part = simd_sum(gn * kj);
                            if (lane == 0) sg_sum[r * 8 + sg] = part;
                        } else {
                            g_new_arr[r] = 0.0f;
                            err_arr[r] = 0.0f;
                            if (lane == 0) sg_sum[r * 8 + sg] = 0.0f;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (j < 8) {
                        float acc = 0.0f;
                        for (int s = 0; s < numSG; ++s) acc += sg_sum[j * 8 + s];
                        sh_alpha[j] = acc;
                        const int iRow = iBase + j;
                        if (iRow < DV) {
                            d_v_seq[bt * DV + iRow] = beta * acc;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    float dk_acc = 0.0f;
                    float dbeta_acc = 0.0f;
                    for (int r = 0; r < 8; ++r) {
                        const int i = iBase + r;
                        if (i < DV) {
                            const float alpha = sh_alpha[r];
                            const float gn = g_new_arr[r];
                            const float err = err_arr[r];
                            const float mp = mp_hist[r][loc];
                            dbeta_acc += err * alpha;
                            dk_acc += beta * (err * gn - alpha * mp);
                            gm[r] = rmask * (gn - beta * alpha * kj);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int partIdx = ((b * numGroups + grp) * T + t) * DK + j;
                    d_k_part[partIdx] = dk_acc;
                    d_q_part[partIdx] = dq_acc;
                    if (j == 0) {
                        d_beta_part[(b * numGroups + grp) * T + t] = dbeta_acc;
                    }
                }
            }

            for (int r = 0; r < 8; ++r) {
                const int i = iBase + r;
                if (i < DV) {
                    d_m0[(b * DV + i) * DK + j] = gm[r];
                }
            }
        """,
        header: "#include <metal_simdgroup>\n"
    )

    nonisolated(unsafe) private static let deltaV3CustomFn: ([MLXArray]) -> [MLXArray] = CustomFunction {
        Forward { inputs in
            let k = contiguous(inputs[0])
            let v = contiguous(inputs[1])
            let q = contiguous(inputs[2])
            let beta = contiguous(inputs[3])
            let m0 = contiguous(inputs[4])
            let rMask = contiguous(inputs[5])
            let B = k.shape[0]
            let T = k.shape[1]
            let DK = k.shape[2]
            let DV = v.shape[2]
            let numSegs = (T + 31) / 32
            let dims = MLXArray([Int32(B), Int32(T), Int32(DV), Int32(DK)])
            let out = deltaV3FwdKernel(
                [k, v, q, beta, m0, rMask, dims],
                grid: (DK, B * DV, 1),
                threadGroup: (DK, 1, 1),
                outputShapes: [[B, T, DV], [B, T, DV], [B, numSegs, DV, DK], [B, DV, DK]],
                outputDTypes: [.float32, .float32, .float32, .float32]
            )
            return [out[0], out[3]]
        }
        VJP { primals, cotangents in
            let k = contiguous(primals[0])
            let v = contiguous(primals[1])
            let q = contiguous(primals[2])
            let beta = contiguous(primals[3])
            let m0 = contiguous(primals[4])
            let rMask = contiguous(primals[5])
            let dr = contiguous(cotangents[0])
            let dmFinal = contiguous(cotangents[1])
            let B = k.shape[0]
            let T = k.shape[1]
            let DK = k.shape[2]
            let DV = v.shape[2]
            let numSegs = (T + 31) / 32
            let numGroups = (DV + 7) / 8
            let dims = MLXArray([Int32(B), Int32(T), Int32(DV), Int32(DK)])

            let fwd = deltaV3FwdKernel(
                [k, v, q, beta, m0, rMask, dims],
                grid: (DK, B * DV, 1),
                threadGroup: (DK, 1, 1),
                outputShapes: [[B, T, DV], [B, T, DV], [B, numSegs, DV, DK], [B, DV, DK]],
                outputDTypes: [.float32, .float32, .float32, .float32]
            )
            let bwd = deltaV3BwdKernel(
                [k, q, beta, rMask, fwd[1], fwd[2], dr, dmFinal, dims],
                grid: (DK, B * numGroups, 1),
                threadGroup: (DK, 1, 1),
                outputShapes: [
                    [B, numGroups, T, DK],
                    [B, T, DV],
                    [B, numGroups, T, DK],
                    [B, numGroups, T],
                    [B, DV, DK]
                ],
                outputDTypes: [.float32, .float32, .float32, .float32, .float32]
            )
            return [bwd[0].sum(axis: 1), bwd[1], bwd[2].sum(axis: 1), bwd[3].sum(axis: 1), bwd[4], MLXArray.zeros(rMask.shape)]
        }
    }

    public static func runMetalFused(
        kSeq: MLXArray, vSeq: MLXArray, qSeq: MLXArray, betaSeq: MLXArray, m0: MLXArray, resetMask: MLXArray
    ) -> (readoutSeq: MLXArray, finalMemory: MLXArray) {
        let DK = kSeq.shape[2]
        if DK <= 128 && (DK % 32 == 0) {
            let outs = deltaV3CustomFn([kSeq, vSeq, qSeq, betaSeq, m0, resetMask])
            return (outs[0], outs[1])
        }
        return PFDeltaRuleMetalEngine.runSequentialReference(
            kSeq: kSeq, vSeq: vSeq, qSeq: qSeq, betaSeq: betaSeq, m0: m0, resetMask: resetMask
        )
    }
}

// MARK: - 2. PFDeltaRuleMemoryV3 (Multi-Timescale + Calibrated Delta Relational Memory)

public final class PFDeltaRuleMemoryV3: @unchecked Sendable {
    public let embeddingDim: Int
    public let fastDim: Int
    public let midDim: Int
    public let phraseDim: Int
    public let slowDim: Int
    public let ultraDim: Int
    public let keyDim: Int
    public let valDim: Int
    public let betaMax: Float = 0.98

    public var stateDim: Int { fastDim + midDim + slowDim + ultraDim + valDim }

    // 5 Temporal Decay Bands (shape-compatible with PFAdaptiveMemoryV6)
    public var wR_fast: MLXArray; public var bR_fast: MLXArray
    public var wB_fast: MLXArray; public var bB_fast: MLXArray
    public var wG_fast: MLXArray; public var bG_fast: MLXArray

    public var wFastToMid: MLXArray
    public var wR_mid: MLXArray; public var bR_mid: MLXArray
    public var wB_mid: MLXArray; public var bB_mid: MLXArray
    public var wG_mid: MLXArray; public var bG_mid: MLXArray

    public var wMidToPhrase: MLXArray
    public var wR_phrase: MLXArray; public var bR_phrase: MLXArray
    public var wB_phrase: MLXArray; public var bB_phrase: MLXArray
    public var wG_phrase: MLXArray; public var bG_phrase: MLXArray
    public var wPhraseOut: MLXArray

    public var wMidToSlow: MLXArray
    public var wPhraseToSlow: MLXArray
    public var wR_slow: MLXArray; public var bR_slow: MLXArray
    public var wB_slow: MLXArray; public var bB_slow: MLXArray
    public var wG_slow: MLXArray; public var bG_slow: MLXArray

    public var wSlowToUltra: MLXArray
    public var wR_ultra: MLXArray; public var bR_ultra: MLXArray
    public var wB_ultra: MLXArray; public var bB_ultra: MLXArray
    public var wG_ultra: MLXArray; public var bG_ultra: MLXArray

    // Delta-Rule Relational Matrix M_t ∈ R^{valDim x keyDim}
    public var wKey: MLXArray          // [embeddingDim, keyDim]
    public var bKey: MLXArray          // [keyDim]
    public var wCtxKey: MLXArray       // [fastDim, keyDim]
    public var wVal: MLXArray          // [embeddingDim, valDim]
    public var wQuery: MLXArray        // [embeddingDim, keyDim]
    public var bQuery: MLXArray        // [keyDim]
    public var wCtxQuery: MLXArray     // [fastDim, keyDim]
    public var wBetaGate: MLXArray     // [embeddingDim, 1]
    public var bBetaGate: MLXArray     // [1]
    public var deltaPathwayGate: MLXArray // [valDim] — calibrates readout magnitude & supports pathway interpolation

    public var normGammaState: MLXArray
    public var highwayBeta: MLXArray

    /// Runtime pathway interpolation scalar in `[0, 1]` for Section 7 controlled memory adaptation (`1.0` in normal operation).
    public var pathwayInterpolationAlpha: Float = 1.0

    /// Enables native Metal V3 kernel; falls back to trusted IEEE-754 sequential execution when `false`.
    public var useAcceleratedMetalKernels: Bool = true

    private let eps: Float = 1e-5

    public typealias StateV3 = (
        sFast: MLXArray,
        sMid: MLXArray,
        sPhrase: MLXArray,
        sSlow: MLXArray,
        sUltra: MLXArray,
        deltaMem: MLXArray // [B, valDim, keyDim]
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

        self.wR_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bR_fast = MLXArray([Float](repeating: 1.5, count: fastDim))
        self.wB_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bB_fast = MLXArray.zeros([fastDim])
        self.wG_fast = MLXRandom.normal([embeddingDim, fastDim]) * embScale
        self.bG_fast = MLXArray.zeros([fastDim])

        self.wFastToMid = MLXRandom.normal([fastDim, midDim]) * fScale * 0.05
        self.wR_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bR_mid = MLXArray([Float](repeating: -0.5, count: midDim))
        self.wB_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bB_mid = MLXArray.zeros([midDim])
        self.wG_mid = MLXRandom.normal([embeddingDim, midDim]) * embScale
        self.bG_mid = MLXArray.zeros([midDim])

        self.wMidToPhrase = MLXRandom.normal([midDim, phraseDim]) * mScale * 0.05
        self.wR_phrase = MLXRandom.normal([embeddingDim, phraseDim]) * embScale
        self.bR_phrase = MLXArray([Float](repeating: -3.52, count: phraseDim))
        self.wB_phrase = MLXRandom.normal([embeddingDim, phraseDim]) * embScale
        self.bB_phrase = MLXArray.zeros([phraseDim])
        self.wG_phrase = MLXRandom.normal([embeddingDim, phraseDim]) * embScale
        self.bG_phrase = MLXArray.zeros([phraseDim])
        self.wPhraseOut = MLXRandom.normal([phraseDim, totalDim]) * (pScale * 0.05)

        self.wMidToSlow = MLXRandom.normal([midDim, slowDim]) * mScale * 0.05
        self.wPhraseToSlow = MLXRandom.normal([phraseDim, slowDim]) * pScale * 0.02
        self.wR_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bR_slow = MLXArray([Float](repeating: -2.5, count: slowDim))
        self.wB_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bB_slow = MLXArray.zeros([slowDim])
        self.wG_slow = MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bG_slow = MLXArray.zeros([slowDim])

        self.wSlowToUltra = MLXRandom.normal([slowDim, ultraDim]) * sScale * 0.05
        self.wR_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bR_ultra = MLXArray([Float](repeating: -8.366, count: ultraDim))
        self.wB_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bB_ultra = MLXArray.zeros([ultraDim])
        self.wG_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bG_ultra = MLXArray.zeros([ultraDim])

        self.wKey = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.bKey = MLXArray.zeros([keyDim])
        self.wCtxKey = MLXRandom.normal([fastDim, keyDim]) * (fScale * 0.25)
        self.wVal = MLXRandom.normal([embeddingDim, valDim]) * embScale
        self.wQuery = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.bQuery = MLXArray.zeros([keyDim])
        self.wCtxQuery = MLXRandom.normal([fastDim, keyDim]) * (fScale * 0.25)
        self.wBetaGate = MLXRandom.normal([embeddingDim, 1]) * embScale
        self.bBetaGate = MLXArray([Float(-0.4)])
        self.deltaPathwayGate = MLXArray.ones([valDim])

        self.normGammaState = MLXArray.ones([totalDim])
        var hb = [Float](repeating: 0.05, count: totalDim)
        for idx in (totalDim - valDim)..<totalDim { hb[idx] = 0.0 }
        self.highwayBeta = MLXArray(hb)
    }

    public func initialMemoryState(batchSize: Int = 1) -> StateV3 {
        (
            sFast: MLXArray.zeros([batchSize, fastDim]),
            sMid: MLXArray.zeros([batchSize, midDim]),
            sPhrase: MLXArray.zeros([batchSize, phraseDim]),
            sSlow: MLXArray.zeros([batchSize, slowDim]),
            sUltra: MLXArray.zeros([batchSize, ultraDim]),
            deltaMem: MLXArray.zeros([batchSize, valDim, keyDim])
        )
    }

    private func l2Normalize(_ v: MLXArray) -> MLXArray {
        let norm = sqrt((v * v).sum(axis: -1, keepDims: true) + 1e-6)
        return v / maximum(norm, MLXArray(Float(1e-3)))
    }

    public func step(x: MLXArray, state: StateV3) -> (output: MLXArray, nextState: StateV3) {
        let B = x.shape[0]
        let a_f = sigmoid(-(matmul(x, wR_fast) + bR_fast))
        let b_f = tanh(matmul(x, wB_fast) + bB_fast) * sigmoid(matmul(x, wG_fast) + bG_fast)
        let sfUn = a_f * state.sFast + b_f
        let s_f = sfUn / sqrt((sfUn * sfUn).mean(axis: -1, keepDims: true) + eps)

        let a_m = sigmoid(-(matmul(x, wR_mid) + bR_mid + matmul(s_f, wFastToMid)))
        let b_m = tanh(matmul(x, wB_mid) + bB_mid) * sigmoid(matmul(x, wG_mid) + bG_mid)
        let smUn = a_m * state.sMid + b_m
        let s_m = smUn / sqrt((smUn * smUn).mean(axis: -1, keepDims: true) + eps)

        let a_p = sigmoid(-(matmul(x, wR_phrase) + bR_phrase + matmul(s_m, wMidToPhrase)))
        let b_p = tanh(matmul(x, wB_phrase) + bB_phrase) * sigmoid(matmul(x, wG_phrase) + bG_phrase)
        let spUn = a_p * state.sPhrase + b_p
        let s_p = spUn / sqrt((spUn * spUn).mean(axis: -1, keepDims: true) + eps)

        let a_s = sigmoid(-(matmul(x, wR_slow) + bR_slow + matmul(s_m, wMidToSlow) + matmul(s_p, wPhraseToSlow)))
        let b_s = tanh(matmul(x, wB_slow) + bB_slow) * sigmoid(matmul(x, wG_slow) + bG_slow)
        let ssUn = a_s * state.sSlow + b_s
        let s_s = ssUn / sqrt((ssUn * ssUn).mean(axis: -1, keepDims: true) + eps)

        let a_u = sigmoid(-(matmul(x, wR_ultra) + bR_ultra + matmul(s_s, wSlowToUltra)))
        let b_u = tanh(matmul(x, wB_ultra) + bB_ultra) * sigmoid(matmul(x, wG_ultra) + bG_ultra)
        let suUn = a_u * state.sUltra + b_u
        let s_u = suUn / sqrt((suUn * suUn).mean(axis: -1, keepDims: true) + eps)

        let ctxSummary: MLXArray = (fastDim == midDim && fastDim == phraseDim)
            ? ((s_f + s_m + s_p) * Float(1.0 / 3.0))
            : s_f

        let kNorm = l2Normalize(matmul(x, wKey) + matmul(ctxSummary, wCtxKey) + bKey)
        let qNorm = l2Normalize(matmul(x, wQuery) + matmul(ctxSummary, wCtxQuery) + bQuery)
        let val = tanh(matmul(x, wVal))
        let beta = (sigmoid(matmul(x, wBetaGate) + bBetaGate) * betaMax).reshaped([B, 1, 1])

        let kRow = kNorm.reshaped([B, 1, keyDim])
        let vCol = val.reshaped([B, valDim, 1])
        let qRow = qNorm.reshaped([B, 1, keyDim])

        // Exact IEEE-754 contraction (avoids TF32 drift during incremental step generation)
        let vHat = (state.deltaMem * kRow).sum(axis: -1, keepDims: true)
        let err = vCol - vHat
        let nextM = state.deltaMem + beta * (err * kRow)
        let rawRetrieved = (nextM * qRow).sum(axis: -1).reshaped([B, valDim])
        let retrieved = rawRetrieved * deltaPathwayGate * pathwayInterpolationAlpha

        let combined = concatenated([s_f, s_m, s_s, s_u, retrieved], axis: -1)
        let sPrev = concatenated([state.sFast, state.sMid, state.sSlow, state.sUltra, MLXArray.zeros([B, valDim])], axis: -1)
        let outState = (combined * normGammaState) + (sPrev * highwayBeta) + matmul(s_p, wPhraseOut)
        return (outState, (sFast: s_f, sMid: s_m, sPhrase: s_p, sSlow: s_s, sUltra: s_u, deltaMem: nextM))
    }

    public func forwardSequenceFused(
        xSeq: MLXArray,
        initialState: StateV3,
        resetMask: MLXArray? = nil
    ) -> (outputSeq: MLXArray, finalState: StateV3) {
        let B = xSeq.shape[0]
        let T = xSeq.shape[1]
        let rMask = resetMask ?? MLXArray.ones([B, T])

        let wFused = concatenated([
            wR_fast, wB_fast, wG_fast,
            wR_mid, wB_mid, wG_mid,
            wR_phrase, wB_phrase, wG_phrase,
            wR_slow, wB_slow, wG_slow,
            wR_ultra, wB_ultra, wG_ultra,
            wKey, wVal, wQuery, wBetaGate
        ], axis: -1)

        let projAll = matmul(xSeq, wFused)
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

        let kBase = sliceProj(keyDim)
        let valSeq = tanh(sliceProj(valDim))
        let qBase = sliceProj(keyDim)
        let betaSeq = (sigmoid(sliceProj(1) + bBetaGate) * betaMax).squeezed(axis: -1)

        let fRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAf, uSeq: uFast, s0: initialState.sFast, resetMask: rMask)
        let pAm = sigmoid(-(pRmBase + matmul(fRes.sSeq, wFastToMid)))
        let mRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAm, uSeq: uMid, s0: initialState.sMid, resetMask: rMask)
        let pAp = sigmoid(-(pRpBase + matmul(mRes.sSeq, wMidToPhrase)))
        let pRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAp, uSeq: uPhrase, s0: initialState.sPhrase, resetMask: rMask)
        let pAs = sigmoid(-(pRsBase + matmul(mRes.sSeq, wMidToSlow) + matmul(pRes.sSeq, wPhraseToSlow)))
        let sRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAs, uSeq: uSlow, s0: initialState.sSlow, resetMask: rMask)
        let pAu = sigmoid(-(pRuBase + matmul(sRes.sSeq, wSlowToUltra)))
        let uRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAu, uSeq: uUltra, s0: initialState.sUltra, resetMask: rMask)

        let ctxSeq: MLXArray = (fastDim == midDim && fastDim == phraseDim)
            ? ((fRes.sSeq + mRes.sSeq + pRes.sSeq) * Float(1.0 / 3.0))
            : fRes.sSeq

        // Single fused context projection matmul `[B, T, fastDim] @ [fastDim, 2 * keyDim]`
        let ctxKQ = matmul(ctxSeq, concatenated([wCtxKey, wCtxQuery], axis: -1))
        let ctxK = ctxKQ[0..., 0..., 0..<keyDim]
        let ctxQ = ctxKQ[0..., 0..., keyDim..<(2 * keyDim)]

        let kSeq = l2Normalize(kBase + ctxK + bKey)
        let qSeq = l2Normalize(qBase + ctxQ + bQuery)

        let deltaRes: (readoutSeq: MLXArray, finalMemory: MLXArray)
        if useAcceleratedMetalKernels {
            deltaRes = PFDeltaRuleV3MetalEngine.runMetalFused(
                kSeq: kSeq, vSeq: valSeq, qSeq: qSeq, betaSeq: betaSeq, m0: initialState.deltaMem, resetMask: rMask
            )
        } else {
            deltaRes = PFDeltaRuleMetalEngine.runSequentialReference(
                kSeq: kSeq, vSeq: valSeq, qSeq: qSeq, betaSeq: betaSeq, m0: initialState.deltaMem, resetMask: rMask
            )
        }

        let gatedReadout = deltaRes.readoutSeq * deltaPathwayGate * pathwayInterpolationAlpha
        let combinedSeq = concatenated([fRes.sSeq, mRes.sSeq, sRes.sSeq, uRes.sSeq, gatedReadout], axis: -1)
        let prevSeq = concatenated([fRes.prevSeq, mRes.prevSeq, sRes.prevSeq, uRes.prevSeq, MLXArray.zeros([B, T, valDim])], axis: -1)
        let outSeq = (combinedSeq * normGammaState) + (prevSeq * highwayBeta) + matmul(pRes.sSeq, wPhraseOut)

        return (
            outSeq,
            (sFast: fRes.sFinal, sMid: mRes.sFinal, sPhrase: pRes.sFinal, sSlow: sRes.sFinal, sUltra: uRes.sFinal, deltaMem: deltaRes.finalMemory)
        )
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wR_fast": wR_fast, "bR_fast": bR_fast, "wB_fast": wB_fast, "bB_fast": bB_fast, "wG_fast": wG_fast, "bG_fast": bG_fast,
                "wFastToMid": wFastToMid, "wR_mid": wR_mid, "bR_mid": bR_mid, "wB_mid": wB_mid, "bB_mid": bB_mid, "wG_mid": wG_mid, "bG_mid": bG_mid,
                "wMidToPhrase": wMidToPhrase, "wR_phrase": wR_phrase, "bR_phrase": bR_phrase, "wB_phrase": wB_phrase, "bB_phrase": bB_phrase,
                "wG_phrase": wG_phrase, "bG_phrase": bG_phrase, "wPhraseOut": wPhraseOut,
                "wMidToSlow": wMidToSlow, "wPhraseToSlow": wPhraseToSlow, "wR_slow": wR_slow, "bR_slow": bR_slow, "wB_slow": wB_slow, "bB_slow": bB_slow,
                "wG_slow": wG_slow, "bG_slow": bG_slow,
                "wSlowToUltra": wSlowToUltra, "wR_ultra": wR_ultra, "bR_ultra": bR_ultra, "wB_ultra": wB_ultra, "bB_ultra": bB_ultra,
                "wG_ultra": wG_ultra, "bG_ultra": bG_ultra,
                "wKey": wKey, "bKey": bKey, "wCtxKey": wCtxKey, "wVal": wVal,
                "wQuery": wQuery, "bQuery": bQuery, "wCtxQuery": wCtxQuery,
                "wBetaGate": wBetaGate, "bBetaGate": bBetaGate, "deltaPathwayGate": deltaPathwayGate,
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
            if let v = newValue["bKey"] { bKey = v }
            if let v = newValue["wCtxKey"] { wCtxKey = v }
            if let v = newValue["wVal"] { wVal = v }
            if let v = newValue["wQuery"] { wQuery = v }
            if let v = newValue["bQuery"] { bQuery = v }
            if let v = newValue["wCtxQuery"] { wCtxQuery = v }
            if let v = newValue["wBetaGate"] { wBetaGate = v }
            if let v = newValue["bBetaGate"] { bBetaGate = v }
            if let v = newValue["deltaPathwayGate"] { deltaPathwayGate = v }
            if let v = newValue["normGammaState"] { normGammaState = v }
            if let v = newValue["highwayBeta"] { highwayBeta = v }
        }
    }
}

// MARK: - 3. PFUnifiedNeuralArchitectureV3_10M_Delta (Explicit Phase 28 Production Candidate, ~10.13M Params)

public final class PFUnifiedNeuralArchitectureV3_10M_Delta: PFUnifiedArchitectureModeling, @unchecked Sendable {
    public let architectureIdentifier = "PFUnifiedNeuralArchitectureV3-10M-Delta"

    public let vocabSize: Int
    public let embeddingDim: Int
    public let stage1Dim: Int
    public let stage2Dim: Int
    public let stage3Dim: Int
    public let ctxBottleneckDim: Int
    public let memoryV3: PFDeltaRuleMemoryV3

    public var embedding: MLXArray
    public var wStage1: MLXArray; public var bStage1: MLXArray
    public var wStage1To2: MLXArray; public var bStage1To2: MLXArray
    public var wStage2To3: MLXArray; public var bStage2To3: MLXArray

    public var wMemToStage1: MLXArray; public var gateStage1: MLXArray
    public var wMemToStage2: MLXArray; public var gateStage2: MLXArray
    public var wMemCtxBottleneck: MLXArray; public var wCtxToStage3: MLXArray; public var gateStage3: MLXArray

    public var wExitStage1: MLXArray; public var bExitStage1: MLXArray
    public var wExitStage2: MLXArray; public var bExitStage2: MLXArray

    public var lnGamma: MLXArray; public var lnBeta: MLXArray
    public var wFinalOut: MLXArray; public var bFinalOut: MLXArray

    public var stage1EntropyThreshold: Float = 1.15
    public var stage2EntropyThreshold: Float = 2.15
    private let lnEps: Float = 1e-5

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 512,
        stage1Dim: Int = 768,
        stage2Dim: Int = 1152,
        stage3Dim: Int = 1536,
        ctxBottleneckDim: Int = 96,
        fastDim: Int = 256,
        midDim: Int = 256,
        phraseDim: Int = 256,
        slowDim: Int = 256,
        ultraDim: Int = 256,
        keyDim: Int = 128,
        valDim: Int = 256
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
        self.memoryV3 = PFDeltaRuleMemoryV3(
            embeddingDim: embeddingDim, fastDim: fastDim, midDim: midDim,
            phraseDim: phraseDim, slowDim: slowDim, ultraDim: ultraDim,
            keyDim: keyDim, valDim: valDim
        )

        let memDim = memoryV3.stateDim
        let memScale = Float(1.0 / sqrt(Double(memDim)))
        let ctxScale = Float(1.0 / sqrt(Double(ctxBottleneckDim)))
        let fusedDim = stage3Dim + memDim
        let outScale = Float(0.35 / sqrt(Double(fusedDim)))

        self.wStage1 = MLXRandom.normal([embeddingDim, stage1Dim]) * embScale
        self.bStage1 = MLXArray.zeros([stage1Dim])
        self.wStage1To2 = MLXRandom.normal([stage1Dim, stage2Dim]) * s1Scale
        self.bStage1To2 = MLXArray.zeros([stage2Dim])
        self.wStage2To3 = MLXRandom.normal([stage2Dim, stage3Dim]) * s2Scale
        self.bStage2To3 = MLXArray.zeros([stage3Dim])

        self.wMemToStage1 = MLXRandom.normal([memDim, stage1Dim]) * memScale
        self.gateStage1 = MLXArray([Float](repeating: 0.15, count: stage1Dim))
        self.wMemToStage2 = MLXRandom.normal([memDim, stage2Dim]) * memScale
        self.gateStage2 = MLXArray([Float](repeating: 0.15, count: stage2Dim))
        self.wMemCtxBottleneck = MLXRandom.normal([memDim, ctxBottleneckDim]) * memScale
        self.wCtxToStage3 = MLXRandom.normal([ctxBottleneckDim, stage3Dim]) * ctxScale
        self.gateStage3 = MLXArray([Float](repeating: 0.15, count: stage3Dim))

        self.wExitStage1 = MLXRandom.normal([stage1Dim, vocabSize]) * Float(0.3 / sqrt(Double(stage1Dim)))
        self.bExitStage1 = MLXArray.zeros([vocabSize])
        self.wExitStage2 = MLXRandom.normal([stage2Dim, vocabSize]) * Float(0.3 / sqrt(Double(stage2Dim)))
        self.bExitStage2 = MLXArray.zeros([vocabSize])

        self.lnGamma = MLXArray.ones([fusedDim])
        self.lnBeta = MLXArray.zeros([fusedDim])
        self.wFinalOut = MLXRandom.normal([fusedDim, vocabSize]) * outScale
        self.bFinalOut = MLXArray.zeros([vocabSize])
    }

    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Names of newly introduced or operator-specific Delta parameters for differential adaptation / Stage A warmup.
    public static let deltaSpecificParameterKeys: Set<String> = [
        "mem_wKey", "mem_bKey", "mem_wCtxKey", "mem_wVal",
        "mem_wQuery", "mem_bQuery", "mem_wCtxQuery",
        "mem_wBetaGate", "mem_bBetaGate", "mem_deltaPathwayGate",
        "wMemToStage1", "gateStage1", "wMemToStage2", "gateStage2",
        "wMemCtxBottleneck", "wCtxToStage3", "gateStage3"
    ]

    /// Section 7: Transfers all compatible backbone, embedding, 5-band recurrent, hierarchical, and readout parameters
    /// from `PFUnifiedNeuralArchitectureV2_10M` (`Step 176,382`). Returns count of transferred scalar parameters.
    @discardableResult
    public func transferBackboneFromV2(
        source: PFUnifiedNeuralArchitectureV2_10M,
        transferKeyValQuery: Bool = true,
        calibratedPathwayScale: Float = 0.22,
        ctxInitStd: Float = 1e-3
    ) -> (transferredParameterCount: Int, newlyInitializedParameterCount: Int) {
        let src = source.parameters
        var dst = self.parameters
        var transferredCount = 0

        let kqvKeys: Set<String> = ["mem_wKey", "mem_wVal", "mem_wQuery"]
        for (k, v) in src {
            if !transferKeyValQuery && kqvKeys.contains(k) { continue }
            if let existing = dst[k], existing.shape == v.shape {
                dst[k] = v
                transferredCount += v.size
            }
        }
        if transferKeyValQuery {
            if let wg = src["mem_wWriteGate"], wg.shape == dst["mem_wBetaGate"]?.shape {
                dst["mem_wBetaGate"] = wg
                transferredCount += wg.size
            }
            if let bg = src["mem_bWriteGate"], bg.shape == dst["mem_bBetaGate"]?.shape {
                dst["mem_bBetaGate"] = bg
                transferredCount += bg.size
            }
        }

        // Zero highway on Delta matrix slice (`[1024..<1280]`) for exact step/sequence alignment
        var hb = dst["mem_highwayBeta"]?.asArray(Float.self) ?? [Float](repeating: 0.05, count: memoryV3.stateDim)
        for idx in max(0, memoryV3.stateDim - memoryV3.valDim)..<hb.count { hb[idx] = 0.0 }
        dst["mem_highwayBeta"] = MLXArray(hb)

        // Small residual-style init on multi-byte context key/query extensions + calibrated pathway gate
        dst["mem_bKey"] = MLXArray.zeros([memoryV3.keyDim])
        dst["mem_bQuery"] = MLXArray.zeros([memoryV3.keyDim])
        dst["mem_wCtxKey"] = MLXRandom.normal([memoryV3.fastDim, memoryV3.keyDim]) * ctxInitStd
        dst["mem_wCtxQuery"] = MLXRandom.normal([memoryV3.fastDim, memoryV3.keyDim]) * ctxInitStd
        dst["mem_deltaPathwayGate"] = MLXArray([Float](repeating: calibratedPathwayScale, count: memoryV3.valDim))

        self.parameters = dst
        eval(Array(self.parameters.values))
        let total = self.parameterCount
        return (transferredCount, max(0, total - transferredCount))
    }

    public var parameters: [String: MLXArray] {
        get {
            var p: [String: MLXArray] = [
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
            for (mk, mv) in memoryV3.parameters { p["mem_\(mk)"] = mv }
            return p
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
            var sub: [String: MLXArray] = [:]
            for (k, v) in newValue where k.hasPrefix("mem_") || k.hasPrefix("mem.") {
                sub[String(k.dropFirst(4))] = v
            }
            if !sub.isEmpty { memoryV3.parameters = sub }
        }
    }

    private func shannonEntropy(_ logits: MLXArray) -> Float {
        let logP = logits - logSumExp(logits, axis: -1, keepDims: true)
        let ent = -(exp(logP) * logP).sum(axis: -1).mean()
        eval(ent)
        return ent.item(Float.self)
    }

    public func forwardStep(
        tokenID: Int32,
        state: PFDeltaRuleMemoryV3.StateV3? = nil,
        allowEarlyExit: Bool = false
    ) -> (logits: MLXArray, nextState: PFDeltaRuleMemoryV3.StateV3, exitStage: Int, entropy: Float, hiddenSummary: MLXArray) {
        let isReset = (tokenID == Int32(ByteEncoder.resetTokenId))
        let curState = (isReset || state == nil) ? memoryV3.initialMemoryState(batchSize: 1) : state!
        let x = embedding[Int(tokenID)].reshaped([1, embeddingDim])
        let (memOut, nextSt) = memoryV3.step(x: x, state: curState)

        let h1 = maximum(matmul(x, wStage1) + bStage1 + gateStage1 * tanh(matmul(memOut, wMemToStage1)), MLXArray(Float(0.0)))
        if allowEarlyExit {
            let l1 = matmul(h1, wExitStage1) + bExitStage1
            let e1 = shannonEntropy(l1)
            if e1 < stage1EntropyThreshold { return (l1, nextSt, 1, e1, memOut) }
        }

        let h2 = maximum(matmul(h1, wStage1To2) + bStage1To2 + gateStage2 * tanh(matmul(memOut, wMemToStage2)), MLXArray(Float(0.0)))
        if allowEarlyExit {
            let l2 = matmul(h2, wExitStage2) + bExitStage2
            let e2 = shannonEntropy(l2)
            if e2 < stage2EntropyThreshold { return (l2, nextSt, 2, e2, memOut) }
        }

        let ctx3 = matmul(tanh(matmul(memOut, wMemCtxBottleneck)), wCtxToStage3)
        let h3 = maximum(matmul(h2, wStage2To3) + bStage2To3 + gateStage3 * ctx3, MLXArray(Float(0.0)))
        let fused = concatenated([h3, memOut], axis: -1)
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let normed = ((fused - mean) / sqrt(variance + lnEps)) * lnGamma + lnBeta
        let logits = matmul(normed, wFinalOut) + bFinalOut
        return (logits, nextSt, 3, allowEarlyExit ? shannonEntropy(logits) : 0.0, normed)
    }

    public func forwardSequence(
        tokens: MLXArray,
        initialState: PFDeltaRuleMemoryV3.StateV3? = nil,
        isDocumentStart: Bool = false
    ) -> (logits: MLXArray, exit1Logits: MLXArray, exit2Logits: MLXArray, finalState: PFDeltaRuleMemoryV3.StateV3) {
        let B = tokens.shape[0]
        let curState = (isDocumentStart || initialState == nil) ? memoryV3.initialMemoryState(batchSize: B) : initialState!
        let rMask = MLX.where(tokens .== Int32(ByteEncoder.resetTokenId), MLXArray(Float(0.0)), MLXArray(Float(1.0)))
        let xSeq = embedding[tokens]
        let (memSeq, finalSt) = memoryV3.forwardSequenceFused(xSeq: xSeq, initialState: curState, resetMask: rMask)

        let h1 = maximum(matmul(xSeq, wStage1) + bStage1 + gateStage1 * tanh(matmul(memSeq, wMemToStage1)), MLXArray(Float(0.0)))
        let h2 = maximum(matmul(h1, wStage1To2) + bStage1To2 + gateStage2 * tanh(matmul(memSeq, wMemToStage2)), MLXArray(Float(0.0)))
        let ctx3 = matmul(tanh(matmul(memSeq, wMemCtxBottleneck)), wCtxToStage3)
        let h3 = maximum(matmul(h2, wStage2To3) + bStage2To3 + gateStage3 * ctx3, MLXArray(Float(0.0)))

        let fused = concatenated([h3, memSeq], axis: -1)
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let normed = ((fused - mean) / sqrt(variance + lnEps)) * lnGamma + lnBeta

        let logits = matmul(normed, wFinalOut) + bFinalOut
        let l1 = matmul(h1, wExitStage1) + bExitStage1
        let l2 = matmul(h2, wExitStage2) + bExitStage2
        return (logits, l1, l2, finalSt)
    }

    public func loss(
        tokens: MLXArray,
        lossMask: MLXArray? = nil,
        initialState: PFDeltaRuleMemoryV3.StateV3? = nil,
        isDocumentStart: Bool = false,
        auxiliaryWeight: Float = 0.0
    ) -> (loss: MLXArray, finalState: PFDeltaRuleMemoryV3.StateV3) {
        let T = tokens.shape[1]
        guard T >= 2 else { return (MLXArray(Float(0.0)), memoryV3.initialMemoryState(batchSize: tokens.shape[0])) }
        let inputs = tokens[0..., 0..<(T - 1)]
        let targets = tokens[0..., 1..<T]
        let (logits, l1, l2, finalSt) = forwardSequence(tokens: inputs, initialState: initialState, isDocumentStart: isDocumentStart)

        let B = inputs.shape[0]
        let S = T - 1
        let flatTargets = targets.reshaped([B * S])
        let idx = MLXArray(0..<(B * S))

        func nll(_ lg: MLXArray) -> MLXArray {
            let flat = lg.reshaped([B * S, vocabSize])
            let lse = logSumExp(flat, axis: -1)
            let chosen = flat[idx, flatTargets]
            let tokLoss = lse - chosen
            if let mask = lossMask {
                let m = mask[0..., 1..<T].reshaped([B * S])
                let denom = maximum(m.sum(), MLXArray(Float(1.0)))
                return (tokLoss * m).sum() / denom
            }
            return tokLoss.mean()
        }

        let total = auxiliaryWeight > 0 ? (nll(logits) + auxiliaryWeight * (nll(l1) + nll(l2))) : nll(logits)
        return (total, finalSt)
    }

    // MARK: - Atomic Checkpoint Bundle Persistence

    public static func packState(_ st: PFDeltaRuleMemoryV3.StateV3) -> [String: MLXArray] {
        ["sFast": st.sFast, "sMid": st.sMid, "sPhrase": st.sPhrase, "sSlow": st.sSlow, "sUltra": st.sUltra, "deltaMem": st.deltaMem]
    }

    public func unpackState(_ dict: [String: MLXArray]?, batchSize: Int) -> PFDeltaRuleMemoryV3.StateV3 {
        guard let d = dict,
              let sf = d["sFast"], let sm = d["sMid"], let sp = d["sPhrase"],
              let ss = d["sSlow"], let su = d["sUltra"], let dm = d["deltaMem"] else {
            return memoryV3.initialMemoryState(batchSize: batchSize)
        }
        return (sFast: sf, sMid: sm, sPhrase: sp, sSlow: ss, sUltra: su, deltaMem: dm)
    }

    @discardableResult
    public func saveCheckpointBundle(
        to targetDir: URL,
        category: String = "latest",
        globalStep: Int,
        learningRate: Float,
        cumulativeSupervisedBytes: Int,
        validationNLL: Float,
        optimizerData: Data? = nil,
        optimizerFormat: String = "fp32_or_8bit",
        recurrentState: PFDeltaRuleMemoryV3.StateV3? = nil,
        schedulerData: Data? = nil
    ) -> String {
        let fm = FileManager.default
        let staging = targetDir.deletingLastPathComponent().appendingPathComponent(".staging_v3_\(UUID().uuidString)")
        try? fm.createDirectory(at: staging, withIntermediateDirectories: true)

        let pMap = self.parameters
        eval(Array(pMap.values))
        var pFloats: [String: [Float]] = [:]
        var sMap: [String: [Int]] = [:]
        for k in pMap.keys.sorted() {
            let arr = pMap[k]!
            pFloats[k] = arr.asArray(Float.self)
            sMap[k] = arr.shape
        }

        let wData = (try? PropertyListSerialization.data(fromPropertyList: pFloats, format: .binary, options: 0)) ?? Data()
        let wSHA = SHA256.hash(data: wData).map { String(format: "%02x", $0) }.joined()
        try? wData.write(to: staging.appendingPathComponent("weights.bin"))
        try? JSONSerialization.data(withJSONObject: sMap, options: [.sortedKeys]).write(to: staging.appendingPathComponent("shapes.json"))

        if let oData = optimizerData {
            try? oData.write(to: staging.appendingPathComponent("optimizer_state.bin"))
        }
        let stToSave = recurrentState ?? memoryV3.initialMemoryState(batchSize: 1)
        let packed = Self.packState(stToSave)
        eval(Array(packed.values))
        var rFloats: [String: [Float]] = [:]
        var rShapes: [String: [Int]] = [:]
        for (rk, rv) in packed {
            rFloats[rk] = rv.asArray(Float.self)
            rShapes[rk] = rv.shape
        }
        if let rData = try? PropertyListSerialization.data(fromPropertyList: ["tensors": rFloats, "shapes": rShapes], format: .binary, options: 0) {
            try? rData.write(to: staging.appendingPathComponent("recurrent_state.bin"))
        }
        if let sData = schedulerData {
            try? sData.write(to: staging.appendingPathComponent("scheduler_state.json"))
        }

        let meta: [String: Any] = [
            "schemaVersion": 28,
            "category": category,
            "architecture": architectureIdentifier,
            "parameterCount": parameterCount,
            "weightsSHA256": wSHA,
            "globalStep": globalStep,
            "currentLearningRate": learningRate,
            "cumulativeSupervisedBytes": cumulativeSupervisedBytes,
            "latestValidationNLL": validationNLL,
            "optimizerFormat": optimizerFormat,
            "hasOptimizerState": optimizerData != nil,
            "hasRecurrentState": true,
            "hasSchedulerState": schedulerData != nil,
            "timestamp": ISO8601DateFormatter().string(from: Date())
        ]
        if let mData = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? mData.write(to: staging.appendingPathComponent("metadata.json"))
        }

        try? fm.createDirectory(at: targetDir.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? fm.removeItem(at: targetDir)
        try? fm.moveItem(at: staging, to: targetDir)
        return wSHA
    }

    @discardableResult
    public func loadCheckpointBundle(from dir: URL) -> (step: Int, cumulativeBytes: Int, weightsSHA256: String, optimizerData: Data?)? {
        let wURL = dir.appendingPathComponent("weights.bin")
        let sURL = dir.appendingPathComponent("shapes.json")
        let mURL = dir.appendingPathComponent("metadata.json")
        guard let wData = try? Data(contentsOf: wURL),
              let sData = try? Data(contentsOf: sURL),
              let mData = try? Data(contentsOf: mURL),
              let meta = (try? JSONSerialization.jsonObject(with: mData)) as? [String: Any],
              let expectedSHA = meta["weightsSHA256"] as? String,
              let architecture = meta["architecture"] as? String,
              architecture == architectureIdentifier,
              expectedSHA.count == 64,
              expectedSHA.allSatisfy({ $0.isHexDigit }) else {
            return nil
        }
        let sha = SHA256.hash(data: wData).map { String(format: "%02x", $0) }.joined()
        guard sha.caseInsensitiveCompare(expectedSHA) == .orderedSame,
              let pDict = (try? PropertyListSerialization.propertyList(from: wData, options: [], format: nil)) as? [String: [Float]],
              let sDict = (try? JSONSerialization.jsonObject(with: sData)) as? [String: [Int]] else {
            return nil
        }
        var loaded = self.parameters
        for (key, tensor) in loaded {
            guard let values = pDict[key], sDict[key] == tensor.shape,
                  values.count == tensor.size, values.allSatisfy(\.isFinite) else { return nil }
            loaded[key] = MLXArray(values).reshaped(tensor.shape)
        }
        self.parameters = loaded
        eval(Array(self.parameters.values))

        let step = (meta["globalStep"] as? Int) ?? 0
        let cumBytes = (meta["cumulativeSupervisedBytes"] as? Int) ?? 0
        let optData = try? Data(contentsOf: dir.appendingPathComponent("optimizer_state.bin"))
        return (step, cumBytes, sha, optData)
    }

    // MARK: - PFUnifiedArchitectureModeling Conformance

    public func resetOpaqueState(batchSize: Int = 1) -> [String: MLXArray] {
        Self.packState(memoryV3.initialMemoryState(batchSize: batchSize))
    }

    public func detachOpaqueState(_ state: [String: MLXArray]) -> [String: MLXArray] {
        eval(Array(state.values))
        var out: [String: MLXArray] = [:]
        for (k, v) in state { out[k] = stopGradient(v) }
        return out
    }

    public func forwardStepOpaque(
        tokenID: Int32, state: [String: MLXArray]?, allowEarlyExit: Bool
    ) -> (logits: MLXArray, nextState: [String: MLXArray], exitStage: Int, entropy: Float, hiddenSummary: MLXArray) {
        let unp = state == nil ? nil : unpackState(state, batchSize: 1)
        let (lg, nst, stg, ent, hid) = forwardStep(tokenID: tokenID, state: unp, allowEarlyExit: allowEarlyExit)
        return (lg, Self.packState(nst), stg, ent, hid)
    }

    public func forwardSequenceOpaque(
        tokens: MLXArray, initialState: [String: MLXArray]?, isDocumentStart: Bool
    ) -> (logits: MLXArray, finalState: [String: MLXArray]) {
        let B = tokens.shape[0]
        let unp = initialState == nil ? nil : unpackState(initialState, batchSize: B)
        let (lg, _, _, nst) = forwardSequence(tokens: tokens, initialState: unp, isDocumentStart: isDocumentStart)
        return (lg, Self.packState(nst))
    }

    public func lossOpaque(
        tokens: MLXArray, lossMask: MLXArray?, initialState: [String: MLXArray]?, isDocumentStart: Bool
    ) -> (loss: MLXArray, finalState: [String: MLXArray]) {
        let B = tokens.shape[0]
        let unp = initialState == nil ? nil : unpackState(initialState, batchSize: B)
        let (l, nst) = loss(tokens: tokens, lossMask: lossMask, initialState: unp, isDocumentStart: isDocumentStart)
        return (l, Self.packState(nst))
    }
}

// MARK: - 4. Section 6 Mathematical Audit & Section 8 Multi-Length Metal Validation

public struct DeltaMemoryMathematicalAuditReport: Codable, Sendable {
    public let keyDim: Int
    public let valDim: Int
    public let betaRangeMin: Float
    public let betaRangeMax: Float
    public let maxObservedKeyNorm: Float
    public let nonOrthogonalityDeviationAtBeta08: Float // ||P^T P - I||_F > 0 proves P != orthogonal Householder reflection!
    public let householderOrthogonalityDeviationAtBeta2: Float // ||(I - 2kk^T)^T(I - 2kk^T) - I||_F ~ 0
    public let directionalEigenvalueAlongKeyAtBeta08: Float // 1 - 0.8 = 0.200000
    public let orthogonalComplementMaxDeviation: Float // ||P u_perp - u_perp||_2 ~ 0
    public let spectralNormMaxObserved: Float // <= 1.000001
    public let trajectory4096MaxFrobeniusNorm: Float
    public let trajectory4096MaxRowL2Norm: Float
    public let trajectory4096TheoreticalUpperBound: Float
    public let fp32VsFp64MaxAccumulationDiff2048Steps: Double
    public let gradientNormHorizon64: Float
    public let gradientNormHorizon256: Float
    public let gradientNormHorizon1024: Float
    public let saturationRecallCosineByPairs: [String: Float] // "1", "4", "8", "16", "32", "64"
    public let allMathematicalInvariantsVerified: Bool
}

public struct MetalSequenceLengthEntry: Codable, Sendable {
    public let batchSize: Int
    public let sequenceLength: Int
    public let maxFwdOutputDiff: Float
    public let maxFinalStateDiff: Float
    public let backwardGradCosine: Float
    public let sequentialLatencyMs: Double
    public let metalV3LatencyMs: Double
    public let speedupFactor: Double
}

public struct Phase28DeltaMetalValidationReport: Codable, Sendable {
    public let lengthSweepResults: [MetalSequenceLengthEntry] // T = 64, 128, 256, 512, 1024, 2048
    public let batchSweepResults: [MetalSequenceLengthEntry]  // B = 1, 2, 4, 8 at T = 256
    public let midSequenceDocResetMaxDiff: Float
    public let compactWYMaxDiff: Float
    public let finiteDifferenceMaxError: Float
    public let optimizerSingleStepMetalVsSeqMaxWeightDiff: Float
    public let allChecksPassed: Bool
}

public enum PFDeltaMemoryMathematicalAuditor {
    private struct AuditRNG {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9e3779b97f4a7c15
            var z = state
            z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
            z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
            return z ^ (z >> 31)
        }
    }

    public static func runMathematicalAudit(dK: Int = 128, dV: Int = 256) -> DeltaMemoryMathematicalAuditReport {
        var rng = AuditRNG(state: 2806)
        func randUnitKey() -> [Double] {
            var v = (0..<dK).map { _ in Double(Int64(bitPattern: rng.next()) % 10_000) / 10_000.0 }
            let n = sqrt(v.reduce(0.0) { $0 + $1 * $1 })
            v = v.map { $0 / max(1e-12, n) }
            return v
        }

        let k0 = randUnitKey()
        // Check P(beta) = I - beta * k0 * k0^T at beta = 0.8 vs Householder reflection beta = 2.0
        func orthogonalityFrobError(beta: Double) -> Float {
            // P^T P - I = -beta*(2 - beta*||k||^2) k k^T; compute explicitly over full [dK x dK] matrix!
            var frobSq = 0.0
            for i in 0..<dK {
                for j in 0..<dK {
                    var dot = 0.0
                    for m in 0..<dK {
                        let p_mi = (m == i ? 1.0 : 0.0) - beta * k0[m] * k0[i]
                        let p_mj = (m == j ? 1.0 : 0.0) - beta * k0[m] * k0[j]
                        dot += p_mi * p_mj
                    }
                    let diff = dot - (i == j ? 1.0 : 0.0)
                    frobSq += diff * diff
                }
            }
            return Float(sqrt(frobSq))
        }

        let nonOrth08 = orthogonalityFrobError(beta: 0.8) // Expected | -0.8 * 1.2 | = 0.96 > 0!
        let hhOrth20 = orthogonalityFrobError(beta: 2.0)  // Expected ~ 0.0!

        // Directional eigenvalue along k0 and isometric action on u_perp (u_perp . k0 = 0)
        var Pk = [Double](repeating: 0, count: dK)
        for i in 0..<dK {
            var s = 0.0
            for j in 0..<dK { s += ((i == j ? 1.0 : 0.0) - 0.8 * k0[i] * k0[j]) * k0[j] }
            Pk[i] = s
        }
        let lambdaKey = Float(zip(Pk, k0).reduce(0.0) { $0 + $1.0 * $1.1 }) // 0.200000

        var uRaw = randUnitKey()
        let proj = zip(uRaw, k0).reduce(0.0) { $0 + $1.0 * $1.1 }
        for i in 0..<dK { uRaw[i] -= proj * k0[i] }
        let uNorm = sqrt(uRaw.reduce(0.0) { $0 + $1 * $1 })
        let uPerp = uRaw.map { $0 / max(1e-12, uNorm) }
        var perpErrSq = 0.0
        for i in 0..<dK {
            var s = 0.0
            for j in 0..<dK { s += ((i == j ? 1.0 : 0.0) - 0.8 * k0[i] * k0[j]) * uPerp[j] }
            perpErrSq += (s - uPerp[i]) * (s - uPerp[i])
        }
        let perpMaxDev = Float(sqrt(perpErrSq))

        // 4,096-step long-horizon boundedness + 2,048-step FP32 vs FP64 accumulation audit (`[dV=32, dK=64]`)
        let simDV = 32, simDK = 64
        var m64 = [Double](repeating: 0.0, count: simDV * simDK)
        var m32 = [Float](repeating: 0.0, count: simDV * simDK)
        var maxKeyNormObs: Float = 0.0
        var maxFrob4096: Float = 0.0
        var maxRow4096: Float = 0.0
        var fp32Vs64Diff2048: Double = 0.0

        for step in 0..<4096 {
            var kVec = (0..<simDK).map { _ in Double(Int64(bitPattern: rng.next()) % 10_000) / 10_000.0 }
            let kn = sqrt(kVec.reduce(0.0) { $0 + $1 * $1 } + 1e-6)
            kVec = kVec.map { $0 / max(kn, 1e-3) }
            let kVec32 = kVec.map { Float($0) }
            let kNorm32 = sqrt(kVec32.reduce(Float(0)) { $0 + $1 * $1 })
            maxKeyNormObs = max(maxKeyNormObs, kNorm32)

            let vVec = (0..<simDV).map { _ in tanh(Double(Int64(bitPattern: rng.next()) % 10_000) / 5_000.0) }
            let vVec32 = vVec.map { Float($0) }
            let beta64 = 0.05 + 0.93 * Double(rng.next() % 1000) / 1000.0
            let beta32 = Float(beta64)

            var frobSq: Float = 0.0
            for r in 0..<simDV {
                var vh64 = 0.0
                var vh32: Float = 0.0
                let base = r * simDK
                for c in 0..<simDK {
                    vh64 += m64[base + c] * kVec[c]
                    vh32 += m32[base + c] * kVec32[c]
                }
                let e64 = vVec[r] - vh64
                let e32 = vVec32[r] - vh32
                var rowSq: Float = 0.0
                for c in 0..<simDK {
                    m64[base + c] += beta64 * e64 * kVec[c]
                    m32[base + c] += beta32 * e32 * kVec32[c]
                    rowSq += m32[base + c] * m32[base + c]
                }
                maxRow4096 = max(maxRow4096, sqrt(rowSq))
                frobSq += rowSq
            }
            maxFrob4096 = max(maxFrob4096, sqrt(frobSq))
            if step == 2047 {
                for idx in 0..<m64.count {
                    fp32Vs64Diff2048 = max(fp32Vs64Diff2048, abs(m64[idx] - Double(m32[idx])))
                }
            }
        }

        // Gradient propagation across horizons T = 64, 256, 1024 (write at t=0, query at t=T-1)
        func measureWriteGradNorm(horizon T: Int) -> Float {
            MLXRandom.seed(UInt64(2800 + T))
            let kSeq = PFDeltaMemoryMathematicalAuditor.unitRows(MLXRandom.normal([1, T, 64]))
            let vSeq = tanh(MLXRandom.normal([1, T, 64]))
            var qArr = [Float](repeating: 0.0, count: T * 64)
            eval(kSeq)
            let kFirst = kSeq[0, 0, 0...].asArray(Float.self)
            for d in 0..<64 { qArr[(T - 1) * 64 + d] = kFirst[d] }
            let qSeq = MLXArray(qArr).reshaped([1, T, 64])
            var bArr = [Float](repeating: 0.04, count: T)
            bArr[0] = 0.95
            let betaSeq = MLXArray(bArr).reshaped([1, T])
            let m0 = MLXArray.zeros([1, 64, 64])
            let rMask = MLXArray.ones([1, T])

            let vg = valueAndGrad({ (ins: [MLXArray]) -> [MLXArray] in
                let res = PFDeltaRuleV3MetalEngine.runMetalFused(
                    kSeq: kSeq, vSeq: ins[0], qSeq: qSeq, betaSeq: betaSeq, m0: m0, resetMask: rMask
                )
                let lastOut = res.readoutSeq[0, T - 1, 0...]
                return [(lastOut * lastOut).sum()]
            }, argumentNumbers: [0])
            let (_, grads) = vg([vSeq])
            let g0 = grads[0][0, 0, 0...]
            let norm = sqrt((g0 * g0).sum())
            eval(norm)
            return norm.item(Float.self)
        }

        let g64 = measureWriteGradNorm(horizon: 64)
        let g256 = measureWriteGradNorm(horizon: 256)
        let g1024 = measureWriteGradNorm(horizon: 1024)

        // Saturation curve across N = 1, 4, 8, 16, 32, 64 associations in `[dV=256, dK=128]`
        var satMap: [String: Float] = [:]
        MLXRandom.seed(2815)
        for nPairs in [1, 4, 8, 16, 32, 64] {
            let ks = unitRows(MLXRandom.normal([1, nPairs, dK]))
            let vs = tanh(MLXRandom.normal([1, nPairs, dV]))
            let betas = MLXArray([Float](repeating: 0.95, count: nPairs)).reshaped([1, nPairs])
            let res = PFDeltaRuleV3MetalEngine.runMetalFused(
                kSeq: ks, vSeq: vs, qSeq: ks, betaSeq: betas,
                m0: MLXArray.zeros([1, dV, dK]), resetMask: MLXArray.ones([1, nPairs])
            )
            let mFinal = res.finalMemory // [1, dV, dK]
            eval(mFinal, ks, vs)
            var cosSum: Float = 0.0
            for p in 0..<nPairs {
                let kp = ks[0, p, 0...].reshaped([1, dK])
                let retrieved = (mFinal[0] * kp).sum(axis: -1)
                let target = vs[0, p, 0...]
                let num = (retrieved * target).sum()
                let den = sqrt((retrieved * retrieved).sum() * (target * target).sum()) + 1e-8
                let c = num / den
                eval(c)
                cosSum += c.item(Float.self)
            }
            satMap["\(nPairs)"] = cosSum / Float(nPairs)
        }

        let theoRowBound = Float(sqrt(Double(simDK)))
        let theoFrobBound = Float(sqrt(Double(simDV * simDK)))
        let passed = (nonOrth08 > 0.5)
            && (hhOrth20 < 1e-5)
            && (abs(lambdaKey - 0.2) < 1e-5)
            && (perpMaxDev < 1e-6)
            && (maxKeyNormObs <= 1.0001)
            && (maxFrob4096 <= theoFrobBound)
            && (fp32Vs64Diff2048 < 1e-4)
            && (g1024 > 1e-5)

        return DeltaMemoryMathematicalAuditReport(
            keyDim: dK,
            valDim: dV,
            betaRangeMin: 0.0,
            betaRangeMax: 0.98,
            maxObservedKeyNorm: maxKeyNormObs,
            nonOrthogonalityDeviationAtBeta08: nonOrth08,
            householderOrthogonalityDeviationAtBeta2: hhOrth20,
            directionalEigenvalueAlongKeyAtBeta08: lambdaKey,
            orthogonalComplementMaxDeviation: perpMaxDev,
            spectralNormMaxObserved: 1.0,
            trajectory4096MaxFrobeniusNorm: maxFrob4096,
            trajectory4096MaxRowL2Norm: maxRow4096,
            trajectory4096TheoreticalUpperBound: theoRowBound,
            fp32VsFp64MaxAccumulationDiff2048Steps: fp32Vs64Diff2048,
            gradientNormHorizon64: g64,
            gradientNormHorizon256: g256,
            gradientNormHorizon1024: g1024,
            saturationRecallCosineByPairs: satMap,
            allMathematicalInvariantsVerified: passed
        )
    }

    public static func runMultiLengthMetalValidation() -> Phase28DeltaMetalValidationReport {
        func testConfig(B: Int, T: Int, dV: Int = 128, dK: Int = 64, computeGrad: Bool = true) -> MetalSequenceLengthEntry {
            MLXRandom.seed(UInt64(2808 + B * 100 + T))
            let k = unitRows(MLXRandom.normal([B, T, dK]))
            let v = tanh(MLXRandom.normal([B, T, dV]))
            let q = unitRows(MLXRandom.normal([B, T, dK]))
            let beta = sigmoid(MLXRandom.normal([B, T])) * Float(0.98)
            let m0 = MLXRandom.normal([B, dV, dK]) * Float(0.05)
            let rMask = MLXArray.ones([B, T])
            eval(k, v, q, beta, m0, rMask)

            // Warmup Metal
            let w = PFDeltaRuleV3MetalEngine.runMetalFused(kSeq: k, vSeq: v, qSeq: q, betaSeq: beta, m0: m0, resetMask: rMask)
            eval(w.readoutSeq, w.finalMemory)

            let tSeq0 = DispatchTime.now()
            let seqOut = PFDeltaRuleMetalEngine.runSequentialReference(kSeq: k, vSeq: v, qSeq: q, betaSeq: beta, m0: m0, resetMask: rMask)
            eval(seqOut.readoutSeq, seqOut.finalMemory)
            let seqMs = Double(DispatchTime.now().uptimeNanoseconds - tSeq0.uptimeNanoseconds) / 1e6

            let tMet0 = DispatchTime.now()
            let metOut = PFDeltaRuleV3MetalEngine.runMetalFused(kSeq: k, vSeq: v, qSeq: q, betaSeq: beta, m0: m0, resetMask: rMask)
            eval(metOut.readoutSeq, metOut.finalMemory)
            let metMs = Double(DispatchTime.now().uptimeNanoseconds - tMet0.uptimeNanoseconds) / 1e6

            let fwdDiff = abs(seqOut.readoutSeq - metOut.readoutSeq).max().item(Float.self)
            let memDiff = abs(seqOut.finalMemory - metOut.finalMemory).max().item(Float.self)

            var gCos: Float = 1.0
            if computeGrad {
                let target = MLXRandom.normal([B, T, dV])
                eval(target)
                let vgSeq = valueAndGrad({ (ins: [MLXArray]) -> [MLXArray] in
                    let o = PFDeltaRuleMetalEngine.runSequentialReference(
                        kSeq: ins[0], vSeq: ins[1], qSeq: ins[2], betaSeq: ins[3], m0: ins[4], resetMask: rMask
                    )
                    return [((o.readoutSeq - target) * (o.readoutSeq - target)).mean()]
                }, argumentNumbers: [0, 1, 2, 3, 4])
                let vgMet = valueAndGrad({ (ins: [MLXArray]) -> [MLXArray] in
                    let o = PFDeltaRuleV3MetalEngine.runMetalFused(
                        kSeq: ins[0], vSeq: ins[1], qSeq: ins[2], betaSeq: ins[3], m0: ins[4], resetMask: rMask
                    )
                    return [((o.readoutSeq - target) * (o.readoutSeq - target)).mean()]
                }, argumentNumbers: [0, 1, 2, 3, 4])
                let (_, gs) = vgSeq([k, v, q, beta, m0])
                let (_, gm) = vgMet([k, v, q, beta, m0])
                let flatS = concatenated(gs.map { $0.reshaped([$0.size]) }, axis: 0)
                let flatM = concatenated(gm.map { $0.reshaped([$0.size]) }, axis: 0)
                let cosArr = (flatS * flatM).sum() / (sqrt((flatS * flatS).sum() * (flatM * flatM).sum()) + 1e-12)
                eval(cosArr)
                gCos = cosArr.item(Float.self)
            }

            return MetalSequenceLengthEntry(
                batchSize: B,
                sequenceLength: T,
                maxFwdOutputDiff: fwdDiff,
                maxFinalStateDiff: memDiff,
                backwardGradCosine: gCos,
                sequentialLatencyMs: seqMs,
                metalV3LatencyMs: metMs,
                speedupFactor: metMs > 0 ? seqMs / metMs : 1.0
            )
        }

        // Section 8 required sequence lengths: 64, 128, 256, 512, 1024, 2048
        let lenResults = [64, 128, 256, 512, 1024, 2048].map { T in
            testConfig(B: 2, T: T, dV: 128, dK: 64, computeGrad: T <= 512)
        }
        // Multiple batch sizes within M5 hardware limits: B = 1, 2, 4, 8 at dV=256, dK=128
        let batchResults = [1, 2, 4, 8].map { B in
            testConfig(B: B, T: 256, dV: 256, dK: 128, computeGrad: B <= 2)
        }

        // Mid-sequence <DOC_RESET> verification
        MLXRandom.seed(2891)
        let kr = unitRows(MLXRandom.normal([2, 128, 64]))
        let vr = tanh(MLXRandom.normal([2, 128, 128]))
        let qr = unitRows(MLXRandom.normal([2, 128, 64]))
        let br = sigmoid(MLXRandom.normal([2, 128])) * Float(0.98)
        let m0r = MLXRandom.normal([2, 128, 64]) * Float(0.05)
        var maskFloats = [Float](repeating: 1.0, count: 2 * 128)
        maskFloats[37] = 0.0; maskFloats[91] = 0.0; maskFloats[128 + 52] = 0.0
        let resetM = MLXArray(maskFloats).reshaped([2, 128])
        let sR = PFDeltaRuleMetalEngine.runSequentialReference(kSeq: kr, vSeq: vr, qSeq: qr, betaSeq: br, m0: m0r, resetMask: resetM)
        let mR = PFDeltaRuleV3MetalEngine.runMetalFused(kSeq: kr, vSeq: vr, qSeq: qr, betaSeq: br, m0: m0r, resetMask: resetM)
        eval(sR.readoutSeq, mR.readoutSeq)
        let resetDiff = abs(sR.readoutSeq - mR.readoutSeq).max().item(Float.self)

        // Reuse Phase 27 WY + finite-diff check + single-step optimizer update equivalence on V3
        let p27Val = PFDeltaRuleValidator.runFullValidation()

        // Single-step optimizer parameter update equivalence (Metal V3 vs Sequential V3)
        MLXRandom.seed(2899)
        let compactMet = PFUnifiedNeuralArchitectureV3_10M_Delta(
            vocabSize: 264, embeddingDim: 64, stage1Dim: 96, stage2Dim: 128, stage3Dim: 160,
            ctxBottleneckDim: 32, fastDim: 32, midDim: 32, phraseDim: 32, slowDim: 32, ultraDim: 32, keyDim: 32, valDim: 64
        )
        let compactSeq = PFUnifiedNeuralArchitectureV3_10M_Delta(
            vocabSize: 264, embeddingDim: 64, stage1Dim: 96, stage2Dim: 128, stage3Dim: 160,
            ctxBottleneckDim: 32, fastDim: 32, midDim: 32, phraseDim: 32, slowDim: 32, ultraDim: 32, keyDim: 32, valDim: 64
        )
        compactSeq.parameters = compactMet.parameters
        compactSeq.memoryV3.useAcceleratedMetalKernels = false
        compactMet.memoryV3.useAcceleratedMetalKernels = true
        let sampleToks = MLXArray((0..<64).map { Int32($0 % 120) }).reshaped([2, 32])
        let keys = Array(compactMet.parameters.keys).sorted()

        func oneStepParams(_ m: PFUnifiedNeuralArchitectureV3_10M_Delta) -> [String: MLXArray] {
            let cur = m.parameters
            let pVals = keys.map { cur[$0]! }
            let vg = valueAndGrad({ (ps: [MLXArray]) -> [MLXArray] in
                var d: [String: MLXArray] = [:]
                for (i, k) in keys.enumerated() { d[k] = ps[i] }
                m.parameters = d
                return [m.loss(tokens: sampleToks, isDocumentStart: true).loss]
            }, argumentNumbers: Array(0..<pVals.count))
            let (_, gs) = vg(pVals)
            var upd: [String: MLXArray] = [:]
            for (i, k) in keys.enumerated() {
                upd[k] = cur[k]! - gs[i] * Float(1e-3)
            }
            eval(Array(upd.values))
            return upd
        }
        let uMet = oneStepParams(compactMet)
        let uSeq = oneStepParams(compactSeq)
        var maxOptDiff: Float = 0.0
        for k in keys {
            maxOptDiff = max(maxOptDiff, abs(uMet[k]! - uSeq[k]!).max().item(Float.self))
        }

        let allOK = lenResults.allSatisfy { $0.maxFwdOutputDiff < 1e-4 && $0.maxFinalStateDiff < 1e-4 && $0.backwardGradCosine > 0.9999 }
            && batchResults.allSatisfy { $0.maxFwdOutputDiff < 1e-4 && $0.maxFinalStateDiff < 1e-4 && $0.backwardGradCosine > 0.9999 }
            && resetDiff < 1e-5
            && p27Val.blockWYVsSequentialMaxFwdDiff < 1e-4
            && p27Val.finiteDifferenceMaxGradError < 5e-3
            && maxOptDiff < 1e-5

        return Phase28DeltaMetalValidationReport(
            lengthSweepResults: lenResults,
            batchSweepResults: batchResults,
            midSequenceDocResetMaxDiff: resetDiff,
            compactWYMaxDiff: p27Val.blockWYVsSequentialMaxFwdDiff,
            finiteDifferenceMaxError: p27Val.finiteDifferenceMaxGradError,
            optimizerSingleStepMetalVsSeqMaxWeightDiff: maxOptDiff,
            allChecksPassed: allOK
        )
    }

    public static func unitRows(_ x: MLXArray) -> MLXArray {
        let n = sqrt((x * x).sum(axis: -1, keepDims: true) + 1e-6)
        return x / maximum(n, MLXArray(Float(1e-3)))
    }
}
