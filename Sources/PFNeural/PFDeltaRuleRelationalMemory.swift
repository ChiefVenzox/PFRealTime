import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

// MARK: - 1. Native Metal Kernels & Exact Differentiable CustomFunction for Delta-Rule Memory

public enum PFDeltaRuleMetalEngine {

    /// Forward Register-Resident Metal Kernel for Delta-Rule Relational Memory (`M_t in R^{B x d_v x d_k}`, `d_k <= 128`).
    /// Exact recurrence:
    ///   m_prev = rho_t * m_{t-1}
    ///   v_hat  = m_prev * k_t
    ///   e_t    = v_t - v_hat
    ///   m_t    = m_prev + beta_t * e_t * k_t^T
    ///   r_t    = m_t * q_t
    private static let deltaFwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_delta_rule_memory_fwd",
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

    /// Exact Reverse-Time Segmented Adjoint VJP Kernel (`R = 8` rows grouped per threadgroup -> zero atomic operations!).
    private static let deltaBwdKernel: MLXFast.MLXFastKernel = MLXFast.metalKernel(
        name: "pf_delta_rule_memory_bwd",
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
            threadgroup float sg_sum[8];
            threadgroup float sh_alpha;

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

                    float dk_acc = 0.0f;
                    float dq_acc = 0.0f;
                    float dbeta_acc = 0.0f;

                    for (int r = 0; r < 8; ++r) {
                        const int i = iBase + r;
                        if (i < DV) {
                            const float mp = mp_hist[r][loc];
                            const float err = e_saved[bt * DV + i];
                            const float m_new = fma(beta * err, kj, mp);
                            const float dr = d_r_seq[bt * DV + i];

                            dq_acc += dr * m_new;
                            const float g_new = fma(dr, qj, gm[r]);

                            const float part = simd_sum(g_new * kj);
                            if (lane == 0) sg_sum[sg] = part;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (j == 0) {
                                float acc = 0.0f;
                                for (int s = 0; s < numSG; ++s) acc += sg_sum[s];
                                sh_alpha = acc;
                                d_v_seq[bt * DV + i] = beta * acc;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);

                            const float alpha = sh_alpha;
                            dbeta_acc += err * alpha;
                            dk_acc += beta * (err * g_new - alpha * mp);
                            gm[r] = rmask * (g_new - beta * alpha * kj);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }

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

    nonisolated(unsafe) private static let deltaCustomFn: ([MLXArray]) -> [MLXArray] = CustomFunction {
        Forward { inputs in
            let k = contiguous(inputs[0])     // [B, T, DK]
            let v = contiguous(inputs[1])     // [B, T, DV]
            let q = contiguous(inputs[2])     // [B, T, DK]
            let beta = contiguous(inputs[3])  // [B, T]
            let m0 = contiguous(inputs[4])    // [B, DV, DK]
            let rMask = contiguous(inputs[5]) // [B, T]
            let B = k.shape[0]
            let T = k.shape[1]
            let DK = k.shape[2]
            let DV = v.shape[2]
            let numSegs = (T + 31) / 32
            let dims = MLXArray([Int32(B), Int32(T), Int32(DV), Int32(DK)])
            let out = deltaFwdKernel(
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

            let fwd = deltaFwdKernel(
                [k, v, q, beta, m0, rMask, dims],
                grid: (DK, B * DV, 1),
                threadGroup: (DK, 1, 1),
                outputShapes: [[B, T, DV], [B, T, DV], [B, numSegs, DV, DK], [B, DV, DK]],
                outputDTypes: [.float32, .float32, .float32, .float32]
            )
            let bwd = deltaBwdKernel(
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
            let dk = bwd[0].sum(axis: 1)
            let dv = bwd[1]
            let dq = bwd[2].sum(axis: 1)
            let dbeta = bwd[3].sum(axis: 1)
            let dm0 = bwd[4]
            let dReset = MLXArray.zeros(rMask.shape)
            return [dk, dv, dq, dbeta, dm0, dReset]
        }
    }

    /// Executes fused Metal Delta-Rule recurrence when `d_k <= 128` (e.g., 32, 64, 128).
    public static func runMetalFused(
        kSeq: MLXArray,     // [B, T, DK]
        vSeq: MLXArray,     // [B, T, DV]
        qSeq: MLXArray,     // [B, T, DK]
        betaSeq: MLXArray,  // [B, T]
        m0: MLXArray,       // [B, DV, DK]
        resetMask: MLXArray // [B, T]
    ) -> (readoutSeq: MLXArray, finalMemory: MLXArray) {
        let DK = kSeq.shape[2]
        if DK <= 128 && (DK % 32 == 0) {
            let outs = deltaCustomFn([kSeq, vSeq, qSeq, betaSeq, m0, resetMask])
            return (outs[0], outs[1])
        }
        return runSequentialReference(kSeq: kSeq, vSeq: vSeq, qSeq: qSeq, betaSeq: betaSeq, m0: m0, resetMask: resetMask)
    }

    /// Exact sequential MLX reference implementation for mathematical & autodiff verification:
    ///   M_t = (rho_t * M_{t-1}) + beta_t * (v_t - (rho_t * M_{t-1}) k_t) k_t^T
    ///   r_t = M_t q_t
    public static func runSequentialReference(
        kSeq: MLXArray,     // [B, T, DK]
        vSeq: MLXArray,     // [B, T, DV]
        qSeq: MLXArray,     // [B, T, DK]
        betaSeq: MLXArray,  // [B, T]
        m0: MLXArray,       // [B, DV, DK]
        resetMask: MLXArray // [B, T]
    ) -> (readoutSeq: MLXArray, finalMemory: MLXArray) {
        let B = kSeq.shape[0]
        let T = kSeq.shape[1]
        let DK = kSeq.shape[2]
        let DV = vSeq.shape[2]
        var m = m0
        var outs: [MLXArray] = []
        outs.reserveCapacity(T)

        for t in 0..<T {
            let rho = resetMask[0..., t].reshaped([B, 1, 1])
            let mPrev = m * rho
            let ktRow = kSeq[0..., t, 0...].reshaped([B, 1, DK])
            let vt = vSeq[0..., t, 0...].reshaped([B, DV, 1])
            let qtRow = qSeq[0..., t, 0...].reshaped([B, 1, DK])
            let bt = betaSeq[0..., t].reshaped([B, 1, 1])

            // Exact IEEE-754 FP32 dot products avoiding Metal TF32 10-bit mantissa rounding (~8e-4) in `matmul`
            let vHat = (mPrev * ktRow).sum(axis: -1, keepDims: true) // [B, DV, 1]
            let err = vt - vHat                                      // [B, DV, 1]
            m = mPrev + bt * (err * ktRow)                           // [B, DV, DK]
            let rt = (m * qtRow).sum(axis: -1).reshaped([B, 1, DV])
            outs.append(rt)
        }
        return (concatenated(outs, axis: 1), m)
    }

    /// Block-wise Householder/WY operator composition (`blockSize = 16`) verifying associative block algebra
    /// for segments without `<DOC_RESET>`:
    ///   prod_{s=0}^{C-1} (I - beta_s k_s k_s^T) = I - W Y^T
    public static func runBlockWYReference(
        kSeq: MLXArray,
        vSeq: MLXArray,
        qSeq: MLXArray,
        betaSeq: MLXArray,
        m0: MLXArray,
        resetMask: MLXArray,
        blockSize: Int = 16
    ) -> (readoutSeq: MLXArray, finalMemory: MLXArray) {
        let B = kSeq.shape[0]
        let T = kSeq.shape[1]
        let DK = kSeq.shape[2]
        let DV = vSeq.shape[2]
        var m = m0
        var outs: [MLXArray] = []
        let eye = MLXArray.eye(DK).reshaped([1, DK, DK])

        var t0 = 0
        while t0 < T {
            let t1 = min(T, t0 + blockSize)
            let rSlice = resetMask[0..., t0..<t1]
            eval(rSlice)
            let hasReset = rSlice.min().item(Float.self) < 0.5
            if hasReset || (t1 - t0) < 4 {
                let (subOut, nextM) = runSequentialReference(
                    kSeq: kSeq[0..., t0..<t1, 0...],
                    vSeq: vSeq[0..., t0..<t1, 0...],
                    qSeq: qSeq[0..., t0..<t1, 0...],
                    betaSeq: betaSeq[0..., t0..<t1],
                    m0: m,
                    resetMask: rSlice
                )
                outs.append(subOut)
                m = nextM
            } else {
                func matmulFP32(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
                    (a.expandedDimensions(axis: -1) * b.expandedDimensions(axis: -3)).sum(axis: -2)
                }
                var aOp = broadcast(eye, to: [B, DK, DK])
                var uAdd = MLXArray.zeros([B, DV, DK])
                for t in t0..<t1 {
                    let kt = kSeq[0..., t, 0...].reshaped([B, DK, 1])
                    let ktT = kt.transposed(0, 2, 1) // [B, 1, DK]
                    let vt = vSeq[0..., t, 0...].reshaped([B, DV, 1])
                    let qt = qSeq[0..., t, 0...].reshaped([B, DK, 1])
                    let bt = betaSeq[0..., t].reshaped([B, 1, 1])

                    let stepOp = eye - bt * (kt * ktT)
                    aOp = matmulFP32(aOp, stepOp)
                    uAdd = matmulFP32(uAdd, stepOp) + bt * (vt * ktT)
                    let mStep = matmulFP32(m, aOp) + uAdd
                    outs.append(matmulFP32(mStep, qt).reshaped([B, 1, DV]))
                }
                m = matmulFP32(m, aOp) + uAdd
            }
            t0 = t1
        }
        return (concatenated(outs, axis: 1), m)
    }
}

// MARK: - 2. Context-Conditioned Delta-Rule Relational Memory Module

/// Experimental Phase 27 Relational Memory replacing single-byte broadcast-erasure associative memory
/// with multi-byte context-conditioned L2-normalized Delta-Rule updates:
///   M_new = M_prev (I - beta_t k_t k_t^T) + beta_t v_t k_t^T,  M in R^{d_v x d_k}.
public final class PFDeltaRuleRelationalMemory: @unchecked Sendable {
    public let embeddingDim: Int
    public let fastDim: Int
    public let midDim: Int
    public let phraseDim: Int
    public let slowDim: Int
    public let ultraDim: Int
    public let keyDim: Int
    public let valDim: Int
    public var betaMax: Float = 0.98
    public var useAcceleratedMetalKernels: Bool = true

    public var stateDim: Int { fastDim + midDim + slowDim + ultraDim + valDim }

    // 5 Multi-Timescale Recurrent Bands (identical structure to PFAdaptiveMemoryV6)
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

    // Multi-Byte Context-Conditioned Delta-Rule Relational Memory M_t in R^{valDim x keyDim}
    public var wKey: MLXArray       // [embeddingDim, keyDim]
    public var wCtxKey: MLXArray    // [fastDim, keyDim] — injects multi-byte (sFast + sMid + sPhrase) into key!
    public var wVal: MLXArray       // [embeddingDim, valDim]
    public var wQuery: MLXArray     // [embeddingDim, keyDim]
    public var wCtxQuery: MLXArray  // [fastDim, keyDim] — injects multi-byte context into query!
    public var wBetaGate: MLXArray  // [embeddingDim, 1]
    public var bBetaGate: MLXArray  // [1]

    public var normGammaState: MLXArray
    public var highwayBeta: MLXArray
    private let eps: Float = 1e-5

    public typealias DeltaState = (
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
        self.wG_slow = MLXArray([Float](repeating: 0.0, count: embeddingDim * slowDim)).reshaped([embeddingDim, slowDim]) + MLXRandom.normal([embeddingDim, slowDim]) * embScale
        self.bG_slow = MLXArray.zeros([slowDim])

        self.wSlowToUltra = MLXRandom.normal([slowDim, ultraDim]) * sScale * 0.05
        self.wR_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bR_ultra = MLXArray([Float](repeating: -8.366, count: ultraDim))
        self.wB_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bB_ultra = MLXArray.zeros([ultraDim])
        self.wG_ultra = MLXRandom.normal([embeddingDim, ultraDim]) * embScale
        self.bG_ultra = MLXArray.zeros([ultraDim])

        self.wKey = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.wCtxKey = MLXRandom.normal([fastDim, keyDim]) * fScale * 0.35
        self.wVal = MLXRandom.normal([embeddingDim, valDim]) * embScale
        self.wQuery = MLXRandom.normal([embeddingDim, keyDim]) * embScale
        self.wCtxQuery = MLXRandom.normal([fastDim, keyDim]) * fScale * 0.35
        self.wBetaGate = MLXRandom.normal([embeddingDim, 1]) * embScale
        self.bBetaGate = MLXArray([Float(-0.4)])

        self.normGammaState = MLXArray.ones([totalDim])
        self.highwayBeta = MLXArray([Float](repeating: 0.05, count: totalDim))
    }

    public func initialMemoryState(batchSize: Int = 1) -> DeltaState {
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

    public func step(x: MLXArray, state: DeltaState) -> (output: MLXArray, nextState: DeltaState) {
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

        // Multi-byte context summary c_t = (s_f + s_m + s_p) / 3 when dimensions match, else s_f
        let ctxSummary: MLXArray
        if fastDim == midDim && fastDim == phraseDim {
            ctxSummary = (s_f + s_m + s_p) * Float(1.0 / 3.0)
        } else {
            ctxSummary = s_f
        }

        let kNorm = l2Normalize(matmul(x, wKey) + matmul(ctxSummary, wCtxKey))
        let qNorm = l2Normalize(matmul(x, wQuery) + matmul(ctxSummary, wCtxQuery))
        let val = tanh(matmul(x, wVal))
        let beta = (sigmoid(matmul(x, wBetaGate) + bBetaGate) * betaMax).reshaped([B, 1, 1])

        let kRow = kNorm.reshaped([B, 1, keyDim])
        let vCol = val.reshaped([B, valDim, 1])
        let qRow = qNorm.reshaped([B, 1, keyDim])

        let vHat = (state.deltaMem * kRow).sum(axis: -1, keepDims: true)
        let err = vCol - vHat
        let nextM = state.deltaMem + beta * (err * kRow)
        let retrieved = (nextM * qRow).sum(axis: -1).reshaped([B, valDim])

        let combined = concatenated([s_f, s_m, s_s, s_u, retrieved], axis: -1)
        let sPrev = concatenated([state.sFast, state.sMid, state.sSlow, state.sUltra, state.deltaMem.mean(axis: 2)], axis: -1)
        let outState = (combined * normGammaState) + (sPrev * highwayBeta) + matmul(s_p, wPhraseOut)
        return (outState, (sFast: s_f, sMid: s_m, sPhrase: s_p, sSlow: s_s, sUltra: s_u, deltaMem: nextM))
    }

    public func forwardSequenceFused(
        xSeq: MLXArray,
        initialState: DeltaState,
        resetMask: MLXArray? = nil
    ) -> (outputSeq: MLXArray, finalState: DeltaState) {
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
        let betaSeq = (sigmoid(sliceProj(1) + bBetaGate) * betaMax).squeezed(axis: -1) // [B, T]

        let fRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAf, uSeq: uFast, s0: initialState.sFast, resetMask: rMask)
        let pAm = sigmoid(-(pRmBase + matmul(fRes.sSeq, wFastToMid)))
        let mRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAm, uSeq: uMid, s0: initialState.sMid, resetMask: rMask)
        let pAp = sigmoid(-(pRpBase + matmul(mRes.sSeq, wMidToPhrase)))
        let pRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAp, uSeq: uPhrase, s0: initialState.sPhrase, resetMask: rMask)
        let pAs = sigmoid(-(pRsBase + matmul(mRes.sSeq, wMidToSlow) + matmul(pRes.sSeq, wPhraseToSlow)))
        let sRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAs, uSeq: uSlow, s0: initialState.sSlow, resetMask: rMask)
        let pAu = sigmoid(-(pRuBase + matmul(sRes.sSeq, wSlowToUltra)))
        let uRes = PFMetalAssociativeScan.scanRMSBandExact(aSeq: pAu, uSeq: uUltra, s0: initialState.sUltra, resetMask: rMask)

        let ctxSeq: MLXArray
        if fastDim == midDim && fastDim == phraseDim {
            ctxSeq = (fRes.sSeq + mRes.sSeq + pRes.sSeq) * Float(1.0 / 3.0)
        } else {
            ctxSeq = fRes.sSeq
        }

        let kSeq = l2Normalize(kBase + matmul(ctxSeq, wCtxKey))
        let qSeq = l2Normalize(qBase + matmul(ctxSeq, wCtxQuery))

        let deltaRes: (readoutSeq: MLXArray, finalMemory: MLXArray)
        if useAcceleratedMetalKernels {
            deltaRes = PFDeltaRuleMetalEngine.runMetalFused(
                kSeq: kSeq, vSeq: valSeq, qSeq: qSeq, betaSeq: betaSeq, m0: initialState.deltaMem, resetMask: rMask
            )
        } else {
            deltaRes = PFDeltaRuleMetalEngine.runSequentialReference(
                kSeq: kSeq, vSeq: valSeq, qSeq: qSeq, betaSeq: betaSeq, m0: initialState.deltaMem, resetMask: rMask
            )
        }

        let mMeanInit = initialState.deltaMem.mean(axis: 2).reshaped([B, 1, valDim])
        let prevDeltaMean: MLXArray
        if T > 1 {
            let zeroSlice = mMeanInit * rMask[0..., 0..<1].reshaped([B, 1, 1])
            let lagged = deltaRes.readoutSeq[0..., 0..<(T - 1), 0...] * rMask[0..., 1..<T].reshaped([B, T - 1, 1])
            prevDeltaMean = concatenated([zeroSlice, lagged], axis: 1)
        } else {
            prevDeltaMean = mMeanInit * rMask.reshaped([B, 1, 1])
        }

        let combinedSeq = concatenated([fRes.sSeq, mRes.sSeq, sRes.sSeq, uRes.sSeq, deltaRes.readoutSeq], axis: -1)
        let prevSeq = concatenated([fRes.prevSeq, mRes.prevSeq, sRes.prevSeq, uRes.prevSeq, prevDeltaMean], axis: -1)
        let outSeq = (combinedSeq * normGammaState) + (prevSeq * highwayBeta) + matmul(pRes.sSeq, wPhraseOut)
        return (outSeq, (sFast: fRes.sFinal, sMid: mRes.sFinal, sPhrase: pRes.sFinal, sSlow: sRes.sFinal, sUltra: uRes.sFinal, deltaMem: deltaRes.finalMemory))
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wR_fast": wR_fast, "bR_fast": bR_fast, "wB_fast": wB_fast, "bB_fast": bB_fast, "wG_fast": wG_fast, "bG_fast": bG_fast,
                "wFastToMid": wFastToMid, "wR_mid": wR_mid, "bR_mid": bR_mid, "wB_mid": wB_mid, "bB_mid": bB_mid, "wG_mid": wG_mid, "bG_mid": bG_mid,
                "wMidToPhrase": wMidToPhrase, "wR_phrase": wR_phrase, "bR_phrase": bR_phrase, "wB_phrase": wB_phrase, "bB_phrase": bB_phrase, "wG_phrase": wG_phrase, "bG_phrase": bG_phrase, "wPhraseOut": wPhraseOut,
                "wMidToSlow": wMidToSlow, "wPhraseToSlow": wPhraseToSlow, "wR_slow": wR_slow, "bR_slow": bR_slow, "wB_slow": wB_slow, "bB_slow": bB_slow, "wG_slow": wG_slow, "bG_slow": bG_slow,
                "wSlowToUltra": wSlowToUltra, "wR_ultra": wR_ultra, "bR_ultra": bR_ultra, "wB_ultra": wB_ultra, "bB_ultra": bB_ultra, "wG_ultra": wG_ultra, "bG_ultra": bG_ultra,
                "wKey": wKey, "wCtxKey": wCtxKey, "wVal": wVal, "wQuery": wQuery, "wCtxQuery": wCtxQuery,
                "wBetaGate": wBetaGate, "bBetaGate": bBetaGate,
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
            if let v = newValue["wCtxKey"] { wCtxKey = v }
            if let v = newValue["wVal"] { wVal = v }
            if let v = newValue["wQuery"] { wQuery = v }
            if let v = newValue["wCtxQuery"] { wCtxQuery = v }
            if let v = newValue["wBetaGate"] { wBetaGate = v }
            if let v = newValue["bBetaGate"] { bBetaGate = v }
            if let v = newValue["normGammaState"] { normGammaState = v }
            if let v = newValue["highwayBeta"] { highwayBeta = v }
        }
    }
}

// MARK: - 3. Isolated Experimental 10M Architecture (`PFUnifiedNeuralArchitectureV2_DeltaExperimental`)

/// Matched-parameter (`10,130,201` params vs `10,130,329`) experimental architecture isolating
/// context-conditioned Delta-Rule Relational Memory without altering the production `PFUnifiedNeuralArchitectureV2-10M`!
public final class PFUnifiedNeuralArchitectureV2_DeltaExperimental: PFUnifiedArchitectureModeling, @unchecked Sendable {
    public let architectureIdentifier: String = "PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental"
    public let vocabSize: Int
    public let embeddingDim: Int
    public let stage1Dim: Int
    public let stage2Dim: Int
    public let stage3Dim: Int
    public let ctxBottleneckDim: Int

    public var embedding: MLXArray
    public var deltaMemory: PFDeltaRuleRelationalMemory

    public var wStage1: MLXArray; public var bStage1: MLXArray
    public var wStage1To2: MLXArray; public var bStage1To2: MLXArray
    public var wStage2To3: MLXArray; public var bStage2To3: MLXArray

    public var wMemToStage1: MLXArray; public var gateStage1: MLXArray
    public var wMemToStage2: MLXArray; public var gateStage2: MLXArray
    public var wMemCtxBottleneck: MLXArray
    public var wCtxToStage3: MLXArray
    public var gateStage3: MLXArray

    public var wExitStage1: MLXArray; public var bExitStage1: MLXArray
    public var wExitStage2: MLXArray; public var bExitStage2: MLXArray

    public var lnGamma: MLXArray; public var lnBeta: MLXArray
    public var wFinalOut: MLXArray; public var bFinalOut: MLXArray
    private let eps: Float = 1e-5

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 512,
        stage1Dim: Int = 768,
        stage2Dim: Int = 1152,
        stage3Dim: Int = 1536,
        ctxBottleneckDim: Int = 96,
        fastDim: Int = 256,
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
        self.deltaMemory = PFDeltaRuleRelationalMemory(
            embeddingDim: embeddingDim,
            fastDim: fastDim, midDim: fastDim, phraseDim: fastDim, slowDim: fastDim, ultraDim: fastDim,
            keyDim: keyDim, valDim: valDim
        )
        // Zero highway on matrix slice for exact step/sequence identity
        var hb = [Float](repeating: 0.05, count: deltaMemory.stateDim)
        for idx in (deltaMemory.stateDim - valDim)..<deltaMemory.stateDim { hb[idx] = 0.0 }
        self.deltaMemory.highwayBeta = MLXArray(hb)

        let memDim = deltaMemory.stateDim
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

    /// Warm-transfers all shared backbone & 5-band parameters from a trained `PFUnifiedNeuralArchitectureV2_10M`
    /// while initializing the new `PFDeltaRuleRelationalMemory` projections (`wVal` transposed/copied cleanly).
    public func copyCompatibleBackbone(from source: PFUnifiedNeuralArchitectureV2_10M) {
        let src = source.parameters
        var dst = self.parameters
        for (k, v) in src {
            if let existing = dst[k], existing.shape == v.shape {
                dst[k] = v
            }
        }
        // Keep zero highway on matrix slice for exact step/fused alignment
        var hb = dst["mem.highwayBeta"]?.asArray(Float.self) ?? [Float](repeating: 0.05, count: deltaMemory.stateDim)
        for idx in max(0, deltaMemory.stateDim - deltaMemory.valDim)..<hb.count { hb[idx] = 0.0 }
        dst["mem.highwayBeta"] = MLXArray(hb)
        self.parameters = dst
    }

    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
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
            for (mk, mv) in deltaMemory.parameters { p["mem.\(mk)"] = mv }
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
            for (k, v) in newValue where k.hasPrefix("mem.") {
                sub[String(k.dropFirst(4))] = v
            }
            if !sub.isEmpty { deltaMemory.parameters = sub }
        }
    }

    public func forwardStep(
        tokenID: Int32,
        state: PFDeltaRuleRelationalMemory.DeltaState? = nil
    ) -> (logits: MLXArray, nextState: PFDeltaRuleRelationalMemory.DeltaState, hiddenSummary: MLXArray) {
        let isReset = (tokenID == Int32(ByteEncoder.resetTokenId))
        let curState = (isReset || state == nil) ? deltaMemory.initialMemoryState(batchSize: 1) : state!
        let x = embedding[MLXArray([tokenID])] // [1, E]
        let (memOut, nextMem) = deltaMemory.step(x: x, state: curState)

        let ctx1 = tanh(matmul(memOut, wMemToStage1)) * gateStage1
        let h1 = maximum(matmul(x, wStage1) + bStage1 + ctx1, MLXArray(Float(0.0)))
        let ctx2 = tanh(matmul(memOut, wMemToStage2)) * gateStage2
        let h2 = maximum(matmul(h1, wStage1To2) + bStage1To2 + ctx2, MLXArray(Float(0.0)))
        let ctxLatent = tanh(matmul(memOut, wMemCtxBottleneck))
        let ctx3 = matmul(ctxLatent, wCtxToStage3) * gateStage3
        let h3 = maximum(matmul(h2, wStage2To3) + bStage2To3 + ctx3, MLXArray(Float(0.0)))

        let fused = concatenated([h3, memOut], axis: -1)
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let norm = ((fused - mean) / sqrt(variance + eps)) * lnGamma + lnBeta
        let logits = matmul(norm, wFinalOut) + bFinalOut
        return (logits, nextMem, norm)
    }

    public func forwardSequence(
        tokens: MLXArray,
        initialState: PFDeltaRuleRelationalMemory.DeltaState? = nil,
        isDocumentStart: Bool = false
    ) -> (logits: MLXArray, finalState: PFDeltaRuleRelationalMemory.DeltaState) {
        let B = tokens.shape[0]
        let startState = (isDocumentStart || initialState == nil) ? deltaMemory.initialMemoryState(batchSize: B) : initialState!
        let resetMask = (tokens .!= MLXArray(Int32(ByteEncoder.resetTokenId))).asType(.float32)
        let xSeq = embedding[tokens]
        let (memSeq, finalMem) = deltaMemory.forwardSequenceFused(xSeq: xSeq, initialState: startState, resetMask: resetMask)

        let ctx1 = tanh(matmul(memSeq, wMemToStage1)) * gateStage1
        let h1 = maximum(matmul(xSeq, wStage1) + bStage1 + ctx1, MLXArray(Float(0.0)))
        let ctx2 = tanh(matmul(memSeq, wMemToStage2)) * gateStage2
        let h2 = maximum(matmul(h1, wStage1To2) + bStage1To2 + ctx2, MLXArray(Float(0.0)))
        let ctxLatent = tanh(matmul(memSeq, wMemCtxBottleneck))
        let ctx3 = matmul(ctxLatent, wCtxToStage3) * gateStage3
        let h3 = maximum(matmul(h2, wStage2To3) + bStage2To3 + ctx3, MLXArray(Float(0.0)))

        let fused = concatenated([h3, memSeq], axis: -1)
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let norm = ((fused - mean) / sqrt(variance + eps)) * lnGamma + lnBeta
        let logits = matmul(norm, wFinalOut) + bFinalOut
        return (logits, finalMem)
    }

    public func loss(
        tokens: MLXArray,
        lossMask: MLXArray? = nil,
        initialState: PFDeltaRuleRelationalMemory.DeltaState? = nil,
        isDocumentStart: Bool = false
    ) -> (loss: MLXArray, finalState: PFDeltaRuleRelationalMemory.DeltaState) {
        let T = tokens.shape[1]
        let inputs = tokens[0..., 0..<(T - 1)]
        let targets = tokens[0..., 1..<T]
        let (logits, nextState) = forwardSequence(tokens: inputs, initialState: initialState, isDocumentStart: isDocumentStart)
        let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
        let tExp = targets.reshaped([targets.shape[0], targets.shape[1], 1])
        let tokNLL = -takeAlong(logProbs, tExp, axis: -1).squeezed(axis: -1)
        if let m = lossMask {
            let targetMask = m[0..., 1..<T]
            let denom = maximum(targetMask.sum(), MLXArray(Float(1.0)))
            return ((tokNLL * targetMask).sum() / denom, nextState)
        } else {
            return (tokNLL.mean(), nextState)
        }
    }

    public static func packState(_ st: PFDeltaRuleRelationalMemory.DeltaState) -> [String: MLXArray] {
        ["sFast": st.sFast, "sMid": st.sMid, "sPhrase": st.sPhrase, "sSlow": st.sSlow, "sUltra": st.sUltra, "deltaMem": st.deltaMem]
    }

    public func unpackState(_ dict: [String: MLXArray]?, batchSize: Int = 1) -> PFDeltaRuleRelationalMemory.DeltaState {
        guard let d = dict,
              let sf = d["sFast"], let sm = d["sMid"], let sp = d["sPhrase"],
              let ss = d["sSlow"], let su = d["sUltra"], let dm = d["deltaMem"] else {
            return deltaMemory.initialMemoryState(batchSize: batchSize)
        }
        return (sFast: sf, sMid: sm, sPhrase: sp, sSlow: ss, sUltra: su, deltaMem: dm)
    }

    public func resetOpaqueState(batchSize: Int = 1) -> [String: MLXArray] {
        Self.packState(deltaMemory.initialMemoryState(batchSize: batchSize))
    }

    public func detachOpaqueState(_ state: [String: MLXArray]) -> [String: MLXArray] {
        eval(Array(state.values))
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
        let (logits, nextSt, hid) = forwardStep(tokenID: tokenID, state: unpacked)
        let p = softmax(logits, axis: -1)
        let ent = -(p * log(p + 1e-9)).sum().item(Float.self)
        return (logits, Self.packState(nextSt), 3, ent, hid)
    }

    public func forwardSequenceOpaque(
        tokens: MLXArray,
        initialState: [String: MLXArray]?,
        isDocumentStart: Bool
    ) -> (logits: MLXArray, finalState: [String: MLXArray]) {
        let B = tokens.shape[0]
        let unpacked = initialState == nil ? nil : unpackState(initialState, batchSize: B)
        let (logits, nextSt) = forwardSequence(tokens: tokens, initialState: unpacked, isDocumentStart: isDocumentStart)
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

// MARK: - 4. Mathematical, Metal VJP & Associative Recall Validation Report

public struct DeltaRuleMetalValidationReport: Codable, Sendable {
    public let metalVsSequentialMaxFwdDiff: Float
    public let metalVsSequentialFinalMemDiff: Float
    public let blockWYVsSequentialMaxFwdDiff: Float
    public let metalVsSequentialGradCosine: Float
    public let metalVsSequentialRelGradError: Float
    public let finiteDifferenceMaxGradError: Float
    public let stepVsFusedMaxLogitDiff: Float
    public let sequentialStepLatencyMs: Double
    public let blockWYStepLatencyMs: Double
    public let metalFusedStepLatencyMs: Double
    public let metalSpeedupOverSequential: Double
    // Algebraic key-interference & overwriting benchmark (Direct Matrix Operator Level)
    public let singlePairCosineSelective: Float
    public let singlePairCosineDelta: Float
    public let multiPair8CosineSelective: Float
    public let multiPair8CosineDelta: Float
    public let correlatedKeyCollisionErrorSelective: Float
    public let correlatedKeyCollisionErrorDelta: Float
    public let keyOverwriteResidualErrorSelective: Float
    public let keyOverwriteResidualErrorDelta: Float
    public let distractor256RetentionCosineSelective: Float
    public let distractor256RetentionCosineDelta: Float
    public let saturationCapacity16PairsSelective: Float
    public let saturationCapacity16PairsDelta: Float
    public let allMetalChecksPassed: Bool

    public init(
        metalVsSequentialMaxFwdDiff: Float, metalVsSequentialFinalMemDiff: Float,
        blockWYVsSequentialMaxFwdDiff: Float, metalVsSequentialGradCosine: Float,
        metalVsSequentialRelGradError: Float, finiteDifferenceMaxGradError: Float,
        stepVsFusedMaxLogitDiff: Float, sequentialStepLatencyMs: Double,
        blockWYStepLatencyMs: Double, metalFusedStepLatencyMs: Double,
        metalSpeedupOverSequential: Double, singlePairCosineSelective: Float,
        singlePairCosineDelta: Float, multiPair8CosineSelective: Float,
        multiPair8CosineDelta: Float, correlatedKeyCollisionErrorSelective: Float,
        correlatedKeyCollisionErrorDelta: Float, keyOverwriteResidualErrorSelective: Float,
        keyOverwriteResidualErrorDelta: Float, distractor256RetentionCosineSelective: Float,
        distractor256RetentionCosineDelta: Float, saturationCapacity16PairsSelective: Float,
        saturationCapacity16PairsDelta: Float, allMetalChecksPassed: Bool
    ) {
        self.metalVsSequentialMaxFwdDiff = metalVsSequentialMaxFwdDiff
        self.metalVsSequentialFinalMemDiff = metalVsSequentialFinalMemDiff
        self.blockWYVsSequentialMaxFwdDiff = blockWYVsSequentialMaxFwdDiff
        self.metalVsSequentialGradCosine = metalVsSequentialGradCosine
        self.metalVsSequentialRelGradError = metalVsSequentialRelGradError
        self.finiteDifferenceMaxGradError = finiteDifferenceMaxGradError
        self.stepVsFusedMaxLogitDiff = stepVsFusedMaxLogitDiff
        self.sequentialStepLatencyMs = sequentialStepLatencyMs
        self.blockWYStepLatencyMs = blockWYStepLatencyMs
        self.metalFusedStepLatencyMs = metalFusedStepLatencyMs
        self.metalSpeedupOverSequential = metalSpeedupOverSequential
        self.singlePairCosineSelective = singlePairCosineSelective
        self.singlePairCosineDelta = singlePairCosineDelta
        self.multiPair8CosineSelective = multiPair8CosineSelective
        self.multiPair8CosineDelta = multiPair8CosineDelta
        self.correlatedKeyCollisionErrorSelective = correlatedKeyCollisionErrorSelective
        self.correlatedKeyCollisionErrorDelta = correlatedKeyCollisionErrorDelta
        self.keyOverwriteResidualErrorSelective = keyOverwriteResidualErrorSelective
        self.keyOverwriteResidualErrorDelta = keyOverwriteResidualErrorDelta
        self.distractor256RetentionCosineSelective = distractor256RetentionCosineSelective
        self.distractor256RetentionCosineDelta = distractor256RetentionCosineDelta
        self.saturationCapacity16PairsSelective = saturationCapacity16PairsSelective
        self.saturationCapacity16PairsDelta = saturationCapacity16PairsDelta
        self.allMetalChecksPassed = allMetalChecksPassed
    }
}

public enum PFDeltaRuleValidator {

    public static func runFullValidation() -> DeltaRuleMetalValidationReport {
        MLXRandom.seed(2701)
        let B = 2, T = 96, DK = 64, DV = 64
        let rawK = MLXRandom.normal([B, T, DK])
        let kSeq = rawK / sqrt((rawK * rawK).sum(axis: -1, keepDims: true) + 1e-6)
        let vSeq = tanh(MLXRandom.normal([B, T, DV]))
        let rawQ = MLXRandom.normal([B, T, DK])
        let qSeq = rawQ / sqrt((rawQ * rawQ).sum(axis: -1, keepDims: true) + 1e-6)
        let betaSeq = sigmoid(MLXRandom.normal([B, T])) * Float(0.95)
        let m0 = MLXRandom.normal([B, DV, DK]) * Float(0.05)
        var rVals = [Float](repeating: 1.0, count: B * T)
        rVals[37] = 0.0 // <DOC_RESET> mid-sequence
        rVals[B * T - 29] = 0.0
        let rMask = MLXArray(rVals).reshaped([B, T])
        let upTarget = MLXRandom.normal([B, T, DV])
        eval(kSeq, vSeq, qSeq, betaSeq, m0, rMask, upTarget)

        // 1. Forward Equivalence: Sequential vs Block-WY vs Metal Fused
        let seqOut = PFDeltaRuleMetalEngine.runSequentialReference(kSeq: kSeq, vSeq: vSeq, qSeq: qSeq, betaSeq: betaSeq, m0: m0, resetMask: rMask)
        let wyOut = PFDeltaRuleMetalEngine.runBlockWYReference(kSeq: kSeq, vSeq: vSeq, qSeq: qSeq, betaSeq: betaSeq, m0: m0, resetMask: rMask, blockSize: 16)
        let metOut = PFDeltaRuleMetalEngine.runMetalFused(kSeq: kSeq, vSeq: vSeq, qSeq: qSeq, betaSeq: betaSeq, m0: m0, resetMask: rMask)
        eval(seqOut.readoutSeq, seqOut.finalMemory, wyOut.readoutSeq, metOut.readoutSeq, metOut.finalMemory)

        let fwdDiff = abs(seqOut.readoutSeq - metOut.readoutSeq).max().item(Float.self)
        let memDiff = abs(seqOut.finalMemory - metOut.finalMemory).max().item(Float.self)
        let wyDiff = abs(seqOut.readoutSeq - wyOut.readoutSeq).max().item(Float.self)

        // 2. Exact VJP Equivalence: Sequential MLX Autodiff vs Metal Segmented Adjoint VJP
        let seqVG = valueAndGrad({ (ins: [MLXArray]) -> [MLXArray] in
            let r = PFDeltaRuleMetalEngine.runSequentialReference(kSeq: ins[0], vSeq: ins[1], qSeq: ins[2], betaSeq: ins[3], m0: ins[4], resetMask: rMask)
            return [((r.readoutSeq - upTarget).square().mean() + 0.1 * r.finalMemory.square().mean())]
        }, argumentNumbers: [0, 1, 2, 3, 4])
        let metVG = valueAndGrad({ (ins: [MLXArray]) -> [MLXArray] in
            let r = PFDeltaRuleMetalEngine.runMetalFused(kSeq: ins[0], vSeq: ins[1], qSeq: ins[2], betaSeq: ins[3], m0: ins[4], resetMask: rMask)
            return [((r.readoutSeq - upTarget).square().mean() + 0.1 * r.finalMemory.square().mean())]
        }, argumentNumbers: [0, 1, 2, 3, 4])

        let (_, gSeq) = seqVG([kSeq, vSeq, qSeq, betaSeq, m0])
        let (_, gMet) = metVG([kSeq, vSeq, qSeq, betaSeq, m0])
        eval(gSeq + gMet)

        var dot: Float = 0, nA: Float = 0, nB: Float = 0, diffSq: Float = 0
        for idx in 0..<5 {
            let a = gSeq[idx].asArray(Float.self)
            let b = gMet[idx].asArray(Float.self)
            for p in 0..<a.count {
                dot += a[p] * b[p]
                nA += a[p] * a[p]
                nB += b[p] * b[p]
                let d = a[p] - b[p]
                diffSq += d * d
            }
        }
        let gradCos = dot / max(1e-9, sqrt(nA) * sqrt(nB))
        let relGradErr = sqrt(diffSq) / max(1e-9, sqrt(nA))

        // 3. Central Finite-Difference Check on Tiny Case (B=1, T=6, DK=32, DV=16)
        let fK = MLXRandom.normal([1, 6, 32]) * Float(0.2)
        let fV = MLXRandom.normal([1, 6, 16]) * Float(0.5)
        let fQ = MLXRandom.normal([1, 6, 32]) * Float(0.2)
        let fBeta = MLXArray([Float](repeating: 0.7, count: 6)).reshaped([1, 6])
        let fM0 = MLXArray.zeros([1, 16, 32])
        let fR = MLXArray.ones([1, 6])
        eval(fK, fV, fQ, fBeta, fM0, fR)
        let fdVG = valueAndGrad({ (ins: [MLXArray]) -> [MLXArray] in
            let r = PFDeltaRuleMetalEngine.runMetalFused(kSeq: ins[0], vSeq: fV, qSeq: fQ, betaSeq: fBeta, m0: fM0, resetMask: fR)
            return [r.readoutSeq.mean()]
        }, argumentNumbers: [0])
        let (_, fdAnalyticList) = fdVG([fK])
        eval(fdAnalyticList[0])
        let analyticArr = fdAnalyticList[0].asArray(Float.self)
        var baseKArr = fK.asArray(Float.self)
        let h: Float = 1e-3
        var maxFDErr: Float = 0.0
        for probeIdx in [0, 17, 65, 129] {
            let orig = baseKArr[probeIdx]
            baseKArr[probeIdx] = orig + h
            let pPlus = PFDeltaRuleMetalEngine.runMetalFused(kSeq: MLXArray(baseKArr).reshaped([1, 6, 32]), vSeq: fV, qSeq: fQ, betaSeq: fBeta, m0: fM0, resetMask: fR).readoutSeq.mean()
            baseKArr[probeIdx] = orig - h
            let pMinus = PFDeltaRuleMetalEngine.runMetalFused(kSeq: MLXArray(baseKArr).reshaped([1, 6, 32]), vSeq: fV, qSeq: fQ, betaSeq: fBeta, m0: fM0, resetMask: fR).readoutSeq.mean()
            baseKArr[probeIdx] = orig
            eval(pPlus, pMinus)
            let numGrad = (pPlus.item(Float.self) - pMinus.item(Float.self)) / (2.0 * h)
            maxFDErr = max(maxFDErr, abs(numGrad - analyticArr[probeIdx]))
        }

        // 4. Step vs Fused Sequence Identity on PFUnifiedNeuralArchitectureV2_DeltaExperimental
        let compactDelta = PFUnifiedNeuralArchitectureV2_DeltaExperimental(
            vocabSize: 264, embeddingDim: 64, stage1Dim: 96, stage2Dim: 128, stage3Dim: 160, ctxBottleneckDim: 32,
            fastDim: 64, keyDim: 64, valDim: 64
        )
        let testToks: [Int32] = [258, 72, 101, 108, 108, 111, 262, 87, 111, 114, 108, 100]
        let (seqLogits, _) = compactDelta.forwardSequence(tokens: MLXArray(testToks).reshaped([1, testToks.count]), isDocumentStart: true)
        var stStep: PFDeltaRuleRelationalMemory.DeltaState? = nil
        var stepLogitsList: [MLXArray] = []
        for tk in testToks {
            let (z, nst, _) = compactDelta.forwardStep(tokenID: tk, state: stStep)
            stStep = nst
            stepLogitsList.append(z.reshaped([1, 1, 264]))
        }
        let stepCat = concatenated(stepLogitsList, axis: 1)
        eval(seqLogits, stepCat)
        let stepVsFusedDiff = abs(seqLogits - stepCat).max().item(Float.self)

        // 5. Latency Comparison at 10M Dimensions (`B = 4, T = 256, DK = 128, DV = 256`)
        let bK = l2NormalizeHost(MLXRandom.normal([4, 256, 128]))
        let bV = tanh(MLXRandom.normal([4, 256, 256]))
        let bQ = l2NormalizeHost(MLXRandom.normal([4, 256, 128]))
        let bBeta = sigmoid(MLXRandom.normal([4, 256])) * Float(0.95)
        let bM0 = MLXArray.zeros([4, 256, 128])
        let bR = MLXArray.ones([4, 256])
        eval(bK, bV, bQ, bBeta, bM0, bR)

        // Warmup
        let w1 = PFDeltaRuleMetalEngine.runMetalFused(kSeq: bK, vSeq: bV, qSeq: bQ, betaSeq: bBeta, m0: bM0, resetMask: bR)
        eval(w1.readoutSeq, w1.finalMemory)

        func measureMs(_ block: () -> (MLXArray, MLXArray)) -> Double {
            let t0 = DispatchTime.now()
            let (o, m) = block()
            eval(o, m)
            return Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        }
        let seqMs = measureMs { PFDeltaRuleMetalEngine.runSequentialReference(kSeq: bK, vSeq: bV, qSeq: bQ, betaSeq: bBeta, m0: bM0, resetMask: bR) }
        let wyMs = measureMs { PFDeltaRuleMetalEngine.runBlockWYReference(kSeq: bK, vSeq: bV, qSeq: bQ, betaSeq: bBeta, m0: bM0, resetMask: bR, blockSize: 16) }
        let metMs = measureMs { PFDeltaRuleMetalEngine.runMetalFused(kSeq: bK, vSeq: bV, qSeq: bQ, betaSeq: bBeta, m0: bM0, resetMask: bR) }

        // 6. Controlled Algebraic Operator Stress Tests: Selective-Erasure vs Delta-Rule (`DK = 64, DV = 64`)
        let stress = runOperatorInterferenceComparison(dk: 64, dv: 64)

        let passed = (fwdDiff < 1e-4) && (memDiff < 1e-4) && (wyDiff < 2e-3) && (gradCos > 0.9999) && (maxFDErr < 2e-3) && (stepVsFusedDiff < 2e-3)
        return DeltaRuleMetalValidationReport(
            metalVsSequentialMaxFwdDiff: fwdDiff,
            metalVsSequentialFinalMemDiff: memDiff,
            blockWYVsSequentialMaxFwdDiff: wyDiff,
            metalVsSequentialGradCosine: gradCos,
            metalVsSequentialRelGradError: relGradErr,
            finiteDifferenceMaxGradError: maxFDErr,
            stepVsFusedMaxLogitDiff: stepVsFusedDiff,
            sequentialStepLatencyMs: seqMs,
            blockWYStepLatencyMs: wyMs,
            metalFusedStepLatencyMs: metMs,
            metalSpeedupOverSequential: seqMs / max(0.01, metMs),
            singlePairCosineSelective: stress.singleSel,
            singlePairCosineDelta: stress.singleDelta,
            multiPair8CosineSelective: stress.multi8Sel,
            multiPair8CosineDelta: stress.multi8Delta,
            correlatedKeyCollisionErrorSelective: stress.collisionErrSel,
            correlatedKeyCollisionErrorDelta: stress.collisionErrDelta,
            keyOverwriteResidualErrorSelective: stress.overwriteErrSel,
            keyOverwriteResidualErrorDelta: stress.overwriteErrDelta,
            distractor256RetentionCosineSelective: stress.distractorSel,
            distractor256RetentionCosineDelta: stress.distractorDelta,
            saturationCapacity16PairsSelective: stress.sat16Sel,
            saturationCapacity16PairsDelta: stress.sat16Delta,
            allMetalChecksPassed: passed
        )
    }

    private static func l2NormalizeHost(_ x: MLXArray) -> MLXArray {
        x / sqrt((x * x).sum(axis: -1, keepDims: true) + 1e-6)
    }

    private static func vecCos(_ a: [Float], _ b: [Float]) -> Float {
        var dot: Float = 0, na: Float = 0, nb: Float = 0
        for i in 0..<min(a.count, b.count) {
            dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]
        }
        return dot / max(1e-9, sqrt(na) * sqrt(nb))
    }

    private static func vecMSE(_ a: [Float], _ b: [Float]) -> Float {
        var s: Float = 0
        for i in 0..<min(a.count, b.count) { let d = a[i] - b[i]; s += d * d }
        return s / Float(max(1, a.count))
    }

    /// Compares Phase 26's selective-erasure rule `M <- M * (1 - w * e) + w * v * k^T`
    /// against Phase 27's Delta-Rule `M <- M + beta * (v - M k) k^T` across 6 relational stress conditions.
    private static func runOperatorInterferenceComparison(dk: Int, dv: Int) -> (
        singleSel: Float, singleDelta: Float,
        multi8Sel: Float, multi8Delta: Float,
        collisionErrSel: Float, collisionErrDelta: Float,
        overwriteErrSel: Float, overwriteErrDelta: Float,
        distractorSel: Float, distractorDelta: Float,
        sat16Sel: Float, sat16Delta: Float
    ) {
        var rng = SplitMix64_Delta(seed: 2027)
        func randUnitVec(_ dim: Int) -> [Float] {
            var v = [Float](repeating: 0, count: dim)
            var s: Float = 0
            for i in 0..<dim {
                let u1 = max(1e-6, Float(rng.next() % 100_000) / 100_000.0)
                let u2 = Float(rng.next() % 100_000) / 100_000.0
                let g = sqrt(-2.0 * log(u1)) * cos(2.0 * Float.pi * u2)
                v[i] = g; s += g * g
            }
            let inv = 1.0 / max(1e-6, sqrt(s))
            for i in 0..<dim { v[i] *= inv }
            return v
        }

        func writeSelective(_ m: inout [Float], k: [Float], v: [Float], w: Float, erase: Float) {
            for i in 0..<dv {
                for j in 0..<dk {
                    let idx = i * dk + j
                    let eFactor = 1.0 - w * erase * abs(k[j])
                    m[idx] = m[idx] * eFactor + w * v[i] * k[j]
                }
            }
        }

        func writeDelta(_ m: inout [Float], k: [Float], v: [Float], beta: Float) {
            for i in 0..<dv {
                var vHat: Float = 0
                for j in 0..<dk { vHat += m[i * dk + j] * k[j] }
                let err = v[i] - vHat
                for j in 0..<dk { m[i * dk + j] += beta * err * k[j] }
            }
        }

        func readMat(_ m: [Float], q: [Float]) -> [Float] {
            var out = [Float](repeating: 0, count: dv)
            for i in 0..<dv {
                var acc: Float = 0
                for j in 0..<dk { acc += m[i * dk + j] * q[j] }
                out[i] = acc
            }
            return out
        }

        // 1. Single Pair
        var mSel1 = [Float](repeating: 0, count: dv * dk)
        var mDel1 = [Float](repeating: 0, count: dv * dk)
        let k0 = randUnitVec(dk), v0 = randUnitVec(dv)
        writeSelective(&mSel1, k: k0, v: v0, w: 0.95, erase: 0.5)
        writeDelta(&mDel1, k: k0, v: v0, beta: 0.95)
        let singleSel = vecCos(readMat(mSel1, q: k0), v0)
        let singleDel = vecCos(readMat(mDel1, q: k0), v0)

        // 2. Multi-Pair (8 pairs)
        var mSel8 = [Float](repeating: 0, count: dv * dk)
        var mDel8 = [Float](repeating: 0, count: dv * dk)
        var keys8: [[Float]] = [], vals8: [[Float]] = []
        for _ in 0..<8 {
            let k = randUnitVec(dk), v = randUnitVec(dv)
            keys8.append(k); vals8.append(v)
            writeSelective(&mSel8, k: k, v: v, w: 0.90, erase: 0.50)
            writeDelta(&mDel8, k: k, v: v, beta: 0.95)
        }
        var sumCosSel8: Float = 0, sumCosDel8: Float = 0
        for p in 0..<8 {
            sumCosSel8 += vecCos(readMat(mSel8, q: keys8[p]), vals8[p])
            sumCosDel8 += vecCos(readMat(mDel8, q: keys8[p]), vals8[p])
        }

        // 3. Correlated Key Collision (`cos(kA, kB) ≈ 0.70`, two sequential writes then re-read both via iterative/single pass)
        let kBase = randUnitVec(dk), kOrth = randUnitVec(dk)
        var kCorr = [Float](repeating: 0, count: dk)
        var normC: Float = 0
        for j in 0..<dk { kCorr[j] = 0.7 * kBase[j] + 0.714 * kOrth[j]; normC += kCorr[j] * kCorr[j] }
        for j in 0..<dk { kCorr[j] /= sqrt(normC) }
        let vA = randUnitVec(dv), vB = randUnitVec(dv)
        var mSelCol = [Float](repeating: 0, count: dv * dk)
        var mDelCol = [Float](repeating: 0, count: dv * dk)
        for _ in 0..<2 {
            writeSelective(&mSelCol, k: kBase, v: vA, w: 0.95, erase: 0.5)
            writeSelective(&mSelCol, k: kCorr, v: vB, w: 0.95, erase: 0.5)
            writeDelta(&mDelCol, k: kBase, v: vA, beta: 0.95)
            writeDelta(&mDelCol, k: kCorr, v: vB, beta: 0.95)
        }
        let colErrSel = 0.5 * (vecMSE(readMat(mSelCol, q: kBase), vA) + vecMSE(readMat(mSelCol, q: kCorr), vB))
        let colErrDel = 0.5 * (vecMSE(readMat(mDelCol, q: kBase), vA) + vecMSE(readMat(mDelCol, q: kCorr), vB))

        // 4. Exact Value Overwriting (`K -> V_old`, then `K -> V_new`): does old value ghost remain?
        var mSelOvr = [Float](repeating: 0, count: dv * dk)
        var mDelOvr = [Float](repeating: 0, count: dv * dk)
        let kOvr = randUnitVec(dk), vOld = randUnitVec(dv), vNew = randUnitVec(dv)
        writeSelective(&mSelOvr, k: kOvr, v: vOld, w: 0.98, erase: 0.5)
        writeSelective(&mSelOvr, k: kOvr, v: vNew, w: 0.98, erase: 0.5)
        writeDelta(&mDelOvr, k: kOvr, v: vOld, beta: 0.98)
        writeDelta(&mDelOvr, k: kOvr, v: vNew, beta: 0.98)
        let ovrErrSel = vecMSE(readMat(mSelOvr, q: kOvr), vNew)
        let ovrErrDel = vecMSE(readMat(mDelOvr, q: kOvr), vNew)

        // 5. 256-Step Low-Gate Distractor Stream After Writing Target Pair
        var mSelDist = [Float](repeating: 0, count: dv * dk)
        var mDelDist = [Float](repeating: 0, count: dv * dk)
        let kTarget = randUnitVec(dk), vTarget = randUnitVec(dv)
        writeSelective(&mSelDist, k: kTarget, v: vTarget, w: 0.95, erase: 0.5)
        writeDelta(&mDelDist, k: kTarget, v: vTarget, beta: 0.95)
        for _ in 0..<256 {
            let kd = randUnitVec(dk), vd = randUnitVec(dv)
            writeSelective(&mSelDist, k: kd, v: vd, w: 0.04, erase: 0.5)
            writeDelta(&mDelDist, k: kd, v: vd, beta: 0.04)
        }
        let distCosSel = vecCos(readMat(mSelDist, q: kTarget), vTarget)
        let distCosDel = vecCos(readMat(mDelDist, q: kTarget), vTarget)

        // 6. Saturation Capacity (16 Pairs in DK=64)
        var mSel16 = [Float](repeating: 0, count: dv * dk)
        var mDel16 = [Float](repeating: 0, count: dv * dk)
        var keys16: [[Float]] = [], vals16: [[Float]] = []
        for _ in 0..<16 {
            let k = randUnitVec(dk), v = randUnitVec(dv)
            keys16.append(k); vals16.append(v)
            writeSelective(&mSel16, k: k, v: v, w: 0.90, erase: 0.50)
            writeDelta(&mDel16, k: k, v: v, beta: 0.95)
        }
        var sum16Sel: Float = 0, sum16Del: Float = 0
        for p in 0..<16 {
            sum16Sel += vecCos(readMat(mSel16, q: keys16[p]), vals16[p])
            sum16Del += vecCos(readMat(mDel16, q: keys16[p]), vals16[p])
        }

        return (
            singleSel, singleDel,
            sumCosSel8 / 8.0, sumCosDel8 / 8.0,
            colErrSel, colErrDel,
            ovrErrSel, ovrErrDel,
            distCosSel, distCosDel,
            sum16Sel / 16.0, sum16Del / 16.0
        )
    }
}

private struct SplitMix64_Delta {
    var state: UInt64
    init(seed: UInt64) { self.state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z &>> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z &>> 27)) &* 0x94d049bb133111eb
        return z ^ (z &>> 31)
    }
}
