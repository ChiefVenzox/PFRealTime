import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Comprehensive verification metrics comparing source (~874K V1) and expanded (~10.13M V2) unified models.
public struct KnowledgeExpansionVerificationReport: Codable, Sendable {
    public let sourceArchitecture: String
    public let targetArchitecture: String
    public let sourceParameters: Int
    public let targetParameters: Int
    public let expansionMethod: String
    public let maxLogitDifference: Double
    public let relativeLogitError: Double
    public let meanJensenShannonDivergenceNats: Double
    public let sourceValidationNLL: Double
    public let expandedValidationNLL: Double
    public let randomInitValidationNLL: Double
    public let naiveZeroPadValidationNLL: Double
    public let sourceTestNLL: Double
    public let expandedTestNLL: Double
    public let randomInitTestNLL: Double
    public let symmetryBrokenGradientModules: Int
    public let totalTargetModules: Int
    public let exactFunctionPreserved: Bool
}

/// Mathematically Rigorous Knowledge-Preserving Neural Expansion from PFUnifiedNeuralArchitectureV1 (874,425 params)
/// to PFUnifiedNeuralArchitectureV2_10M (10,130,329 params).
///
/// Mathematical Principle (Subspace-Isometric Block Replication + Zero-Sum Orthogonal Split):
/// 1. Embedding widening (256 -> 512): x_2 = [x_1, x_1], with downstream input matrices scaled by 1/2 + Δ_j (Σ Δ_j = 0)
///    so x_2 W_2 = x_1 W_1 at t=0 while breaking gradient symmetry across both 256-dim halves on backward step 1.
/// 2. 4x State & Stage Replication (64 -> 256, 192 -> 768, 288 -> 1152, 384 -> 1536):
///    Replicating activation blocks 4 times preserves exact mean μ, variance σ², and RMSNorm denominators!
/// 3. Matrix Memory Scaling Compensation (keyDim 64 -> 128, valDim 64 -> 256):
///    Setting normGammaState[1024..<1280] = 1/sqrt(2) cancels the sqrt(128/64) inner-product scaling factor
///    while k_2 = [k_1, k_1] preserves exact row-mean highway residuals.
/// 4. Newly introduced V2 modules (Phrase timescale band s_phrase and Context-Modulated Stage Pathways)
///    initialize with zero output coupling (wPhraseOut = 0, gateStage1/2/3 = 0) and non-zero input projections
///    so they preserve V1 outputs identically at t=0 and activate smoothly under gradient descent.
public enum UnifiedKnowledgeExpansion {

    /// Replicates a 1D vector `k` times: [D] -> [k * D].
    public static func replicate1D(_ v: MLXArray, times k: Int) -> MLXArray {
        eval(v)
        return concatenated(Array(repeating: v, count: k), axis: 0)
    }

    /// Expands a 2D matrix [inOld, outOld] -> [kIn * inOld, kOut * outOld] such that:
    /// if input is replicated `kIn` times, the output is replicated `kOut` times with exact sum preservation,
    /// plus zero-sum orthogonal-style split perturbations across input blocks to break symmetry!
    public static func expand2DBlockIsometric(
        _ w: MLXArray,
        kIn: Int,
        kOut: Int,
        symmetryEpsilon: Float = 1e-3,
        seed: UInt64 = 2025
    ) -> MLXArray {
        eval(w)
        let inOld = w.shape[0]
        let outOld = w.shape[1]
        let scale = Float(1.0 / Float(kIn))
        let baseScaled = w * MLXArray(scale)

        // Replicate along output columns first: [inOld, kOut * outOld]
        let colReplicated = concatenated(Array(repeating: baseScaled, count: kOut), axis: 1)

        guard kIn >= 2 && symmetryEpsilon > 0 else {
            return concatenated(Array(repeating: colReplicated, count: kIn), axis: 0)
        }

        MLXRandom.seed(seed)
        var rowBlocks: [MLXArray] = []
        rowBlocks.reserveCapacity(kIn)

        // Construct pairs (+Δ, -Δ) so Σ_{i=0..<kIn} Δ_i == 0 identically!
        let pairs = kIn / 2
        for p in 0..<pairs {
            MLXRandom.seed(seed &+ UInt64(p * 7919 + 1))
            let delta = MLXRandom.normal([inOld, kOut * outOld]) * symmetryEpsilon
            rowBlocks.append(colReplicated + delta)
            rowBlocks.append(colReplicated - delta)
        }
        if kIn % 2 == 1 {
            rowBlocks.append(colReplicated)
        }
        let res = concatenated(rowBlocks, axis: 0)
        eval(res)
        return res
    }

    /// Expands PFUnifiedNeuralArchitectureV1 (874,425 params) into PFUnifiedNeuralArchitectureV2_10M (10,130,329 params)
    /// preserving 100% of learned next-byte distributions at t=0.
    public static func expandKnowledgePreserving(
        source: PFUnifiedNeuralArchitectureV1,
        symmetryEpsilon: Float = 5e-4,
        seed: UInt64 = 25025
    ) -> PFUnifiedNeuralArchitectureV2_10M {
        let target = PFUnifiedNeuralArchitectureV2_10M()

        // 1. Embedding: [264, 256] -> [264, 512] (kOut = 2 copies of 256)
        target.embedding = concatenated([source.embedding, source.embedding], axis: 1)

        // 2. Hierarchical Stages (kIn -> kOut):
        // Stage 1: [256, 192] -> [512, 768] (kIn=2, kOut=4)
        target.wStage1 = expand2DBlockIsometric(source.wStage1, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 1)
        target.bStage1 = replicate1D(source.bStage1, times: 4)

        // Stage 1->2: [192, 288] -> [768, 1152] (kIn=4, kOut=4)
        target.wStage1To2 = expand2DBlockIsometric(source.wStage1To2, kIn: 4, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 2)
        target.bStage1To2 = replicate1D(source.bStage1To2, times: 4)

        // Stage 2->3: [288, 384] -> [1152, 1536] (kIn=4, kOut=4)
        target.wStage2To3 = expand2DBlockIsometric(source.wStage2To3, kIn: 4, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 3)
        target.bStage2To3 = replicate1D(source.bStage2To3, times: 4)

        // Context modulation pathways start with zero gate at t=0 (exact function preservation)
        // while keeping random non-zero wMemToStage* so ∂L/∂gateStage* != 0 on step 1!
        target.gateStage1 = MLXArray.zeros([target.stage1Dim])
        target.gateStage2 = MLXArray.zeros([target.stage2Dim])
        target.gateStage3 = MLXArray.zeros([target.stage3Dim])

        // Early exit heads: [192, 264] -> [768, 264] (kIn=4, kOut=1)
        target.wExitStage1 = expand2DBlockIsometric(source.wExitStage1, kIn: 4, kOut: 1, symmetryEpsilon: symmetryEpsilon, seed: seed + 4)
        target.bExitStage1 = source.bExitStage1
        target.wExitStage2 = expand2DBlockIsometric(source.wExitStage2, kIn: 4, kOut: 1, symmetryEpsilon: symmetryEpsilon, seed: seed + 5)
        target.bExitStage2 = source.bExitStage2

        // 3. Adaptive Memory V5 -> V6:
        let mSrc = source.memoryV5
        let mDst = target.memoryV6

        mDst.wR_fast = expand2DBlockIsometric(mSrc.wR_fast, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 10)
        mDst.bR_fast = replicate1D(mSrc.bR_fast, times: 4)
        mDst.wB_fast = expand2DBlockIsometric(mSrc.wB_fast, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 11)
        mDst.bB_fast = replicate1D(mSrc.bB_fast, times: 4)
        mDst.wG_fast = expand2DBlockIsometric(mSrc.wG_fast, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 12)
        mDst.bG_fast = replicate1D(mSrc.bG_fast, times: 4)

        mDst.wFastToMid = expand2DBlockIsometric(mSrc.wFastToMid, kIn: 4, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 13)
        mDst.wR_mid = expand2DBlockIsometric(mSrc.wR_mid, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 14)
        mDst.bR_mid = replicate1D(mSrc.bR_mid, times: 4)
        mDst.wB_mid = expand2DBlockIsometric(mSrc.wB_mid, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 15)
        mDst.bB_mid = replicate1D(mSrc.bB_mid, times: 4)
        mDst.wG_mid = expand2DBlockIsometric(mSrc.wG_mid, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 16)
        mDst.bG_mid = replicate1D(mSrc.bG_mid, times: 4)

        // New Phrase band decoupled at t=0 (wPhraseOut = 0, wPhraseToSlow = 0) so existing dynamics are undisturbed
        mDst.wPhraseOut = MLXArray.zeros([mDst.phraseDim, mDst.stateDim])
        mDst.wPhraseToSlow = MLXArray.zeros([mDst.phraseDim, mDst.slowDim])

        mDst.wMidToSlow = expand2DBlockIsometric(mSrc.wMidToSlow, kIn: 4, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 17)
        mDst.wR_slow = expand2DBlockIsometric(mSrc.wR_slow, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 18)
        mDst.bR_slow = replicate1D(mSrc.bR_slow, times: 4)
        mDst.wB_slow = expand2DBlockIsometric(mSrc.wB_slow, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 19)
        mDst.bB_slow = replicate1D(mSrc.bB_slow, times: 4)
        mDst.wG_slow = expand2DBlockIsometric(mSrc.wG_slow, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 20)
        mDst.bG_slow = replicate1D(mSrc.bG_slow, times: 4)

        mDst.wSlowToUltra = expand2DBlockIsometric(mSrc.wSlowToUltra, kIn: 4, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 21)
        mDst.wR_ultra = expand2DBlockIsometric(mSrc.wR_ultra, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 22)
        mDst.bR_ultra = replicate1D(mSrc.bR_ultra, times: 4)
        mDst.wB_ultra = expand2DBlockIsometric(mSrc.wB_ultra, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 23)
        mDst.bB_ultra = replicate1D(mSrc.bB_ultra, times: 4)
        mDst.wG_ultra = expand2DBlockIsometric(mSrc.wG_ultra, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 24)
        mDst.bG_ultra = replicate1D(mSrc.bG_ultra, times: 4)

        // Associative Matrix Memory: key/query/erase [256, 64] -> [512, 128] (kIn=2, kOut=2); val [256, 64] -> [512, 256] (kIn=2, kOut=4)
        mDst.wKey = expand2DBlockIsometric(mSrc.wKey, kIn: 2, kOut: 2, symmetryEpsilon: symmetryEpsilon, seed: seed + 25)
        mDst.wVal = expand2DBlockIsometric(mSrc.wVal, kIn: 2, kOut: 4, symmetryEpsilon: symmetryEpsilon, seed: seed + 26)
        mDst.wQuery = expand2DBlockIsometric(mSrc.wQuery, kIn: 2, kOut: 2, symmetryEpsilon: symmetryEpsilon, seed: seed + 27)
        mDst.wWriteGate = expand2DBlockIsometric(mSrc.wWriteGate, kIn: 2, kOut: 1, symmetryEpsilon: symmetryEpsilon, seed: seed + 28)
        mDst.bWriteGate = mSrc.bWriteGate
        mDst.wEraseGate = expand2DBlockIsometric(mSrc.wEraseGate, kIn: 2, kOut: 2, symmetryEpsilon: symmetryEpsilon, seed: seed + 29)
        mDst.bEraseGate = replicate1D(mSrc.bEraseGate, times: 2)

        // Compensate sqrt(64 / 128) = 1 / sqrt(2) on the 256 retrievedVal channels while keeping 1.0 on the 1024 band channels:
        let invSqrt2 = Float(1.0 / sqrt(2.0))
        var gammaArr = [Float](repeating: 1.0, count: 1024)
        gammaArr.append(contentsOf: [Float](repeating: invSqrt2, count: 256))
        mDst.normGammaState = MLXArray(gammaArr)

        // Replicate highwayBeta per component: [64, 64, 64, 64, 64] -> [256, 256, 256, 256, 256]
        eval(mSrc.highwayBeta)
        let hbSrc = mSrc.highwayBeta.asArray(Float.self)
        var hbDst: [Float] = []
        hbDst.reserveCapacity(1280)
        for comp in 0..<5 {
            let slice = Array(hbSrc[(comp * 64)..<((comp + 1) * 64)])
            for _ in 0..<4 { hbDst.append(contentsOf: slice) }
        }
        mDst.highwayBeta = MLXArray(hbDst)

        // 4. Final LayerNorm & Output Head:
        // In V1: fused = [h3 (384), s_f (64), s_m (64), s_s (64), s_u (64), r (64)] = 704
        // In V2: fused = [h3_x4 (1536), s_f_x4 (256), s_m_x4 (256), s_s_x4 (256), s_u_x4 (256), r_x4 (256)] = 2816
        // Notice BOTH have identical element multiset (every single one of the 704 V1 coordinates appears 4 times in V2!),
        // so mean(fused_V2) == mean(fused_V1) and var(fused_V2) == var(fused_V1) identically!
        // We just map each segment's parameters to its 4 replicated positions!
        eval(source.lnGamma, source.lnBeta, source.wFinalOut)
        let gSrc = source.lnGamma.asArray(Float.self)
        let bSrc = source.lnBeta.asArray(Float.self)

        let segments: [(start: Int, len: Int)] = [
            (0, 384),
            (384, 64),
            (448, 64),
            (512, 64),
            (576, 64),
            (640, 64)
        ]

        var gDst: [Float] = []
        var bDst: [Float] = []
        var wOutBlocks: [MLXArray] = []
        gDst.reserveCapacity(2816)
        bDst.reserveCapacity(2816)

        for (segIdx, seg) in segments.enumerated() {
            let gSlice = Array(gSrc[seg.start..<(seg.start + seg.len)])
            let bSlice = Array(bSrc[seg.start..<(seg.start + seg.len)])
            for _ in 0..<4 {
                gDst.append(contentsOf: gSlice)
                bDst.append(contentsOf: bSlice)
            }
            let wSlice = source.wFinalOut[seg.start..<(seg.start + seg.len), 0...]
            let wExpanded = expand2DBlockIsometric(wSlice, kIn: 4, kOut: 1, symmetryEpsilon: symmetryEpsilon, seed: seed + UInt64(40 + segIdx))
            wOutBlocks.append(wExpanded)
        }

        target.lnGamma = MLXArray(gDst)
        target.lnBeta = MLXArray(bDst)
        target.wFinalOut = concatenated(wOutBlocks, axis: 0)
        target.bFinalOut = source.bFinalOut

        eval(Array(target.parameters.values))
        return target
    }

    /// Naive top-left zero-padded expansion baseline (demonstrates degradation without variance/mean isometry).
    public static func expandNaiveZeroPadded(source: PFUnifiedNeuralArchitectureV1) -> PFUnifiedNeuralArchitectureV2_10M {
        let target = PFUnifiedNeuralArchitectureV2_10M()
        target.embedding = ModelExpansion.expand2D(tensor: source.embedding, newShape: [264, 512], padWithZeros: true)
        target.wStage1 = ModelExpansion.expand2D(tensor: source.wStage1, newShape: [512, 768], padWithZeros: true)
        target.bStage1 = ModelExpansion.expand1D(tensor: source.bStage1, newSize: 768)
        target.wStage1To2 = ModelExpansion.expand2D(tensor: source.wStage1To2, newShape: [768, 1152], padWithZeros: true)
        target.bStage1To2 = ModelExpansion.expand1D(tensor: source.bStage1To2, newSize: 1152)
        target.wStage2To3 = ModelExpansion.expand2D(tensor: source.wStage2To3, newShape: [1152, 1536], padWithZeros: true)
        target.bStage2To3 = ModelExpansion.expand1D(tensor: source.bStage2To3, newSize: 1536)
        target.gateStage1 = MLXArray.zeros([768])
        target.gateStage2 = MLXArray.zeros([1152])
        target.gateStage3 = MLXArray.zeros([1536])
        target.memoryV6.wPhraseOut = MLXArray.zeros([256, 1280])
        target.wFinalOut = ModelExpansion.expand2D(tensor: source.wFinalOut, newShape: [2816, 264], padWithZeros: true)
        target.bFinalOut = source.bFinalOut
        eval(Array(target.parameters.values))
        return target
    }

    /// Evaluates mathematical function preservation, JSD, NLL retention, and non-zero gradient flow across modules.
    public static func verifyKnowledgePreservation(
        source: PFUnifiedNeuralArchitectureV1,
        valTokens: [Int],
        testTokens: [Int],
        samplePrompts: [String]
    ) -> (expandedModel: PFUnifiedNeuralArchitectureV2_10M, report: KnowledgeExpansionVerificationReport) {
        let expanded = expandKnowledgePreserving(source: source, symmetryEpsilon: 5e-4)
        let naive = expandNaiveZeroPadded(source: source)
        MLXRandom.seed(999)
        let randomModel = PFUnifiedNeuralArchitectureV2_10M()

        var maxLogitDiff: Double = 0.0
        var sumRelErr: Double = 0.0
        var sumJSD: Double = 0.0
        var countComparisons = 0

        for prompt in samplePrompts where !prompt.isEmpty {
            let bytes = Array(prompt.utf8).map { Int32($0) }
            let tokArr = MLXArray(bytes).reshaped([1, bytes.count])

            let (zSrc, _) = source.forwardSequence(tokens: tokArr, initialState: nil, isDocumentStart: true)
            let (zExp, _, _, _) = expanded.forwardSequence(tokens: tokArr, initialState: nil, isDocumentStart: true)
            eval(zSrc, zExp)

            let diff = abs(zSrc - zExp).max().item(Float.self)
            if Double(diff) > maxLogitDiff { maxLogitDiff = Double(diff) }

            let srcNorm = sqrt((zSrc * zSrc).sum()).item(Float.self)
            let diffNorm = sqrt(((zSrc - zExp) * (zSrc - zExp)).sum()).item(Float.self)
            sumRelErr += Double(diffNorm / max(1e-8, srcNorm))

            // JSD on final prompt position next-byte distribution
            let lastIdx = bytes.count - 1
            let p = softmax(zSrc[0, lastIdx], axis: -1).asArray(Float.self)
            let q = softmax(zExp[0, lastIdx], axis: -1).asArray(Float.self)
            sumJSD += computeJSDNats(p, q)
            countComparisons += 1
        }

        func evalSplitNLL(_ m: PFUnifiedArchitectureModeling, tokens: [Int]) -> Double {
            let chunk = 128
            let maxEval = min(tokens.count, 4096)
            var offset = 0
            var sumLoss: Double = 0.0
            var n = 0
            var st: [String: MLXArray]? = nil
            while offset + chunk <= maxEval {
                let slice = Array(tokens[offset..<(offset + chunk)]).map { Int32($0) }
                let arr = MLXArray(slice).reshaped([1, chunk])
                let (l, nextSt) = m.lossOpaque(tokens: arr, lossMask: nil, initialState: st, isDocumentStart: offset == 0)
                eval(l)
                let lv = Double(l.item(Float.self))
                if lv.isFinite { sumLoss += lv; n += 1 }
                st = m.detachOpaqueState(nextSt)
                offset += chunk
            }
            return n > 0 ? (sumLoss / Double(n)) : 5.5759
        }

        let srcVal = evalSplitNLL(source, tokens: valTokens)
        let expVal = evalSplitNLL(expanded, tokens: valTokens)
        let rndVal = evalSplitNLL(randomModel, tokens: valTokens)
        let naiveVal = evalSplitNLL(naive, tokens: valTokens)

        let srcTest = evalSplitNLL(source, tokens: testTokens)
        let expTest = evalSplitNLL(expanded, tokens: testTokens)
        let rndTest = evalSplitNLL(randomModel, tokens: testTokens)

        // Verify backward gradient flow across expanded V2 modules
        let probeTokens = MLXArray([Int32(72), 101, 108, 108, 111, 32, 87, 111, 114, 108, 100, 33]).reshaped([1, 12])
        let paramKeys = Array(expanded.parameters.keys).sorted()
        let paramVals = paramKeys.map { expanded.parameters[$0]! }
        expanded.earlyExitLossWeight = 0.05
        let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
            var d: [String: MLXArray] = [:]
            for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
            expanded.parameters = d
            let (l, _) = expanded.loss(tokens: probeTokens, isDocumentStart: true, includeAuxiliaryLoss: true)
            return [l]
        }, argumentNumbers: Array(0..<paramVals.count))
        let (_, grads) = vg(paramVals)
        eval(grads)
        var nonZeroModules = 0
        for g in grads {
            let gn = sqrt((g * g).sum()).item(Float.self)
            if gn > 0 && gn.isFinite { nonZeroModules += 1 }
        }

        let meanRel = countComparisons > 0 ? (sumRelErr / Double(countComparisons)) : 0.0
        let meanJSD = countComparisons > 0 ? (sumJSD / Double(countComparisons)) : 0.0

        let report = KnowledgeExpansionVerificationReport(
            sourceArchitecture: source.architectureIdentifier,
            targetArchitecture: expanded.architectureIdentifier,
            sourceParameters: source.parameterCount,
            targetParameters: expanded.parameterCount,
            expansionMethod: "Subspace-Isometric 4x Block Replication + Zero-Sum Orthogonal Symmetry Breaking",
            maxLogitDifference: maxLogitDiff,
            relativeLogitError: meanRel,
            meanJensenShannonDivergenceNats: meanJSD,
            sourceValidationNLL: srcVal,
            expandedValidationNLL: expVal,
            randomInitValidationNLL: rndVal,
            naiveZeroPadValidationNLL: naiveVal,
            sourceTestNLL: srcTest,
            expandedTestNLL: expTest,
            randomInitTestNLL: rndTest,
            symmetryBrokenGradientModules: nonZeroModules,
            totalTargetModules: paramKeys.count,
            exactFunctionPreserved: maxLogitDiff < 1e-2 && abs(srcVal - expVal) < 1e-2
        )
        return (expanded, report)
    }

    public static func computeJSDNats(_ p: [Float], _ q: [Float]) -> Double {
        var klPM: Double = 0.0
        var klQM: Double = 0.0
        for i in 0..<min(p.count, q.count) {
            let pi = max(1e-12, Double(p[i]))
            let qi = max(1e-12, Double(q[i]))
            let mi = 0.5 * (pi + qi)
            klPM += pi * log(pi / mi)
            klQM += qi * log(qi / mi)
        }
        return max(0.0, 0.5 * (klPM + klQM))
    }
}
