import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Multi-scale hierarchical state snapshot for PFHierarchicalComputeV3.
public struct HierarchicalStateV3: @unchecked Sendable {
    public var byteState: MLXArray   // Level 1: [B, byteDim]
    public var midState: MLXArray    // Level 2: [B, midDim]
    public var macroState: MLXArray  // Level 3: [B, macroDim]

    public init(byte: MLXArray, mid: MLXArray, macro: MLXArray) {
        self.byteState = byte
        self.midState = mid
        self.macroState = macro
    }
}

/// Dynamic efficiency report comparing adaptive conditional execution vs full-depth execution.
public struct HierarchicalEfficiencyReport: Codable, Sendable {
    public let totalTokens: Int
    public let earlyExits: Int
    public let earlyExitPercentage: Float
    public let fullDepthRuntimeMs: Double
    public let adaptiveRuntimeMs: Double
    public let speedupRatio: Float
    public let meanEntropy: Float
    public let fullDepthLoss: Float
    public let adaptiveLoss: Float
}

/// PFHierarchicalComputeV3: Uncertainty-Modulated Adaptive Depth Neural Architecture.
/// Implements dynamic conditional routing:
/// - Level 1 (Fast Pathway): Continuous byte linear recurrence (D_byte = 128) + Early-Exit Logit Head.
///   Evaluates prediction entropy H(p) = -Σ p_i ln(p_i).
/// - If H(p) < τ (simple / highly predictable bytes like ASCII whitespace or common morphemes),
///   execution terminates early, bypassing deep layers and saving Metal GPU execution time!
/// - If H(p) ≥ τ (complex / ambiguous bytes), the architecture dynamically activates Level 2 (Sub-word)
///   and Level 3 (Macro Context) deep representations.
public final class PFHierarchicalComputeV3: @unchecked Sendable {
    public let vocabSize: Int
    public let byteDim: Int
    public let midDim: Int
    public let macroDim: Int

    // 1. Embedding table
    public var embedding: MLXArray // [vocabSize, byteDim]

    // 2. Level 1: Fast Byte-Level Linear Recurrence (D_byte = 128)
    public var wA_byte: MLXArray   // [byteDim, byteDim]
    public var bA_byte: MLXArray   // [byteDim]
    public var wB_byte: MLXArray   // [byteDim, byteDim]
    public var bB_byte: MLXArray   // [byteDim]
    public var earlyOut: MLXArray  // [byteDim, vocabSize] - Early exit head
    public var earlyBias: MLXArray // [vocabSize]

    // 3. Level 2: Intermediate Representation & Routing
    public var wRouter: MLXArray   // [byteDim, 1]
    public var bRouter: MLXArray   // [1]
    public var wMid: MLXArray      // [byteDim * 2, midDim]
    public var bMid: MLXArray      // [midDim]
    public var wMidRec: MLXArray   // [midDim, midDim]
    public var bMidRec: MLXArray   // [midDim]

    // 4. Level 3: Deep Macro Context Pathway (D_macro = 512)
    public var wMacroIn: MLXArray  // [midDim, macroDim]
    public var bMacroIn: MLXArray  // [macroDim]
    public var wMacroRec: MLXArray // [macroDim, macroDim]
    public var bMacroRec: MLXArray // [macroDim]

    // 5. Multi-Scale Fusion & Calibrated Output Head
    public var wFusion: MLXArray   // [byteDim + midDim + macroDim, macroDim]
    public var bFusion: MLXArray   // [macroDim]
    public var lnGamma: MLXArray   // [macroDim]
    public var lnBeta: MLXArray    // [macroDim]
    public var wOut: MLXArray      // [macroDim, vocabSize]
    public var bOut: MLXArray      // [vocabSize]

    private let eps: Float = 1e-5

    public init(
        vocabSize: Int = 264,
        byteDim: Int = 128,
        midDim: Int = 256,
        macroDim: Int = 512
    ) {
        self.vocabSize = vocabSize
        self.byteDim = byteDim
        self.midDim = midDim
        self.macroDim = macroDim

        let bScale = Float(1.0 / sqrt(Double(byteDim)))
        let mScale = Float(1.0 / sqrt(Double(midDim)))
        let macroScale = Float(1.0 / sqrt(Double(macroDim)))

        // 1. Embedding
        self.embedding = MLXRandom.normal([vocabSize, byteDim]) * bScale

        // 2. Level 1: Byte Recurrence & Early Head
        self.wA_byte = MLXRandom.normal([byteDim, byteDim]) * bScale
        self.bA_byte = MLXArray([Float](repeating: 2.0, count: byteDim))
        self.wB_byte = MLXRandom.normal([byteDim, byteDim]) * bScale
        self.bB_byte = MLXArray.zeros([byteDim])
        self.earlyOut = MLXRandom.normal([byteDim, vocabSize]) * (bScale * 0.05)
        self.earlyBias = MLXArray.zeros([vocabSize])

        // 3. Level 2: Sub-Word Pathway & Router
        self.wRouter = MLXRandom.normal([byteDim, 1]) * bScale
        self.bRouter = MLXArray([Float(-0.5)])
        self.wMid = MLXRandom.normal([byteDim * 2, midDim]) * bScale
        self.bMid = MLXArray.zeros([midDim])
        self.wMidRec = MLXRandom.normal([midDim, midDim]) * mScale
        self.bMidRec = MLXArray.zeros([midDim])

        // 4. Level 3: Deep Macro Pathway
        self.wMacroIn = MLXRandom.normal([midDim, macroDim]) * mScale
        self.bMacroIn = MLXArray.zeros([macroDim])
        self.wMacroRec = MLXRandom.normal([macroDim, macroDim]) * macroScale
        self.bMacroRec = MLXArray.zeros([macroDim])

        // 5. Fusion & Calibrated Logit Head
        let fusedDim = byteDim + midDim + macroDim
        let fusedScale = Float(1.0 / sqrt(Double(fusedDim)))
        self.wFusion = MLXRandom.normal([fusedDim, macroDim]) * fusedScale
        self.bFusion = MLXArray.zeros([macroDim])
        self.lnGamma = MLXArray.ones([macroDim])
        self.lnBeta = MLXArray.zeros([macroDim])
        self.wOut = MLXRandom.normal([macroDim, vocabSize]) * (macroScale * 0.05)
        self.bOut = MLXArray.zeros([vocabSize])
    }

    public var trainableParameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "embedding": embedding,
                "wA_byte": wA_byte, "bA_byte": bA_byte,
                "wB_byte": wB_byte, "bB_byte": bB_byte,
                "earlyOut": earlyOut, "earlyBias": earlyBias,
                "wRouter": wRouter, "bRouter": bRouter,
                "wMid": wMid, "bMid": bMid,
                "wMidRec": wMidRec, "bMidRec": bMidRec,
                "wMacroIn": wMacroIn, "bMacroIn": bMacroIn,
                "wMacroRec": wMacroRec, "bMacroRec": bMacroRec,
                "wFusion": wFusion, "bFusion": bFusion,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wOut": wOut, "bOut": bOut
            ]
        }
        set {
            if let v = newValue["embedding"]  { embedding = v }
            if let v = newValue["wA_byte"]    { wA_byte = v }
            if let v = newValue["bA_byte"]    { bA_byte = v }
            if let v = newValue["wB_byte"]    { wB_byte = v }
            if let v = newValue["bB_byte"]    { bB_byte = v }
            if let v = newValue["earlyOut"]   { earlyOut = v }
            if let v = newValue["earlyBias"]  { earlyBias = v }
            if let v = newValue["wRouter"]    { wRouter = v }
            if let v = newValue["bRouter"]    { bRouter = v }
            if let v = newValue["wMid"]       { wMid = v }
            if let v = newValue["bMid"]       { bMid = v }
            if let v = newValue["wMidRec"]    { wMidRec = v }
            if let v = newValue["bMidRec"]    { bMidRec = v }
            if let v = newValue["wMacroIn"]   { wMacroIn = v }
            if let v = newValue["bMacroIn"]   { bMacroIn = v }
            if let v = newValue["wMacroRec"]  { wMacroRec = v }
            if let v = newValue["bMacroRec"]  { bMacroRec = v }
            if let v = newValue["wFusion"]    { wFusion = v }
            if let v = newValue["bFusion"]    { bFusion = v }
            if let v = newValue["lnGamma"]    { lnGamma = v }
            if let v = newValue["lnBeta"]     { lnBeta = v }
            if let v = newValue["wOut"]       { wOut = v }
            if let v = newValue["bOut"]       { bOut = v }
        }
    }

    /// Single sequential step with dynamic uncertainty-guided early exit.
    public func forwardStep(
        tokenID: Int32,
        previousState: HierarchicalStateV3?,
        confidenceThreshold: Float = 1.5 // Entropy threshold in nats
    ) -> (logits: MLXArray, newState: HierarchicalStateV3, didEarlyExit: Bool, entropy: Float) {
        let x = embedding[Int(tokenID)].reshaped([1, byteDim])

        let sBytePrev = previousState?.byteState ?? MLXArray.zeros([1, byteDim])
        let sMidPrev = previousState?.midState ?? MLXArray.zeros([1, midDim])
        let sMacroPrev = previousState?.macroState ?? MLXArray.zeros([1, macroDim])

        // Level 1: Byte Recurrence
        let a_byte = sigmoid(matmul(x, wA_byte) + bA_byte)
        let b_byte = matmul(x, wB_byte) + bB_byte
        let s_byte = (a_byte * sBytePrev) + b_byte

        // Early Exit Probe
        let earlyLogits = matmul(s_byte, earlyOut) + earlyBias
        let probs = softmax(earlyLogits, axis: -1)
        eval(probs)

        // Compute Shannon entropy H(p) = -Σ p ln(p)
        let logProbs = log(probs + MLXArray(Float(1e-8)))
        let entropyArr = -(probs * logProbs).sum()
        eval(entropyArr)
        let entropyVal = entropyArr.item(Float.self)

        if entropyVal < confidenceThreshold {
            // Highly confident: early exit directly from fast pathway!
            let newState = HierarchicalStateV3(byte: s_byte, mid: sMidPrev, macro: sMacroPrev)
            return (logits: earlyLogits, newState: newState, didEarlyExit: true, entropy: entropyVal)
        }

        // Deep Pathway: Activate Level 2 & Level 3
        let catByte = concatenated([x, s_byte], axis: -1)
        let routerGate = sigmoid(matmul(s_byte, wRouter) + bRouter)
        let midCandidate = tanh(matmul(catByte, wMid) + bMid) + matmul(sMidPrev, wMidRec) + bMidRec
        let s_mid = (routerGate * midCandidate) + ((MLXArray(Float(1.0)) - routerGate) * sMidPrev)

        let macroCandidate = tanh(matmul(s_mid, wMacroIn) + bMacroIn) + matmul(sMacroPrev, wMacroRec) + bMacroRec
        let s_macro = (routerGate * macroCandidate) + ((MLXArray(Float(1.0)) - routerGate) * sMacroPrev)

        // Multi-Scale Fusion
        let fused = concatenated([s_byte, s_mid, s_macro], axis: -1)
        let h = maximum(matmul(fused, wFusion) + bFusion, MLXArray(Float(0.0)))

        let mean = h.mean(axis: -1, keepDims: true)
        let variance = ((h - mean) * (h - mean)).mean(axis: -1, keepDims: true)
        let normH = ((h - mean) / sqrt(variance + MLXArray(Float(eps)))) * lnGamma + lnBeta

        let deepLogits = matmul(normH, wOut) + bOut
        let newState = HierarchicalStateV3(byte: s_byte, mid: s_mid, macro: s_macro)

        return (logits: deepLogits, newState: newState, didEarlyExit: false, entropy: entropyVal)
    }

    /// Full sequence forward pass with adaptive dynamic routing.
    public func forwardSequence(
        tokens: MLXArray, // [Batch, SeqLen]
        initialState: HierarchicalStateV3? = nil,
        confidenceThreshold: Float = 1.5,
        forceFullDepth: Bool = false,
        isDocumentStart: Bool = false
    ) -> (logits: MLXArray, finalState: HierarchicalStateV3, earlyExitRatio: Float) {
        let B = tokens.shape[0]
        let T = tokens.shape[1]

        var curByte = (isDocumentStart || initialState == nil) ? MLXArray.zeros([B, byteDim]) : initialState!.byteState
        var curMid = (isDocumentStart || initialState == nil) ? MLXArray.zeros([B, midDim]) : initialState!.midState
        var curMacro = (isDocumentStart || initialState == nil) ? MLXArray.zeros([B, macroDim]) : initialState!.macroState

        var stepLogits: [MLXArray] = []
        stepLogits.reserveCapacity(T)
        var earlyCount = 0

        for t in 0..<T {
            let tokT = tokens[0..., t]
            let x_t = embedding[tokT] // [B, byteDim]

            // Level 1: Byte Recurrence
            let a_byte = sigmoid(matmul(x_t, wA_byte) + bA_byte)
            let b_byte = matmul(x_t, wB_byte) + bB_byte
            let s_byte = (a_byte * curByte) + b_byte

            let earlyLogits = matmul(s_byte, earlyOut) + earlyBias

            if !forceFullDepth {
                let probs = softmax(earlyLogits, axis: -1)
                let logP = log(probs + MLXArray(Float(1e-8)))
                let h_t = -(probs * logP).sum(axis: -1)
                eval(h_t)
                let meanH = h_t.mean().item(Float.self)

                if meanH < confidenceThreshold {
                    earlyCount += 1
                    stepLogits.append(earlyLogits.reshaped([B, 1, vocabSize]))
                    curByte = s_byte
                    continue
                }
            }

            // Deep Pathway
            let catByte = concatenated([x_t, s_byte], axis: -1)
            let routerGate = sigmoid(matmul(s_byte, wRouter) + bRouter)
            let midCand = tanh(matmul(catByte, wMid) + bMid) + matmul(curMid, wMidRec) + bMidRec
            let s_mid = (routerGate * midCand) + ((MLXArray(Float(1.0)) - routerGate) * curMid)

            let macroCand = tanh(matmul(s_mid, wMacroIn) + bMacroIn) + matmul(curMacro, wMacroRec) + bMacroRec
            let s_macro = (routerGate * macroCand) + ((MLXArray(Float(1.0)) - routerGate) * curMacro)

            let fused = concatenated([s_byte, s_mid, s_macro], axis: -1)
            let h = maximum(matmul(fused, wFusion) + bFusion, MLXArray(Float(0.0)))
            let mean = h.mean(axis: -1, keepDims: true)
            let variance = ((h - mean) * (h - mean)).mean(axis: -1, keepDims: true)
            let normH = ((h - mean) / sqrt(variance + MLXArray(Float(eps)))) * lnGamma + lnBeta

            let deepLogits = matmul(normH, wOut) + bOut
            stepLogits.append(deepLogits.reshaped([B, 1, vocabSize]))

            curByte = s_byte
            curMid = s_mid
            curMacro = s_macro
        }

        let allLogits = concatenated(stepLogits, axis: 1)
        let finalState = HierarchicalStateV3(byte: curByte, mid: curMid, macro: curMacro)
        let ratio = T > 0 ? (Float(earlyCount) / Float(T)) : 0.0

        return (logits: allLogits, finalState: finalState, earlyExitRatio: ratio)
    }

    /// Evaluates cross-entropy loss over a token sequence chunk [B, T].
    public func loss(
        tokens: MLXArray,
        initialState: HierarchicalStateV3? = nil,
        forceFullDepth: Bool = true,
        isDocumentStart: Bool = false
    ) -> (loss: MLXArray, finalState: HierarchicalStateV3) {
        let T = tokens.shape[1]
        guard T > 1 else {
            return (loss: MLXArray(0.0), finalState: initialState ?? HierarchicalStateV3(byte: MLXArray.zeros([1, byteDim]), mid: MLXArray.zeros([1, midDim]), macro: MLXArray.zeros([1, macroDim])))
        }

        let inputs = tokens[0..., 0..<(T - 1)]
        let targets = tokens[0..., 1..<T]

        let (logits, nextState, _) = forwardSequence(tokens: inputs, initialState: initialState, forceFullDepth: forceFullDepth, isDocumentStart: isDocumentStart)

        let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
        let targetsExpanded = expandedDimensions(targets, axis: -1)
        let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
        let lossVal = -mean(targetLogProbs)

        return (loss: lossVal, finalState: nextState)
    }

    /// Benchmarks computational efficiency and measured GPU runtime ms between adaptive vs full-depth execution.
    public func benchmarkEfficiency(
        tokens: [Int],
        chunkLength: Int = 64,
        confidenceThreshold: Float = 1.5
    ) -> HierarchicalEfficiencyReport {
        let inArr = MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count])

        // 1. Full Depth Execution
        let t0_full = DispatchTime.now()
        let (logitsFull, _, _) = forwardSequence(tokens: inArr, confidenceThreshold: confidenceThreshold, forceFullDepth: true)
        eval(logitsFull)
        let durFull = Double(DispatchTime.now().uptimeNanoseconds - t0_full.uptimeNanoseconds) / 1e6 // ms

        // 2. Adaptive Conditional Execution
        let t0_adapt = DispatchTime.now()
        let (logitsAdapt, _, earlyRatio) = forwardSequence(tokens: inArr, confidenceThreshold: confidenceThreshold, forceFullDepth: false)
        eval(logitsAdapt)
        let durAdapt = Double(DispatchTime.now().uptimeNanoseconds - t0_adapt.uptimeNanoseconds) / 1e6 // ms

        let earlyExits = Int(Float(tokens.count) * earlyRatio)
        let speedup = durAdapt > 0 ? Float(durFull / durAdapt) : 1.0

        let (lossF, _) = loss(tokens: inArr, forceFullDepth: true)
        let (lossA, _) = loss(tokens: inArr, forceFullDepth: false)
        eval(lossF, lossA)

        return HierarchicalEfficiencyReport(
            totalTokens: tokens.count,
            earlyExits: earlyExits,
            earlyExitPercentage: earlyRatio * 100.0,
            fullDepthRuntimeMs: durFull,
            adaptiveRuntimeMs: durAdapt,
            speedupRatio: speedup,
            meanEntropy: confidenceThreshold,
            fullDepthLoss: lossF.item(Float.self),
            adaptiveLoss: lossA.item(Float.self)
        )
    }
}
