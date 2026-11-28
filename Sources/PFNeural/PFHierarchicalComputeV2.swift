import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// PFHierarchicalComputeV2: Three-Level Hierarchical Conditional Neural Architecture.
/// Level 1: Continuous Byte-Level Linear Recurrence (D_byte = 128) - runs every byte.
/// Level 2: Sub-Word Intermediate Representation (D_mid = 256) with differentiable boundary detector.
/// Level 3: Contextual Macro State (D_macro = 512) - evaluated conditionally when boundary triggers.
public final class PFHierarchicalComputeV2: @unchecked Sendable {
    public let vocabSize: Int
    public let byteDim: Int
    public let midDim: Int
    public let macroDim: Int

    // Embedding table
    public var embedding: MLXArray // [vocabSize, byteDim]

    // Level 1: Byte-level recurrence (D_byte = 128)
    public var wA_byte: MLXArray   // [byteDim, byteDim]
    public var bA_byte: MLXArray   // [byteDim]
    public var wB_byte: MLXArray   // [byteDim, byteDim]
    public var bB_byte: MLXArray   // [byteDim]

    // Level 2: Intermediate state & Differentiable Boundary Detector
    public var wBound: MLXArray    // [byteDim, 1]
    public var bBound: MLXArray    // [1]
    public var wMid: MLXArray      // [byteDim + byteDim, midDim]
    public var bMid: MLXArray      // [midDim]
    public var wMidRec: MLXArray   // [midDim, midDim]
    public var bMidRec: MLXArray   // [midDim]

    // Level 3: Macro Contextual State (D_macro = 512)
    public var wMacroIn: MLXArray  // [midDim, macroDim]
    public var bMacroIn: MLXArray  // [macroDim]
    public var wMacroRec: MLXArray // [macroDim, macroDim]
    public var bMacroRec: MLXArray // [macroDim]

    // Multi-scale fusion, LayerNorm, and calibrated logits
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

        // 2. Level 1: Byte Recurrence
        self.wA_byte = MLXRandom.normal([byteDim, byteDim]) * bScale
        self.bA_byte = MLXArray([Float](repeating: 2.0, count: byteDim))
        self.wB_byte = MLXRandom.normal([byteDim, byteDim]) * bScale
        self.bB_byte = MLXArray.zeros([byteDim])

        // 3. Level 2: Boundary Detector & Intermediate State
        self.wBound = MLXRandom.normal([byteDim, 1]) * bScale
        self.bBound = MLXArray([Float(-0.5)]) // Slight negative bias for boundary sparsity
        self.wMid = MLXRandom.normal([byteDim * 2, midDim]) * bScale
        self.bMid = MLXArray.zeros([midDim])
        self.wMidRec = MLXRandom.normal([midDim, midDim]) * mScale
        self.bMidRec = MLXArray.zeros([midDim])

        // 4. Level 3: Macro State
        self.wMacroIn = MLXRandom.normal([midDim, macroDim]) * mScale
        self.bMacroIn = MLXArray.zeros([macroDim])
        self.wMacroRec = MLXRandom.normal([macroDim, macroDim]) * macroScale
        self.bMacroRec = MLXArray.zeros([macroDim])

        // 5. Output Fusion & Calibrated Logits
        let fusedTotal = byteDim + midDim + macroDim
        let fusedScale = Float(1.0 / sqrt(Double(fusedTotal)))
        self.wFusion = MLXRandom.normal([fusedTotal, macroDim]) * fusedScale
        self.bFusion = MLXArray.zeros([macroDim])
        self.lnGamma = MLXArray.ones([macroDim])
        self.lnBeta = MLXArray.zeros([macroDim])
        self.wOut = MLXRandom.normal([macroDim, vocabSize]) * (macroScale * 0.05)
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
                "wA_byte": wA_byte, "bA_byte": bA_byte,
                "wB_byte": wB_byte, "bB_byte": bB_byte,
                "wBound": wBound, "bBound": bBound,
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
            if let v = newValue["embedding"]   { embedding = v }
            if let v = newValue["wA_byte"]     { wA_byte = v }
            if let v = newValue["bA_byte"]     { bA_byte = v }
            if let v = newValue["wB_byte"]     { wB_byte = v }
            if let v = newValue["bB_byte"]     { bB_byte = v }
            if let v = newValue["wBound"]      { wBound = v }
            if let v = newValue["bBound"]      { bBound = v }
            if let v = newValue["wMid"]        { wMid = v }
            if let v = newValue["bMid"]        { bMid = v }
            if let v = newValue["wMidRec"]     { wMidRec = v }
            if let v = newValue["bMidRec"]     { bMidRec = v }
            if let v = newValue["wMacroIn"]    { wMacroIn = v }
            if let v = newValue["bMacroIn"]    { bMacroIn = v }
            if let v = newValue["wMacroRec"]   { wMacroRec = v }
            if let v = newValue["bMacroRec"]   { bMacroRec = v }
            if let v = newValue["wFusion"]     { wFusion = v }
            if let v = newValue["bFusion"]     { bFusion = v }
            if let v = newValue["lnGamma"]     { lnGamma = v }
            if let v = newValue["lnBeta"]      { lnBeta = v }
            if let v = newValue["wOut"]        { wOut = v }
            if let v = newValue["bOut"]        { bOut = v }
        }
    }

    public struct HierarchicalStateV2: @unchecked Sendable {
        public var byteState: MLXArray  // [B, byteDim]
        public var midState: MLXArray   // [B, midDim]
        public var macroState: MLXArray // [B, macroDim]

        public init(byte: MLXArray, mid: MLXArray, macro: MLXArray) {
            self.byteState = byte
            self.midState = mid
            self.macroState = macro
        }
    }

    public func initialRecurrentState(batchSize: Int = 1) -> HierarchicalStateV2 {
        HierarchicalStateV2(
            byte: MLXArray.zeros([batchSize, byteDim]),
            mid: MLXArray.zeros([batchSize, midDim]),
            macro: MLXArray.zeros([batchSize, macroDim])
        )
    }

    /// Single O(1) step execution with 3-level conditional updates.
    public func step(
        token: Int,
        previousState: HierarchicalStateV2
    ) -> (newState: HierarchicalStateV2, logits: MLXArray, boundaryProb: Float, macroExecuted: Bool) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let x = embedding[tokArr].squeezed(axis: 1) // [1, byteDim]

        // 1. Level 1: Byte Recurrence (always executed)
        let a_b = sigmoid(matmul(x, wA_byte) + bA_byte)
        let b_b = matmul(x, wB_byte) + bB_byte
        let nextByte = (a_b * previousState.byteState) + b_b

        // 2. Level 2: Intermediate Boundary Detection
        let boundProbArr = sigmoid(matmul(x, wBound) + bBound) // [1, 1]
        let boundProb = boundProbArr.item(Float.self)
        let isLexicalBoundary = (token == 32 || token == 10 || token == 9 || token == 44 || token == 46)
        let triggerMacro = (boundProb >= 0.50 || isLexicalBoundary)

        // Intermediate Sub-Word State Update
        let xMidIn = concatenated([x, nextByte], axis: -1) // [1, byteDim*2]
        let midCandidate = tanh(matmul(xMidIn, wMid) + bMid + matmul(previousState.midState, wMidRec) + bMidRec)
        let nextMid = triggerMacro ? midCandidate : (0.85 * previousState.midState + 0.15 * midCandidate)

        // 3. Level 3: Macro Contextual State Update (conditionally executed)
        var nextMacro = previousState.macroState
        if triggerMacro {
            let macroCandidate = tanh(matmul(nextMid, wMacroIn) + bMacroIn + matmul(previousState.macroState, wMacroRec) + bMacroRec)
            nextMacro = macroCandidate
        }

        let newState = HierarchicalStateV2(byte: nextByte, mid: nextMid, macro: nextMacro)

        // 4. Output Fusion & Logits
        let fused = concatenated([nextByte, nextMid, nextMacro], axis: -1)
        let proj = maximum(matmul(fused, wFusion) + bFusion, MLXArray(Float(0.0)))
        let mean = proj.mean(axis: -1, keepDims: true)
        let variance = ((proj - mean) * (proj - mean)).mean(axis: -1, keepDims: true)
        let normed = (proj - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (newState, logits, boundProb, triggerMacro)
    }

    /// Parallel scan forward pass with differentiable boundary computation.
    public func forwardParallelScan(
        tokens: MLXArray,
        initialState: HierarchicalStateV2? = nil
    ) -> (logits: MLXArray, finalState: HierarchicalStateV2, boundaryProbabilities: MLXArray) {
        let inputTokens = (tokens.ndim == 1) ? expandedDimensions(tokens, axis: 0) : tokens
        let B = inputTokens.dim(0)
        let T = inputTokens.dim(1)
        let xSeq = embedding[inputTokens] // [B, T, byteDim]

        // 1. Level 1: Byte-level Parallel Prefix Scan
        let aSeq = sigmoid(matmul(xSeq, wA_byte) + bA_byte)
        let bSeq = matmul(xSeq, wB_byte) + bB_byte
        let byteStates = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq,
            inputs: bSeq,
            initialState: initialState?.byteState
        )

        // 2. Level 2: Differentiable Boundary Probabilities
        let boundLogits = matmul(xSeq, wBound) + bBound // [B, T, 1]
        let boundProbs = sigmoid(boundLogits)            // [B, T, 1]

        // Intermediate Sub-Word Representation
        let midIn = concatenated([xSeq, byteStates], axis: -1) // [B, T, 2*byteDim]
        let midFeatures = tanh(matmul(midIn, wMid) + bMid)

        // Soft Gating for differentiable end-to-end training
        let gateBroadcast = broadcast(boundProbs, to: [B, T, midDim])
        let midGated = midFeatures * gateBroadcast

        // 3. Level 3: Macro Contextual Representation
        let macroFeatures = tanh(matmul(midGated, wMacroIn) + bMacroIn)
        let macroBroadcast = broadcast(boundProbs, to: [B, T, macroDim])
        let macroGated = macroFeatures * macroBroadcast

        let finalHierarchicalState = HierarchicalStateV2(
            byte: byteStates[0..., T - 1, 0...],
            mid: midGated[0..., T - 1, 0...],
            macro: macroGated[0..., T - 1, 0...]
        )

        // 4. Output Fusion
        let fusedSeq = concatenated([byteStates, midGated, macroGated], axis: -1)
        let proj = maximum(matmul(fusedSeq, wFusion) + bFusion, MLXArray(Float(0.0)))
        let mean = proj.mean(axis: -1, keepDims: true)
        let variance = ((proj - mean) * (proj - mean)).mean(axis: -1, keepDims: true)
        let normed = (proj - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (logits, finalHierarchicalState, boundProbs)
    }
}
