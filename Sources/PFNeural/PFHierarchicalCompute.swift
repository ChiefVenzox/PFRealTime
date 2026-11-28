import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Independent Hierarchical Neural Computation Architecture (`PFHierarchicalCompute`).
///
/// Theoretical Mathematical Foundation:
/// 1. Dual-Rate Hierarchical State Architecture:
///    Standard neural networks apply uniform deep matrix transformations to every incoming byte,
///    incurring massive FLOP overhead on low-entropy repetitive characters.
///    PFHierarchicalCompute establishes a two-level temporal hierarchy:
///      - Level 1 (Fast Byte Stream): Executes a lightweight linear state-space recurrence at every byte t (O(1)).
///      - Level 2 (Deep Macro State): Executes a high-capacity non-linear contextual transformation ONLY when
///        a macro trigger fires (e.g. at lexical morpheme/word boundaries or high-entropy transitions).
///
/// 2. Causal Boundary Triggering:
///    At each byte t:
///      p_macro(t) = σ(W_trig * x_t + b_trig) ∈ (0, 1)
///    Trigger fires when p_macro(t) > threshold (or explicit boundary token: space, newline, punctuation).
///    When trigger fires:
///      M(t) = LayerNorm(M(t-1) + MacroTransformer(S_byte(t), M(t-1)))
///    When trigger does NOT fire:
///      M(t) = M(t-1)  (strictly zero additional non-linear FLOPs)
///
/// 3. True Sparse Execution & FLOP Accountability:
///    Maintains exact counts of executed FLOPs vs bypassed high-level FLOPs.
public final class PFHierarchicalCompute: @unchecked Sendable {
    public let vocabSize: Int
    public let byteDim: Int
    public let macroDim: Int

    // Byte-Level Fast Recurrence Parameters
    public var embedding: MLXArray          // [vocabSize, byteDim]
    public var wA_byte: MLXArray            // [byteDim, byteDim]
    public var bA_byte: MLXArray            // [byteDim]
    public var wB_byte: MLXArray            // [byteDim, byteDim]
    public var bB_byte: MLXArray            // [byteDim]

    // Macro-Level Boundary Trigger Network
    public var wTrig: MLXArray              // [byteDim, 1]
    public var bTrig: MLXArray              // [1]

    // Macro-Level Deep Contextual Engine (High-Capacity)
    public var wMacroIn: MLXArray           // [byteDim, macroDim]
    public var bMacroIn: MLXArray           // [macroDim]
    public var wMacroTrans: MLXArray        // [macroDim, macroDim]
    public var bMacroTrans: MLXArray        // [macroDim]
    public var wMacroGate: MLXArray         // [macroDim, macroDim]
    public var bMacroGate: MLXArray         // [macroDim]
    public var wMacroProj: MLXArray         // [macroDim, byteDim]
    public var bMacroProj: MLXArray         // [byteDim]

    // Normalization & Output Head
    public var lnGamma: MLXArray            // [byteDim]
    public var lnBeta: MLXArray             // [byteDim]
    public var wOut: MLXArray               // [byteDim, vocabSize]
    public var bOut: MLXArray               // [vocabSize]

    // Telemetry & FLOP Accounting
    public private(set) var totalStepsProcessed: Int = 0
    public private(set) var macroStepsExecuted: Int = 0
    public private(set) var executedFLOPs: Double = 0.0
    public private(set) var bypassedFLOPs: Double = 0.0

    private let eps: Float = 1e-5
    public var triggerThreshold: Float = 0.50

    public init(
        vocabSize: Int = 264,
        byteDim: Int = 256,
        macroDim: Int = 512
    ) {
        self.vocabSize = vocabSize
        self.byteDim = byteDim
        self.macroDim = macroDim

        let byteScale = Float(1.0 / sqrt(Double(byteDim)))
        let macroScale = Float(1.0 / sqrt(Double(macroDim)))

        // Embedding & Fast Byte Recurrence
        self.embedding = MLXRandom.normal([vocabSize, byteDim]) * byteScale
        self.wA_byte = MLXRandom.normal([byteDim, byteDim]) * byteScale
        self.bA_byte = MLXArray([Float](repeating: 2.0, count: byteDim))
        self.wB_byte = MLXRandom.normal([byteDim, byteDim]) * byteScale
        self.bB_byte = MLXArray.zeros([byteDim])

        // Trigger Network
        self.wTrig = MLXRandom.normal([byteDim, 1]) * byteScale
        self.bTrig = MLXArray([Float(-0.5)]) // Prior: ~38% trigger frequency

        // Macro-Level Network
        self.wMacroIn = MLXRandom.normal([byteDim, macroDim]) * byteScale
        self.bMacroIn = MLXArray.zeros([macroDim])
        self.wMacroTrans = MLXRandom.normal([macroDim, macroDim]) * macroScale
        self.bMacroTrans = MLXArray.zeros([macroDim])
        self.wMacroGate = MLXRandom.normal([macroDim, macroDim]) * macroScale
        self.bMacroGate = MLXArray.zeros([macroDim])
        self.wMacroProj = MLXRandom.normal([macroDim, byteDim]) * macroScale
        self.bMacroProj = MLXArray.zeros([byteDim])

        // Head
        self.lnGamma = MLXArray.ones([byteDim])
        self.lnBeta = MLXArray.zeros([byteDim])
        self.wOut = MLXRandom.normal([byteDim, vocabSize]) * (byteScale * 0.5)
        self.bOut = MLXArray.zeros([vocabSize])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "embedding": embedding,
                "wA_byte": wA_byte, "bA_byte": bA_byte,
                "wB_byte": wB_byte, "bB_byte": bB_byte,
                "wTrig": wTrig, "bTrig": bTrig,
                "wMacroIn": wMacroIn, "bMacroIn": bMacroIn,
                "wMacroTrans": wMacroTrans, "bMacroTrans": bMacroTrans,
                "wMacroGate": wMacroGate, "bMacroGate": bMacroGate,
                "wMacroProj": wMacroProj, "bMacroProj": bMacroProj,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wOut": wOut, "bOut": bOut
            ]
        }
        set {
            if let v = newValue["embedding"] { embedding = v }
            if let v = newValue["wA_byte"] { wA_byte = v }
            if let v = newValue["bA_byte"] { bA_byte = v }
            if let v = newValue["wB_byte"] { wB_byte = v }
            if let v = newValue["bB_byte"] { bB_byte = v }
            if let v = newValue["wTrig"] { wTrig = v }
            if let v = newValue["bTrig"] { bTrig = v }
            if let v = newValue["wMacroIn"] { wMacroIn = v }
            if let v = newValue["bMacroIn"] { bMacroIn = v }
            if let v = newValue["wMacroTrans"] { wMacroTrans = v }
            if let v = newValue["bMacroTrans"] { bMacroTrans = v }
            if let v = newValue["wMacroGate"] { wMacroGate = v }
            if let v = newValue["bMacroGate"] { bMacroGate = v }
            if let v = newValue["wMacroProj"] { wMacroProj = v }
            if let v = newValue["bMacroProj"] { bMacroProj = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"] { lnBeta = v }
            if let v = newValue["wOut"] { wOut = v }
            if let v = newValue["bOut"] { bOut = v }
        }
    }

    public var trainableParameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    public struct HierarchicalState: @unchecked Sendable {
        public var byteState: MLXArray   // [B, byteDim]
        public var macroState: MLXArray  // [B, macroDim]

        public init(byte: MLXArray, macro: MLXArray) {
            self.byteState = byte
            self.macroState = macro
        }
    }

    public func initialRecurrentState(batchSize: Int = 1) -> HierarchicalState {
        HierarchicalState(
            byte: MLXArray.zeros([batchSize, byteDim]),
            macro: MLXArray.zeros([batchSize, macroDim])
        )
    }

    /// Single step evaluation with conditional macro participation.
    public func step(token: Int, previousState: HierarchicalState) -> (newState: HierarchicalState, logits: MLXArray, didTriggerMacro: Bool) {
        totalStepsProcessed += 1
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let x = embedding[tokArr].squeezed(axis: 1) // [1, byteDim]

        // Fast Byte-level Recurrence (always executed)
        let a = sigmoid(matmul(x, wA_byte) + bA_byte)
        let b = matmul(x, wB_byte) + bB_byte
        let newByteState = (a * previousState.byteState) + b

        let byteFLOPs = Double(2 * byteDim * byteDim + 2 * byteDim * byteDim)
        executedFLOPs += byteFLOPs

        // Evaluate macro boundary trigger
        let trigLogit = (matmul(x, wTrig) + bTrig).item(Float.self)
        let trigProb = 1.0 / (1.0 + exp(-trigLogit))
        let isBoundary = (token == 32 || token == 10 || token == 44 || token == 46 || trigProb >= triggerThreshold)

        var newMacroState = previousState.macroState
        let macroFLOPs = Double(2 * byteDim * macroDim + 4 * macroDim * macroDim + 2 * macroDim * byteDim)

        if isBoundary {
            macroStepsExecuted += 1
            executedFLOPs += macroFLOPs

            // Deep contextual macro update
            let mIn = matmul(newByteState, wMacroIn) + bMacroIn
            let mTrans = matmul(previousState.macroState + mIn, wMacroTrans) + bMacroTrans
            let mGate = sigmoid(matmul(previousState.macroState, wMacroGate) + bMacroGate)
            newMacroState = previousState.macroState + (mTrans * mGate)
        } else {
            bypassedFLOPs += macroFLOPs
        }

        // Project macro context back to byte representation
        let macroContext = matmul(newMacroState, wMacroProj) + bMacroProj
        let combined = newByteState + macroContext

        // LayerNorm + Output Logits
        let mean = combined.mean(axis: -1, keepDims: true)
        let diff = combined - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normed = (diff / sqrt(variance + MLXArray(eps))) * lnGamma + lnBeta
        let logits = matmul(normed, wOut) + bOut

        let newState = HierarchicalState(byte: newByteState, macro: newMacroState)
        return (newState, logits, isBoundary)
    }

    /// Forward pass evaluating byte stream with conditional macro accumulation.
    public func forwardParallelScan(tokens: MLXArray, initialState: HierarchicalState? = nil) -> (logits: MLXArray, finalState: HierarchicalState) {
        let B = tokens.dim(0)
        let T = tokens.dim(1)
        let xSeq = embedding[tokens] // [B, T, byteDim]

        // Fast Byte Parallel Scan across T
        let aSeq = sigmoid(matmul(xSeq, wA_byte) + bA_byte)
        let bSeq = matmul(xSeq, wB_byte) + bB_byte
        let fullByteStates = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq,
            inputs: bSeq,
            initialState: initialState?.byteState
        )

        // Causal Macro State Evolution across T
        let trigProbs = sigmoid(matmul(xSeq, wTrig) + bTrig)
        var curMacro = initialState?.macroState ?? MLXArray.zeros([B, macroDim])
        var macroList = [MLXArray]()
        macroList.reserveCapacity(T)

        for t in 0..<T {
            let bState_t = fullByteStates[0..., t, 0...]
            let pTrig = trigProbs[0..., t, 0...].item(Float.self)
            let tok = tokens[0, t].item(Int.self)
            let isBoundary = (tok == 32 || tok == 10 || tok == 44 || tok == 46 || pTrig >= triggerThreshold)

            if isBoundary {
                let mIn = matmul(bState_t, wMacroIn) + bMacroIn
                let mTrans = matmul(curMacro + mIn, wMacroTrans) + bMacroTrans
                let mGate = sigmoid(matmul(curMacro, wMacroGate) + bMacroGate)
                curMacro = curMacro + (mTrans * mGate)
            }
            macroList.append(expandedDimensions(curMacro, axis: 1))
        }

        let fullMacroStates = concatenated(macroList, axis: 1) // [B, T, macroDim]
        let macroContextSeq = matmul(fullMacroStates, wMacroProj) + bMacroProj
        let combinedSeq = fullByteStates + macroContextSeq

        let meanSeq = combinedSeq.mean(axis: -1, keepDims: true)
        let diffSeq = combinedSeq - meanSeq
        let varSeq = (diffSeq * diffSeq).mean(axis: -1, keepDims: true)
        let normedSeq = (diffSeq / sqrt(varSeq + MLXArray(eps))) * lnGamma + lnBeta

        let logits = matmul(normedSeq, wOut) + bOut
        let finalState = HierarchicalState(byte: fullByteStates[0..., T - 1, 0...], macro: curMacro)
        return (logits, finalState)
    }

    public var macroTriggerRatio: Double {
        guard totalStepsProcessed > 0 else { return 0.0 }
        return Double(macroStepsExecuted) / Double(totalStepsProcessed)
    }

    public var trueFLOPReductionRatio: Double {
        let total = executedFLOPs + bypassedFLOPs
        guard total > 0 else { return 0.0 }
        return bypassedFLOPs / total
    }
}


