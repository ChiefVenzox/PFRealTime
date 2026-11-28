import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Architecture ablation configuration to verify the empirical contribution of each subsystem.
public enum UnifiedArchitectureAblation: String, Codable, Sendable, CaseIterable {
    case unifiedBaseline = "unified_baseline"
    case baselineWithMemory = "baseline_with_memory"
    case baselineWithHierarchical = "baseline_with_hierarchical"
    case baselineWithPlasticity = "baseline_with_plasticity"
    case fullyIntegrated = "fully_integrated"
}

/// General protocol for differentiable neural modules parameterized by MLXArray dictionary.
public protocol MLXArrayModeling: AnyObject, Sendable {
    var parameters: [String: MLXArray] { get set }
    var parameterCount: Int { get }
}

/// Polymorphic unified architecture interface shared by PFUnifiedNeuralArchitectureV1 (~874K)
/// and PFUnifiedNeuralArchitectureV2_10M (~10.13M) for training, inference, probing, and persistence.
public protocol PFUnifiedArchitectureModeling: MLXArrayModeling {
    var architectureIdentifier: String { get }
    var vocabSize: Int { get }
    func resetOpaqueState(batchSize: Int) -> [String: MLXArray]
    func detachOpaqueState(_ state: [String: MLXArray]) -> [String: MLXArray]
    func forwardStepOpaque(
        tokenID: Int32,
        state: [String: MLXArray]?,
        allowEarlyExit: Bool
    ) -> (logits: MLXArray, nextState: [String: MLXArray], exitStage: Int, entropy: Float, hiddenSummary: MLXArray)
    func forwardSequenceOpaque(
        tokens: MLXArray,
        initialState: [String: MLXArray]?,
        isDocumentStart: Bool
    ) -> (logits: MLXArray, finalState: [String: MLXArray])
    func lossOpaque(
        tokens: MLXArray,
        lossMask: MLXArray?,
        initialState: [String: MLXArray]?,
        isDocumentStart: Bool
    ) -> (loss: MLXArray, finalState: [String: MLXArray])
}

/// PFUnifiedNeuralArchitectureV1: Phase 21 Flagship End-to-End Neural Intelligence Architecture.
/// Integrates:
/// 1. Tokenizer-free 264-symbol byte embedding.
/// 2. Multi-stage hierarchical representation (Stage 1 -> Stage 2 -> Stage 3).
/// 3. PFAdaptiveMemoryV5 (4-timescale temporal recurrence + Associative Matrix Memory M_t).
/// 4. Prediction entropy-guided dynamic early-exit routing (threshold τ_exit ≤ 1.20 nats).
/// 5. Calibrated output projection head with bounded initial variance (σ² ≤ 0.15).
/// 6. Document-boundary clean reset (token 258 = <DOC_RESET>).
/// 7. Full differentiability supporting EWC synaptic consolidation and mixed precision.
public final class PFUnifiedNeuralArchitectureV1: PFUnifiedArchitectureModeling, @unchecked Sendable {
    public let architectureIdentifier: String = "PFUnifiedNeuralArchitectureV1"
    public let vocabSize: Int
    public let embeddingDim: Int
    public let stage1Dim: Int
    public let stage2Dim: Int
    public let stage3Dim: Int
    public let ablation: UnifiedArchitectureAblation

    // Submodules
    public var embedding: MLXArray // [vocabSize, embeddingDim]
    public var memoryV5: PFAdaptiveMemoryV5

    // Hierarchical Projections between stages
    public var wStage1: MLXArray   // [embeddingDim, stage1Dim]
    public var bStage1: MLXArray   // [stage1Dim]
    public var wStage1To2: MLXArray // [stage1Dim, stage2Dim]
    public var bStage1To2: MLXArray // [stage2Dim]
    public var wStage2To3: MLXArray // [stage2Dim, stage3Dim]
    public var bStage2To3: MLXArray // [stage3Dim]

    // Early-Exit Prediction Heads
    public var wExitStage1: MLXArray // [stage1Dim, vocabSize]
    public var bExitStage1: MLXArray // [vocabSize]
    public var wExitStage2: MLXArray // [stage2Dim, vocabSize]
    public var bExitStage2: MLXArray // [vocabSize]

    // Final Stage LayerNorm + Calibrated Output Head
    public var lnGamma: MLXArray     // [stage3Dim + memoryV5.stateDim]
    public var lnBeta: MLXArray      // [stage3Dim + memoryV5.stateDim]
    public var wFinalOut: MLXArray   // [stage3Dim + memoryV5.stateDim, vocabSize]
    public var bFinalOut: MLXArray   // [vocabSize]

    public var earlyExitThreshold: Float = 1.20 // nats
    private let eps: Float = 1e-5

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 256,
        stage1Dim: Int = 192,
        stage2Dim: Int = 288,
        stage3Dim: Int = 384,
        ablation: UnifiedArchitectureAblation = .fullyIntegrated
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.stage1Dim = stage1Dim
        self.stage2Dim = stage2Dim
        self.stage3Dim = stage3Dim
        self.ablation = ablation

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let s1Scale = Float(1.0 / sqrt(Double(stage1Dim)))
        let s2Scale = Float(1.0 / sqrt(Double(stage2Dim)))
        let s3Scale = Float(1.0 / sqrt(Double(stage3Dim)))

        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * embScale
        self.memoryV5 = PFAdaptiveMemoryV5(
            embeddingDim: embeddingDim,
            fastDim: 64,
            midDim: 64,
            slowDim: 64,
            ultraDim: 64,
            keyDim: 64,
            valDim: 64
        )

        // Hierarchical stage projections
        self.wStage1 = MLXRandom.normal([embeddingDim, stage1Dim]) * embScale
        self.bStage1 = MLXArray.zeros([stage1Dim])
        self.wStage1To2 = MLXRandom.normal([stage1Dim, stage2Dim]) * s1Scale
        self.bStage1To2 = MLXArray.zeros([stage2Dim])
        self.wStage2To3 = MLXRandom.normal([stage2Dim, stage3Dim]) * s2Scale
        self.bStage2To3 = MLXArray.zeros([stage3Dim])

        // Early Exit Heads (scaled small to avoid initial saturation)
        self.wExitStage1 = MLXRandom.normal([stage1Dim, vocabSize]) * (s1Scale * 0.05)
        self.bExitStage1 = MLXArray.zeros([vocabSize])
        self.wExitStage2 = MLXRandom.normal([stage2Dim, vocabSize]) * (s2Scale * 0.05)
        self.bExitStage2 = MLXArray.zeros([vocabSize])

        // Final output head
        let finalInDim = stage3Dim + memoryV5.stateDim
        let finalScale = Float(1.0 / sqrt(Double(finalInDim)))

        self.lnGamma = MLXArray.ones([finalInDim])
        self.lnBeta = MLXArray.zeros([finalInDim])
        // Calibrated initialization: scale by 0.05 / sqrt(D) guarantees initial logit variance <= 0.15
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
                "wExitStage1": wExitStage1, "bExitStage1": bExitStage1,
                "wExitStage2": wExitStage2, "bExitStage2": bExitStage2,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wFinalOut": wFinalOut, "bFinalOut": bFinalOut
            ]
            for (k, v) in memoryV5.parameters {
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
                let subKey = String(k.dropFirst(4))
                memDict[subKey] = v
            }
            if !memDict.isEmpty {
                memoryV5.parameters = memDict
            }
        }
    }

    /// Single inference step with dynamic entropy-guided early exit.
    public func forwardStep(
        tokenID: Int32,
        state: PFAdaptiveMemoryV5.MemoryState?,
        allowEarlyExit: Bool = true
    ) -> (logits: MLXArray, nextState: PFAdaptiveMemoryV5.MemoryState, exitStage: Int, entropy: Float) {
        let x = embedding[Int(tokenID)].reshaped([1, embeddingDim]) // [1, E]
        let curState = state ?? memoryV5.initialMemoryState(batchSize: 1)

        // Stage 1
        let h1 = maximum(matmul(x, wStage1) + bStage1, MLXArray(Float(0.0)))

        if allowEarlyExit && ablation == .fullyIntegrated {
            let logits1 = matmul(h1, wExitStage1) + bExitStage1
            let p1 = softmax(logits1, axis: -1)
            let ent1 = -(p1 * log(p1 + 1e-9)).sum().item(Float.self)
            if ent1 <= earlyExitThreshold {
                return (logits: logits1, nextState: curState, exitStage: 1, entropy: ent1)
            }
        }

        // Stage 2
        let h2 = maximum(matmul(h1, wStage1To2) + bStage1To2, MLXArray(Float(0.0)))

        if allowEarlyExit && ablation == .fullyIntegrated {
            let logits2 = matmul(h2, wExitStage2) + bExitStage2
            let p2 = softmax(logits2, axis: -1)
            let ent2 = -(p2 * log(p2 + 1e-9)).sum().item(Float.self)
            if ent2 <= earlyExitThreshold {
                return (logits: logits2, nextState: curState, exitStage: 2, entropy: ent2)
            }
        }

        // Stage 3 & Memory V5 Update
        let h3 = maximum(matmul(h2, wStage2To3) + bStage2To3, MLXArray(Float(0.0)))
        let (memOut, nextMemState) = memoryV5.step(x: x, state: curState)

        let fused = concatenated([h3, memOut], axis: -1) // [1, finalInDim]
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let norm = ((fused - mean) / sqrt(variance + eps)) * lnGamma + lnBeta

        let finalLogits = matmul(norm, wFinalOut) + bFinalOut
        let pFinal = softmax(finalLogits, axis: -1)
        let entFinal = -(pFinal * log(pFinal + 1e-9)).sum().item(Float.self)

        return (logits: finalLogits, nextState: nextMemState, exitStage: 3, entropy: entFinal)
    }

    /// Full differentiable sequence unrolling for training.
    /// Propagates gradients through all hierarchical and recurrent memory stages using GPU-fused input projections.
    public func forwardSequence(
        tokens: MLXArray, // [Batch, SeqLen]
        initialState: PFAdaptiveMemoryV5.MemoryState? = nil,
        isDocumentStart: Bool = false
    ) -> (logits: MLXArray, finalState: PFAdaptiveMemoryV5.MemoryState) {
        let B = tokens.shape[0]

        let startState: PFAdaptiveMemoryV5.MemoryState
        if isDocumentStart || initialState == nil {
            startState = memoryV5.initialMemoryState(batchSize: B)
        } else {
            startState = initialState!
        }

        // Pure GPU document-reset mask (0.0 where token == 258, 1.0 elsewhere) — zero CPU sync!
        let resetMask = (tokens .!= MLXArray(Int32(ByteEncoder.resetTokenId))).asType(.float32)

        // 1. Fully batched hierarchical feedforward stages on Metal GPU tensor cores
        let xSeq = embedding[tokens] // [B, T, embeddingDim]
        let h1Seq = maximum(matmul(xSeq, wStage1) + bStage1, MLXArray(Float(0.0))) // [B, T, stage1Dim]
        let h2Seq = maximum(matmul(h1Seq, wStage1To2) + bStage1To2, MLXArray(Float(0.0))) // [B, T, stage2Dim]
        let h3Seq = maximum(matmul(h2Seq, wStage2To3) + bStage2To3, MLXArray(Float(0.0))) // [B, T, stage3Dim]

        // 2. Fused multi-timescale recurrent memory sequence unrolling (1 batched GEMM instead of 17*T GEMMs)
        let (memSeq, finalState) = memoryV5.forwardSequenceFused(
            xSeq: xSeq,
            initialState: startState,
            resetMask: resetMask
        )

        // 3. Batched LayerNorm and Output projection across all T tokens simultaneously
        let fused = concatenated([h3Seq, memSeq], axis: -1) // [B, T, finalInDim]
        let mean = fused.mean(axis: -1, keepDims: true)
        let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
        let norm = ((fused - mean) / sqrt(variance + eps)) * lnGamma + lnBeta

        let allLogits = matmul(norm, wFinalOut) + bFinalOut // [B, T, vocabSize]
        return (logits: allLogits, finalState: finalState)
    }

    /// Computes cross-entropy loss over targets with optional per-token loss mask.
    public func loss(
        tokens: MLXArray,
        initialState: PFAdaptiveMemoryV5.MemoryState? = nil,
        isDocumentStart: Bool = false,
        lossMask: MLXArray? = nil
    ) -> (loss: MLXArray, finalState: PFAdaptiveMemoryV5.MemoryState) {
        let T = tokens.shape[1]
        let inputs = tokens[0..., 0..<(T - 1)]
        let targets = tokens[0..., 1..<T]

        let (logits, nextState) = forwardSequence(tokens: inputs, initialState: initialState, isDocumentStart: isDocumentStart)

        // Exact numerically stable cross entropy
        let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
        let targetsExpanded = targets.reshaped([targets.shape[0], targets.shape[1], 1])
        let tokNLL = -takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)

        let nll: MLXArray
        if let m = lossMask {
            let targetMask = m[0..., 1..<T]
            let denom = maximum(targetMask.sum(), MLXArray(Float(1.0)))
            nll = (tokNLL * targetMask).sum() / denom
        } else {
            nll = tokNLL.mean()
        }

        return (loss: nll, finalState: nextState)
    }

    // MARK: - PFUnifiedArchitectureModeling Conformance

    public static func packState(_ st: PFAdaptiveMemoryV5.MemoryState) -> [String: MLXArray] {
        [
            "sFast": st.sFast,
            "sMid": st.sMid,
            "sSlow": st.sSlow,
            "sUltra": st.sUltra,
            "matrixMem": st.matrixMem
        ]
    }

    public func unpackState(_ dict: [String: MLXArray]?, batchSize: Int = 1) -> PFAdaptiveMemoryV5.MemoryState {
        guard let d = dict,
              let sf = d["sFast"], let sm = d["sMid"],
              let ss = d["sSlow"], let su = d["sUltra"], let mm = d["matrixMem"] else {
            return memoryV5.initialMemoryState(batchSize: batchSize)
        }
        return (sFast: sf, sMid: sm, sSlow: ss, sUltra: su, matrixMem: mm)
    }

    public func resetOpaqueState(batchSize: Int = 1) -> [String: MLXArray] {
        Self.packState(memoryV5.initialMemoryState(batchSize: batchSize))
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
        if tokenID == Int32(ByteEncoder.resetTokenId) {
            let zeroSt = memoryV5.initialMemoryState(batchSize: 1)
            let (logits, nextSt, stage, ent) = forwardStep(tokenID: tokenID, state: zeroSt, allowEarlyExit: allowEarlyExit)
            let summary = concatenated([nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem.mean(axis: 1)], axis: -1)
            return (logits, Self.packState(nextSt), stage, ent, summary)
        }
        let unpacked = state == nil ? nil : unpackState(state, batchSize: 1)
        let (logits, nextSt, stage, ent) = forwardStep(tokenID: tokenID, state: unpacked, allowEarlyExit: allowEarlyExit)
        let summary = concatenated([nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem.mean(axis: 1)], axis: -1)
        return (logits, Self.packState(nextSt), stage, ent, summary)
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
        let (l, nextSt) = loss(tokens: tokens, initialState: unpacked, isDocumentStart: isDocumentStart, lossMask: lossMask)
        return (l, Self.packState(nextSt))
    }
}
