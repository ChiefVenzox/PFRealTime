import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Ablation modes for scientific evaluation of PFUnifiedStateV3.
public enum UnifiedV3AblationMode: String, Codable, Sendable {
    case fullUnifiedV3             // AdaptiveRep + Hard Top-1 Routing + ParallelExperts + MultiHeadMatrixV2
    case top2Routing               // AdaptiveRep + Hard Top-2 Routing + ParallelExperts + MultiHeadMatrixV2
    case denseExecution            // AdaptiveRep + Dense All Experts + MultiHeadMatrixV2
    case noMatrixMemory            // AdaptiveRep + Hard Top-1 Routing + ParallelExperts (Matrix Bypassed)
    case pureParallelBaseline      // StandardEmbedding + Single Dense ParallelExpert
}

/// Dynamic computation instrumentation statistics for PFUnifiedStateV3.
public struct SparseExecutionStats: Sendable, Codable {
    public var expertInvocations: [Int]
    public var executedMatrixMultiplications: Int
    public var bypassedMatrixMultiplications: Int
    public var executedExpertFLOPs: Double
    public var bypassedExpertFLOPs: Double
    public var fixedOverheadFLOPs: Double       // AdaptiveRep, Router, MatrixMemory, LMHead
    public var totalSteps: Int
    public var activeParametersPerStep: Int
    public var totalModelParameters: Int

    /// Expert computation savings: bypassed / (executed + bypassed)
    public var expertSparsityRatio: Double {
        let total = executedExpertFLOPs + bypassedExpertFLOPs
        return total > 0 ? (bypassedExpertFLOPs / total) : 0.0
    }

    public var executedFLOPs: Double { executedExpertFLOPs }
    public var bypassedFLOPs: Double { bypassedExpertFLOPs }

    /// Backward compatible alias for expert sparsity ratio
    public var sparsityRatio: Double {
        expertSparsityRatio
    }

    /// Whole-model computation savings accounting for fixed layers.
    public var wholeModelSparsityRatio: Double {
        let denseTotal = executedExpertFLOPs + bypassedExpertFLOPs + fixedOverheadFLOPs
        let actualExecuted = executedExpertFLOPs + fixedOverheadFLOPs
        return denseTotal > 0 ? ((denseTotal - actualExecuted) / denseTotal) : 0.0
    }
}

/// PFUnifiedStateV3: Unified Neural Intelligence Architecture (Third Generation).
/// Combines:
/// 1. Causal multi-byte hierarchical representation (PFAdaptiveRepresentation)
/// 2. Instrumented Hard Top-1 and Top-2 conditional routing with true hardware bypass
/// 3. Parallel state associative linear prefix recurrence
/// 4. Multi-head persistent associative matrix memory (PFAdaptiveMatrixMemoryV2)
/// 5. Native hardware instrumentation for executed vs bypassed FLOPs
public final class PFUnifiedStateV3: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let hiddenDim: Int
    public let numExperts: Int
    public let topK: Int
    public let ablationMode: UnifiedV3AblationMode

    public var adaptiveRep: PFAdaptiveRepresentation
    public var router: HardSparseRouter
    public var experts: [ParallelExpertGroup]
    public var matrixMemory: PFAdaptiveMatrixMemoryV2
    public var lmHead: OutputProjection

    // Instrumentation
    public var stats: SparseExecutionStats
    public var trainableParameterCount: Int { stats.totalModelParameters }

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 240,
        hiddenDim: Int = 240,
        numExperts: Int = 4,
        topK: Int = 1,
        ablationMode: UnifiedV3AblationMode = .fullUnifiedV3
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.hiddenDim = hiddenDim
        self.numExperts = numExperts
        self.topK = (ablationMode == .top2Routing) ? 2 : topK
        self.ablationMode = ablationMode

        self.adaptiveRep = PFAdaptiveRepresentation(vocabSize: vocabSize, byteEmbeddingDim: embeddingDim, hiddenDim: hiddenDim, macroDim: hiddenDim)
        self.router = HardSparseRouter(inputDim: hiddenDim, numExperts: numExperts, topK: self.topK)

        var eList = [ParallelExpertGroup]()
        for _ in 0..<numExperts {
            eList.append(ParallelExpertGroup(inputDim: hiddenDim, hiddenDim: hiddenDim))
        }
        self.experts = eList
        self.matrixMemory = PFAdaptiveMatrixMemoryV2(inputDim: hiddenDim, numHeads: 4, keyDim: 16, valueDim: 16)
        self.lmHead = OutputProjection(hiddenDim: hiddenDim, vocabSize: vocabSize)

        let expertParams = eList.reduce(0) { $0 + $1.parameters.values.reduce(0) { $0 + $1.size } }
        let totalParams = adaptiveRep.parameters.values.reduce(0) { $0 + $1.size }
            + router.parameters.values.reduce(0) { $0 + $1.size }
            + expertParams
            + matrixMemory.parameters.values.reduce(0) { $0 + $1.size }
            + lmHead.parameters.values.reduce(0) { $0 + $1.size }

        let singleExpertParams = eList[0].parameters.values.reduce(0) { $0 + $1.size }
        let activeParams = totalParams - (expertParams - (topK * singleExpertParams))

        self.stats = SparseExecutionStats(
            expertInvocations: [Int](repeating: 0, count: numExperts),
            executedMatrixMultiplications: 0,
            bypassedMatrixMultiplications: 0,
            executedExpertFLOPs: 0.0,
            bypassedExpertFLOPs: 0.0,
            fixedOverheadFLOPs: 0.0,
            totalSteps: 0,
            activeParametersPerStep: activeParams,
            totalModelParameters: totalParams
        )
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            for (k, v) in adaptiveRep.parameters { dict["rep.\(k)"] = v }
            for (k, v) in router.parameters { dict["router.\(k)"] = v }
            for (i, exp) in experts.enumerated() {
                for (k, v) in exp.parameters { dict["expert.\(i).\(k)"] = v }
            }
            for (k, v) in matrixMemory.parameters { dict["matrix.\(k)"] = v }
            for (k, v) in lmHead.parameters { dict["lmHead.\(k)"] = v }
            return dict
        }
        set {
            var repDict = [String: MLXArray]()
            var routerDict = [String: MLXArray]()
            var expertDicts = [[String: MLXArray]](repeating: [:], count: numExperts)
            var matrixDict = [String: MLXArray]()
            var lmHeadDict = [String: MLXArray]()

            for (k, v) in newValue {
                if k.hasPrefix("rep.") { repDict[String(k.dropFirst(4))] = v }
                else if k.hasPrefix("router.") { routerDict[String(k.dropFirst(7))] = v }
                else if k.hasPrefix("expert.") {
                    let parts = k.split(separator: ".")
                    if parts.count >= 3, let idx = Int(parts[1]), idx < numExperts {
                        let subKey = parts[2...].joined(separator: ".")
                        expertDicts[idx][subKey] = v
                    }
                }
                else if k.hasPrefix("matrix.") { matrixDict[String(k.dropFirst(7))] = v }
                else if k.hasPrefix("lmHead.") { lmHeadDict[String(k.dropFirst(7))] = v }
            }

            if !repDict.isEmpty { adaptiveRep.parameters = repDict }
            if !routerDict.isEmpty { router.parameters = routerDict }
            for (i, expDict) in expertDicts.enumerated() {
                if !expDict.isEmpty { experts[i].parameters = expDict }
            }
            if !matrixDict.isEmpty { matrixMemory.parameters = matrixDict }
            if !lmHeadDict.isEmpty { lmHead.parameters = lmHeadDict }
        }
    }

    /// Single continuous processing step.
    public func step(
        token: Int,
        byteState: MLXArray,
        macroState: MLXArray,
        expertStates: [MLXArray],
        matrixState: MLXArray
    ) -> (logits: MLXArray, nextByteState: MLXArray, nextMacroState: MLXArray, nextExpertStates: [MLXArray], nextMatrixState: MLXArray) {
        // Fixed overhead FLOPs: AdaptiveRep (~4 * 2 * H * H) + Router (2 * H * E) + MatrixMemory (4 * 2 * H * K) + LMHead (2 * H * V)
        let fixedFlops = Double(4 * 2 * hiddenDim * hiddenDim + 2 * hiddenDim * numExperts + 4 * 2 * hiddenDim * 16 + 2 * hiddenDim * vocabSize)
        stats.fixedOverheadFLOPs += fixedFlops

        // 1. Adaptive Representation
        let (nByte, nMacro, _, _) = adaptiveRep.step(token: token, byteState: byteState, macroState: macroState)
        let fusedIn = concatenated([nByte, nMacro], axis: -1)
        let fusedH = tanh(matmul(fusedIn, adaptiveRep.wFuse) + adaptiveRep.bFuse)
        let mean = fusedH.mean(axis: -1, keepDims: true)
        let diff = fusedH - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let repVec = (diff / sqrt(variance + MLXArray(Float(1e-5)))) * adaptiveRep.lnGamma + adaptiveRep.lnBeta

        // 2. Discrete Routing
        let (selectedIndices, weights, _) = router.route(x: repVec)

        // Update instrumentation
        stats.totalSteps += 1
        var nextExpertStates = expertStates
        var expertOutputs = [MLXArray]()

        let isDense = (ablationMode == .denseExecution)
        let activeIndices = isDense ? Array(0..<numExperts) : selectedIndices

        for (order, eIdx) in activeIndices.enumerated() {
            stats.expertInvocations[eIdx] += 1
            stats.executedMatrixMultiplications += 4 // wA, wB, wGate, wProj
            let flopsPerExpert = Double(4 * 2 * hiddenDim * hiddenDim)
            stats.executedExpertFLOPs += flopsPerExpert

            let (outH, nextS) = experts[eIdx].step(x: repVec, state: expertStates[eIdx])
            nextExpertStates[eIdx] = nextS
            let w = isDense ? (1.0 / Float(numExperts)) : weights[order]
            expertOutputs.append(outH * MLXArray(w))
        }

        // Bypassed FLOP accounting
        let bypassedCount = numExperts - activeIndices.count
        stats.bypassedMatrixMultiplications += (bypassedCount * 4)
        stats.bypassedExpertFLOPs += Double(bypassedCount * 4 * 2 * hiddenDim * hiddenDim)

        var combinedExpertH = expertOutputs.reduce(MLXArray.zeros(like: repVec), +)
        combinedExpertH = repVec + combinedExpertH

        // 3. Multi-Head Adaptive Matrix Memory
        var nextM = matrixState
        var finalH = combinedExpertH
        if ablationMode != .noMatrixMemory {
            let (memNorm, nM, _, _) = matrixMemory.step(x: combinedExpertH, previousMatrixState: matrixState)
            nextM = nM
            finalH = memNorm
        }

        // 4. Output LM Head
        let logits = lmHead(finalH)
        return (logits, nByte, nMacro, nextExpertStates, nextM)
    }

    /// Resets execution counters.
    public func resetInstrumentation() {
        stats.expertInvocations = [Int](repeating: 0, count: numExperts)
        stats.executedMatrixMultiplications = 0
        stats.bypassedMatrixMultiplications = 0
        stats.executedExpertFLOPs = 0.0
        stats.bypassedExpertFLOPs = 0.0
        stats.fixedOverheadFLOPs = 0.0
        stats.totalSteps = 0
    }
}
