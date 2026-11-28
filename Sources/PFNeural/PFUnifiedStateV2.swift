import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Ablation modes for scientific evaluation of PFUnifiedStateV2.
public enum UnifiedV2AblationMode: String, Codable, Sendable {
    case fullUnifiedV2             // AdaptiveRep + SparseRouting + ParallelExperts + AdaptiveMatrixMemory
    case noMatrixMemory            // AdaptiveRep + SparseRouting + ParallelExperts (MatrixMemory bypassed)
    case noSparseRouting           // AdaptiveRep + DenseExecution + ParallelExperts + AdaptiveMatrixMemory
    case noAdaptiveRepresentation  // StandardEmbedding + SparseRouting + ParallelExperts + AdaptiveMatrixMemory
    case pureParallelBaseline      // StandardEmbedding + Single Dense ParallelExpert
}

/// Hard Top-K Router that executes genuine sparse conditional activation.
public final class HardSparseRouter: @unchecked Sendable {
    public let inputDim: Int
    public let numExperts: Int
    public let topK: Int

    public var wRoute: MLXArray       // [inputDim, numExperts]
    public var bRoute: MLXArray       // [numExperts]

    public init(inputDim: Int, numExperts: Int, topK: Int = 1) {
        self.inputDim = inputDim
        self.numExperts = numExperts
        self.topK = min(topK, numExperts)

        let scale = Float(1.0 / sqrt(Double(inputDim)))
        self.wRoute = MLXRandom.normal([inputDim, numExperts]) * scale
        self.bRoute = MLXArray.zeros([numExperts])
    }

    public var parameters: [String: MLXArray] {
        get { ["wRoute": wRoute, "bRoute": bRoute] }
        set {
            if let v = newValue["wRoute"] { wRoute = v }
            if let v = newValue["bRoute"] { bRoute = v }
        }
    }

    public var parameterCount: Int {
        wRoute.size + bRoute.size
    }

    /// Computes routing weights and discrete indices for Top-K dispatch.
    public func route(x: MLXArray) -> (indices: [Int], weights: [Float], routerLogits: MLXArray) {
        let logits = matmul(x, wRoute) + bRoute // [1, numExperts] or [B, numExperts]
        eval(logits)
        let logitsArr = logits.squeezed().asArray(Float.self)

        // Softmax
        let expVals = logitsArr.map { exp($0) }
        let sumExp = expVals.reduce(0.0, +)
        let probs = expVals.map { $0 / max(sumExp, 1e-8) }

        // Rank experts
        let ranked = probs.enumerated().sorted { $0.element > $1.element }
        let selected = Array(ranked.prefix(topK))

        let indices = selected.map { $0.offset }
        let rawWeights = selected.map { $0.element }
        let weightSum = rawWeights.reduce(0.0, +)
        let normalizedWeights = rawWeights.map { $0 / max(weightSum, 1e-8) }

        return (indices, normalizedWeights, logits)
    }
}

/// PFUnifiedStateV2: Unified Adaptive Neural Intelligence Architecture (Second Generation).
/// Integrates:
///   1. Discovered continuous byte representations (PFAdaptiveRepresentation)
///   2. Hard sparse Top-K conditional routing with genuine expert bypass (HardSparseRouter)
///   3. Associative parallel state linear prefix scan (ParallelExpertGroup)
///   4. Key-Value-Query associative matrix memory with error-corrective delta writes (PFAdaptiveMatrixMemory)
public final class PFUnifiedStateV2: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let hiddenDim: Int
    public let keyDim: Int
    public let valueDim: Int
    public let numExperts: Int
    public let topK: Int
    public let ablationMode: UnifiedV2AblationMode

    // 1. Learned Representation
    public let adaptiveRep: PFAdaptiveRepresentation
    public let standardEmbedding: ByteEmbedding

    // 2. Hard Sparse Router
    public let router: HardSparseRouter

    // 3. Parallel Expert Groups
    public let experts: [ParallelExpertGroup]

    // 4. Adaptive Matrix Memory (Associative Outer-Product + Delta Rule)
    public let matrixMemory: PFAdaptiveMatrixMemory

    // 5. Output Projection
    public let outputHead: OutputProjection

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 128,
        hiddenDim: Int = 240,
        keyDim: Int = 32,
        valueDim: Int = 32,
        numExperts: Int = 4,
        topK: Int = 1,
        ablationMode: UnifiedV2AblationMode = .fullUnifiedV2
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.hiddenDim = hiddenDim
        self.keyDim = keyDim
        self.valueDim = valueDim
        self.numExperts = numExperts
        self.topK = min(topK, numExperts)
        self.ablationMode = ablationMode

        self.adaptiveRep = PFAdaptiveRepresentation(
            vocabSize: vocabSize,
            byteEmbeddingDim: embeddingDim,
            hiddenDim: embeddingDim,
            macroDim: embeddingDim
        )
        self.standardEmbedding = ByteEmbedding(vocabSize: vocabSize, embeddingDim: embeddingDim, includeTemporal: false)

        self.router = HardSparseRouter(inputDim: embeddingDim, numExperts: numExperts, topK: self.topK)

        var createdExperts = [ParallelExpertGroup]()
        for _ in 0..<numExperts {
            createdExperts.append(ParallelExpertGroup(inputDim: embeddingDim, hiddenDim: hiddenDim))
        }
        self.experts = createdExperts

        self.matrixMemory = PFAdaptiveMatrixMemory(
            inputDim: hiddenDim,
            keyDim: keyDim,
            valueDim: valueDim,
            useErrorCorrection: true
        )

        // Output head projects fused [hiddenDim + hiddenDim]
        let fusedDim = hiddenDim + hiddenDim
        self.outputHead = OutputProjection(hiddenDim: fusedDim, vocabSize: vocabSize)
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            if ablationMode == .fullUnifiedV2 || ablationMode == .noMatrixMemory || ablationMode == .noSparseRouting {
                for (k, v) in adaptiveRep.parameters { dict["rep.\(k)"] = v }
            } else {
                for (k, v) in standardEmbedding.parameters { dict["std_emb.\(k)"] = v }
            }

            if ablationMode == .fullUnifiedV2 || ablationMode == .noMatrixMemory || ablationMode == .noAdaptiveRepresentation {
                for (k, v) in router.parameters { dict["router.\(k)"] = v }
            }

            if ablationMode == .pureParallelBaseline {
                for (k, v) in experts[0].parameters { dict["expert_0.\(k)"] = v }
            } else {
                for (eIdx, exp) in experts.enumerated() {
                    for (k, v) in exp.parameters { dict["expert_\(eIdx).\(k)"] = v }
                }
            }

            if ablationMode == .fullUnifiedV2 || ablationMode == .noSparseRouting || ablationMode == .noAdaptiveRepresentation {
                for (k, v) in matrixMemory.parameters { dict["matrix_mem.\(k)"] = v }
            }

            for (k, v) in outputHead.parameters { dict["out.\(k)"] = v }
            return dict
        }
        set {
            var repDict = [String: MLXArray]()
            var stdEmbDict = [String: MLXArray]()
            var routerDict = [String: MLXArray]()
            var expertDicts = Array(repeating: [String: MLXArray](), count: numExperts)
            var memDict = [String: MLXArray]()
            var outDict = [String: MLXArray]()

            for (k, v) in newValue {
                if k.hasPrefix("rep.") { repDict[String(k.dropFirst(4))] = v }
                else if k.hasPrefix("std_emb.") { stdEmbDict[String(k.dropFirst(8))] = v }
                else if k.hasPrefix("router.") { routerDict[String(k.dropFirst(7))] = v }
                else if k.hasPrefix("matrix_mem.") { memDict[String(k.dropFirst(11))] = v }
                else if k.hasPrefix("out.") { outDict[String(k.dropFirst(4))] = v }
                else {
                    for eIdx in 0..<numExperts {
                        let prefix = "expert_\(eIdx)."
                        if k.hasPrefix(prefix) {
                            expertDicts[eIdx][String(k.dropFirst(prefix.count))] = v
                        }
                    }
                }
            }

            if !repDict.isEmpty { adaptiveRep.parameters = repDict }
            if !stdEmbDict.isEmpty { standardEmbedding.parameters = stdEmbDict }
            if !routerDict.isEmpty { router.parameters = routerDict }
            for eIdx in 0..<numExperts {
                if !expertDicts[eIdx].isEmpty { experts[eIdx].parameters = expertDicts[eIdx] }
            }
            if !memDict.isEmpty { matrixMemory.parameters = memDict }
            if !outDict.isEmpty { outputHead.parameters = outDict }
        }
    }

    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Single step incremental execution.
    /// Demonstrates genuine conditional sparsity: ONLY the Top-K selected experts execute step()!
    public func step(
        token: Int,
        expertStates: [MLXArray],
        memoryState: MLXArray,
        repByteState: MLXArray,
        repMacroState: MLXArray
    ) -> (
        logits: MLXArray,
        nextExpertStates: [MLXArray],
        nextMemoryState: MLXArray,
        nextRepByteState: MLXArray,
        nextRepMacroState: MLXArray,
        selectedExperts: [Int],
        routingWeights: [Float]
    ) {
        // 1. Learned Byte Representation
        let embVector: MLXArray
        let nextBState: MLXArray
        let nextMState: MLXArray

        if ablationMode == .fullUnifiedV2 || ablationMode == .noMatrixMemory || ablationMode == .noSparseRouting {
            let (newB, newM, _, _) = adaptiveRep.step(
                token: token,
                byteState: repByteState,
                macroState: repMacroState
            )
            nextBState = newB
            nextMState = newM

            let fusedIn = concatenated([newB, newM], axis: -1)
            let fusedH = tanh(matmul(fusedIn, adaptiveRep.wFuse) + adaptiveRep.bFuse)
            let mean = fusedH.mean(axis: -1, keepDims: true)
            let diff = fusedH - mean
            let variance = (diff * diff).mean(axis: -1, keepDims: true)
            embVector = ((diff / sqrt(variance + MLXArray(1e-5))) * adaptiveRep.lnGamma) + adaptiveRep.lnBeta
        } else {
            let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
            embVector = standardEmbedding(tokens: tokArr).squeezed(axis: 1)
            nextBState = repByteState
            nextMState = repMacroState
        }

        // 2. Hard Sparse Routing
        var nextStates = expertStates
        let fusedExpertOutput: MLXArray
        let selected: [Int]
        let weights: [Float]

        if ablationMode == .pureParallelBaseline {
            let (nextS0, out0) = experts[0].step(x: embVector, state: expertStates[0])
            fusedExpertOutput = out0
            nextStates[0] = nextS0
            selected = [0]
            weights = [1.0]
        } else if ablationMode == .noSparseRouting {
            // Dense execution of all experts
            var sumOut = MLXArray.zeros([1, hiddenDim])
            for eIdx in 0..<numExperts {
                let (nextS, eOut) = experts[eIdx].step(x: embVector, state: expertStates[eIdx])
                nextStates[eIdx] = nextS
                sumOut = sumOut + (eOut * (1.0 / Float(numExperts)))
            }
            fusedExpertOutput = sumOut
            selected = Array(0..<numExperts)
            weights = Array(repeating: 1.0 / Float(numExperts), count: numExperts)
        } else {
            // GENUINE SPARSE COMPUTATION: Only selected experts are executed!
            let (activeIdxs, normWeights, _) = router.route(x: embVector)
            selected = activeIdxs
            weights = normWeights

            var accumOut = MLXArray.zeros([1, hiddenDim])
            for (i, eIdx) in activeIdxs.enumerated() {
                let w = normWeights[i]
                let (nextS, eOut) = experts[eIdx].step(x: embVector, state: expertStates[eIdx])
                nextStates[eIdx] = nextS // Only active expert states are updated
                accumOut = accumOut + (eOut * MLXArray(w))
            }
            fusedExpertOutput = accumOut
        }

        // 3. Adaptive Matrix Memory
        let nextMemState: MLXArray
        let memoryOut: MLXArray

        if ablationMode == .fullUnifiedV2 || ablationMode == .noSparseRouting || ablationMode == .noAdaptiveRepresentation {
            let (newM, mOut, _, _, _) = matrixMemory.step(x: fusedExpertOutput, previousState: memoryState)
            nextMemState = newM
            memoryOut = mOut
        } else {
            nextMemState = memoryState
            memoryOut = MLXArray.zeros([1, hiddenDim])
        }

        // 4. Output projection
        let finalFused = concatenated([fusedExpertOutput, memoryOut], axis: -1)
        let logits = outputHead(finalFused)

        return (logits, nextStates, nextMemState, nextBState, nextMState, selected, weights)
    }

    /// Full forward sequence pass.
    public func forward(
        tokens: MLXArray,
        initialExpertStates: [MLXArray]? = nil,
        initialMemoryState: MLXArray? = nil
    ) -> (logits: MLXArray, finalExpertStates: [MLXArray], finalMemoryState: MLXArray) {
        let B = tokens.dim(0)
        let T = tokens.dim(1)

        // 1. Embedding representation
        let embSeq: MLXArray
        if ablationMode == .fullUnifiedV2 || ablationMode == .noMatrixMemory || ablationMode == .noSparseRouting {
            let (_, _, _, _, fusedSeq) = adaptiveRep.forwardSequenceWithFused(
                tokens: tokens,
                initByteState: MLXArray.zeros([B, adaptiveRep.hiddenDim]),
                initMacroState: MLXArray.zeros([B, adaptiveRep.macroDim])
            )
            embSeq = fusedSeq
        } else {
            embSeq = standardEmbedding(tokens: tokens)
        }

        // 2. Experts
        var curExpertStates = initialExpertStates ?? Array(repeating: MLXArray.zeros([B, hiddenDim]), count: numExperts)
        var expertOutputsSeq = MLXArray.zeros([B, T, hiddenDim])

        if ablationMode == .pureParallelBaseline {
            let (outSeq, finalS) = experts[0].forwardParallelScan(xSeq: embSeq, initialState: curExpertStates[0])
            curExpertStates[0] = finalS
            expertOutputsSeq = outSeq
        } else if ablationMode == .noSparseRouting {
            var sumSeq = MLXArray.zeros([B, T, hiddenDim])
            for eIdx in 0..<numExperts {
                let (outSeq, finalS) = experts[eIdx].forwardParallelScan(xSeq: embSeq, initialState: curExpertStates[eIdx])
                curExpertStates[eIdx] = finalS
                sumSeq = sumSeq + (outSeq * (1.0 / Float(numExperts)))
            }
            expertOutputsSeq = sumSeq
        } else {
            // Sequence routing: route average representation or step-wise
            let avgRep = embSeq.mean(axis: 1)
            let (activeIdxs, normWeights, _) = router.route(x: avgRep)
            var accumSeq = MLXArray.zeros([B, T, hiddenDim])
            for (i, eIdx) in activeIdxs.enumerated() {
                let w = normWeights[i]
                let (outSeq, finalS) = experts[eIdx].forwardParallelScan(xSeq: embSeq, initialState: curExpertStates[eIdx])
                curExpertStates[eIdx] = finalS
                accumSeq = accumSeq + (outSeq * MLXArray(w))
            }
            expertOutputsSeq = accumSeq
        }

        // 3. Matrix Memory
        let curMemoryState = initialMemoryState ?? MLXArray.zeros([B, valueDim, keyDim])
        let (memOutSeq, finalMemState, _, _) = matrixMemory.forwardSequence(xSequence: expertOutputsSeq, initialState: curMemoryState)

        // 4. Output projection
        let finalFusedSeq: MLXArray
        if ablationMode == .fullUnifiedV2 || ablationMode == .noSparseRouting || ablationMode == .noAdaptiveRepresentation {
            finalFusedSeq = concatenated([expertOutputsSeq, memOutSeq], axis: -1)
        } else {
            finalFusedSeq = concatenated([expertOutputsSeq, MLXArray.zeros([B, T, hiddenDim])], axis: -1)
        }

        let logits = outputHead(finalFusedSeq)
        return (logits, curExpertStates, finalMemState)
    }
}
