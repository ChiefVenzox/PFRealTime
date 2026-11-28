import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Ablation configuration for experimental evaluation of PFUnifiedState.
public enum UnifiedAblationMode: String, Codable, Sendable {
    case fullUnified               // All 4 components: Rep + Routing + ParallelState + SelectiveMemory
    case noRouting                 // Rep + Single Dense ParallelState + SelectiveMemory
    case noAdaptiveRepresentation  // Standard Embedding + Routing + ParallelState + SelectiveMemory
    case noSelectiveMemory         // Rep + Routing + ParallelState (Memory bypassed)
    case pureParallelBaseline      // Standard Embedding + Single Dense ParallelState
}

/// Expert computation group with linear affine recurrence solved in O(log T) parallel prefix scan.
public final class ParallelExpertGroup: @unchecked Sendable {
    public let inputDim: Int
    public let hiddenDim: Int

    public var wA: MLXArray           // [inputDim, hiddenDim]
    public var bA: MLXArray           // [hiddenDim]
    public var wB: MLXArray           // [inputDim, hiddenDim]
    public var bB: MLXArray           // [hiddenDim]
    public var wGate: MLXArray        // [inputDim, hiddenDim]
    public var bGate: MLXArray        // [hiddenDim]
    public var wProj: MLXArray        // [hiddenDim, hiddenDim]
    public var bProj: MLXArray        // [hiddenDim]
    public var lnGamma: MLXArray      // [hiddenDim]
    public var lnBeta: MLXArray       // [hiddenDim]
    private let eps: Float = 1e-5

    public init(inputDim: Int, hiddenDim: Int) {
        self.inputDim = inputDim
        self.hiddenDim = hiddenDim

        let inScale = Float(1.0 / sqrt(Double(inputDim)))
        let hScale = Float(1.0 / sqrt(Double(hiddenDim)))

        self.wA = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.bA = MLXArray([Float](repeating: 2.0, count: hiddenDim))
        self.wB = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.bB = MLXArray.zeros([hiddenDim])
        self.wGate = MLXRandom.normal([inputDim, hiddenDim]) * inScale
        self.bGate = MLXArray.zeros([hiddenDim])
        self.wProj = MLXRandom.normal([hiddenDim, hiddenDim]) * hScale
        self.bProj = MLXArray.zeros([hiddenDim])
        self.lnGamma = MLXArray.ones([hiddenDim])
        self.lnBeta = MLXArray.zeros([hiddenDim])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "wA": wA, "bA": bA, "wB": wB, "bB": bB,
                "wGate": wGate, "bGate": bGate, "wProj": wProj, "bProj": bProj,
                "lnGamma": lnGamma, "lnBeta": lnBeta
            ]
        }
        set {
            if let v = newValue["wA"]      { wA = v }
            if let v = newValue["bA"]      { bA = v }
            if let v = newValue["wB"]      { wB = v }
            if let v = newValue["bB"]      { bB = v }
            if let v = newValue["wGate"]   { wGate = v }
            if let v = newValue["bGate"]   { bGate = v }
            if let v = newValue["wProj"]   { wProj = v }
            if let v = newValue["bProj"]   { bProj = v }
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"]  { lnBeta = v }
        }
    }

    public var parameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Single step incremental execution.
    public func step(x: MLXArray, state: MLXArray) -> (newState: MLXArray, output: MLXArray) {
        let a = sigmoid(matmul(x, wA) + bA)
        let b = matmul(x, wB) + bB
        let newState = (a * state) + b

        let mean = newState.mean(axis: -1, keepDims: true)
        let diff = newState - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normed = diff / sqrt(variance + MLXArray(eps))
        let normalizedState = (normed * lnGamma) + lnBeta

        let gate = sigmoid(matmul(x, wGate) + bGate)
        let gated = normalizedState * gate
        let out = matmul(gated, wProj) + bProj
        return (newState, out)
    }

    /// Sequence forward pass using parallel associative prefix scan.
    public func forwardParallelScan(xSeq: MLXArray, initialState: MLXArray? = nil) -> (outputs: MLXArray, finalState: MLXArray) {
        _ = xSeq.dim(0)
        let T = xSeq.dim(1)

        let aSeq = sigmoid(matmul(xSeq, wA) + bA)
        let bSeq = matmul(xSeq, wB) + bB

        let allStates = ParallelScanEngine.linearAssociativeScan(gates: aSeq, inputs: bSeq, initialState: initialState)
        let lastState = allStates[0..., (T - 1), 0...]

        let mean = allStates.mean(axis: -1, keepDims: true)
        let diff = allStates - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normed = diff / sqrt(variance + MLXArray(eps))
        let normalizedStates = (normed * lnGamma) + lnBeta

        let gateSeq = sigmoid(matmul(xSeq, wGate) + bGate)
        let gatedSeq = normalizedStates * gateSeq
        let outputs = matmul(gatedSeq, wProj) + bProj
        return (outputs, lastState)
    }
}

/// PFUnifiedState: Unified Adaptive Neural Intelligence Architecture.
/// Integrates:
///   1. Learned dynamic byte representations (PFAdaptiveRepresentation)
///   2. Dynamic neural routing and conditional sparsity (PFAdaptiveCompute)
///   3. Associative parallel state recurrence (PFParallelState)
///   4. Selective write-protected persistent memory (SelectiveMemoryCell)
public final class PFUnifiedState: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let hiddenDim: Int
    public let memoryDim: Int
    public let numExperts: Int
    public let topK: Int
    public let ablationMode: UnifiedAblationMode

    // 1. Learned Representation
    public let adaptiveRep: PFAdaptiveRepresentation
    public let standardEmbedding: ByteEmbedding

    // 2. Adaptive Routing
    public let router: NeuralRouter

    // 3. Parallel State Expert Groups
    public let experts: [ParallelExpertGroup]

    // 4. Selective Persistent Memory Cell
    public let selectiveMemory: SelectiveMemoryCell

    // 5. Output Projection
    public let outputHead: OutputProjection

    public init(
        vocabSize: Int = 264,
        embeddingDim: Int = 128,
        hiddenDim: Int = 240,
        memoryDim: Int = 160,
        numExperts: Int = 4,
        topK: Int = 1,
        ablationMode: UnifiedAblationMode = .fullUnified
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.hiddenDim = hiddenDim
        self.memoryDim = memoryDim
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

        self.router = NeuralRouter(inputDim: embeddingDim, numExperts: numExperts, topK: self.topK)

        var createdExperts = [ParallelExpertGroup]()
        for _ in 0..<numExperts {
            createdExperts.append(ParallelExpertGroup(inputDim: embeddingDim, hiddenDim: hiddenDim))
        }
        self.experts = createdExperts

        self.selectiveMemory = SelectiveMemoryCell(inputDim: hiddenDim, hiddenDim: memoryDim)
        self.outputHead = OutputProjection(hiddenDim: hiddenDim + memoryDim, vocabSize: vocabSize)
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            if ablationMode == .fullUnified || ablationMode == .noRouting || ablationMode == .noSelectiveMemory {
                for (k, v) in adaptiveRep.parameters { dict["rep.\(k)"] = v }
            } else {
                for (k, v) in standardEmbedding.parameters { dict["std_emb.\(k)"] = v }
            }

            if ablationMode == .fullUnified || ablationMode == .noAdaptiveRepresentation || ablationMode == .noSelectiveMemory {
                for (k, v) in router.parameters { dict["router.\(k)"] = v }
            }

            if ablationMode == .noRouting || ablationMode == .pureParallelBaseline {
                for (k, v) in experts[0].parameters { dict["expert_0.\(k)"] = v }
            } else {
                for (eIdx, exp) in experts.enumerated() {
                    for (k, v) in exp.parameters { dict["expert_\(eIdx).\(k)"] = v }
                }
            }

            if ablationMode == .fullUnified || ablationMode == .noRouting || ablationMode == .noAdaptiveRepresentation {
                for (k, v) in selectiveMemory.parameters { dict["mem.\(k)"] = v }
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
                if k.hasPrefix("rep.") {
                    repDict[String(k.dropFirst(4))] = v
                } else if k.hasPrefix("std_emb.") {
                    stdEmbDict[String(k.dropFirst(8))] = v
                } else if k.hasPrefix("router.") {
                    routerDict[String(k.dropFirst(7))] = v
                } else if k.hasPrefix("mem.") {
                    memDict[String(k.dropFirst(4))] = v
                } else if k.hasPrefix("out.") {
                    outDict[String(k.dropFirst(4))] = v
                } else {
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
            if !memDict.isEmpty { selectiveMemory.parameters = memDict }
            if !outDict.isEmpty { outputHead.parameters = outDict }
        }
    }

    public var totalTrainableParameters: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Active parameters executed per event.
    public var activeParametersPerEvent: Int {
        if ablationMode == .noRouting || ablationMode == .pureParallelBaseline {
            return totalTrainableParameters
        }
        let repP = (ablationMode == .fullUnified || ablationMode == .noSelectiveMemory)
            ? adaptiveRep.trainableParameterCount
            : standardEmbedding.parameters.values.reduce(0) { $0 + $1.size }
        let routerP = (ablationMode == .fullUnified || ablationMode == .noAdaptiveRepresentation || ablationMode == .noSelectiveMemory)
            ? router.parameters.values.reduce(0) { $0 + $1.size }
            : 0
        let activeExpertsP = (topK * experts[0].parameterCount)
        let memP = (ablationMode == .fullUnified || ablationMode == .noAdaptiveRepresentation)
            ? selectiveMemory.parameters.values.reduce(0) { $0 + $1.size }
            : 0
        let outP = outputHead.parameters.values.reduce(0) { $0 + $1.size }
        return repP + routerP + activeExpertsP + memP + outP
    }

    /// Structure holding the composite persistent state.
    public struct UnifiedState: @unchecked Sendable {
        public var byteState: MLXArray
        public var macroState: MLXArray
        public var expertStates: [MLXArray]
        public var memoryState: MLXArray

        public init(byteState: MLXArray, macroState: MLXArray, expertStates: [MLXArray], memoryState: MLXArray) {
            self.byteState = byteState
            self.macroState = macroState
            self.expertStates = expertStates
            self.memoryState = memoryState
        }
    }

    /// Creates initial zero states.
    public func createInitialState(batchSize: Int = 1) -> UnifiedState {
        UnifiedState(
            byteState: MLXArray.zeros([batchSize, embeddingDim]),
            macroState: MLXArray.zeros([batchSize, embeddingDim]),
            expertStates: Array(repeating: MLXArray.zeros([batchSize, hiddenDim]), count: numExperts),
            memoryState: MLXArray.zeros([batchSize, memoryDim])
        )
    }

    /// Single incremental inference step:
    /// Processes a single raw byte, routing dynamically to active expert(s) without dead FLOPs.
    public func step(
        token: Int,
        state: inout UnifiedState
    ) -> (logits: MLXArray, activeExperts: [Int], boundaryProb: Float) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])

        // 1. Learned representation or standard embedding
        let z: MLXArray
        var bProb: Float = 0.0
        if ablationMode == .fullUnified || ablationMode == .noRouting || ablationMode == .noSelectiveMemory {
            let (nextB, nextM, _, bp) = adaptiveRep.step(token: token, byteState: state.byteState, macroState: state.macroState)
            state.byteState = nextB
            state.macroState = nextM
            bProb = bp
            // Representation fusion
            let fusedIn = concatenated([nextB, nextM], axis: -1)
            let fusedH = tanh(matmul(fusedIn, adaptiveRep.wFuse) + adaptiveRep.bFuse)
            let mean = fusedH.mean(axis: -1, keepDims: true)
            let diff = fusedH - mean
            let variance = (diff * diff).mean(axis: -1, keepDims: true)
            z = ((diff / sqrt(variance + MLXArray(1e-5))) * adaptiveRep.lnGamma) + adaptiveRep.lnBeta
        } else {
            z = standardEmbedding(tokens: tokArr).squeezed(axis: 1)
        }

        // 2. Routing & Expert Evaluation
        var activeIndices = [0]
        var combinedExpertOut: MLXArray

        if ablationMode == .noRouting || ablationMode == .pureParallelBaseline {
            let (nextS, eOut) = experts[0].step(x: z, state: state.expertStates[0])
            state.expertStates[0] = nextS
            combinedExpertOut = eOut
        } else {
            let (_, selIdxs, selWeights) = router.route(x: z)
            activeIndices = selIdxs
            var accum: MLXArray? = nil
            for (i, eIdx) in selIdxs.enumerated() {
                let weight = MLXArray(selWeights[i])
                let (nextS, eOut) = experts[eIdx].step(x: z, state: state.expertStates[eIdx])
                state.expertStates[eIdx] = nextS
                let weighted = eOut * weight
                accum = (accum != nil) ? (accum! + weighted) : weighted
            }
            combinedExpertOut = accum ?? MLXArray.zeros([1, hiddenDim])
        }

        // 3. Selective Memory
        let memOut: MLXArray
        if ablationMode == .fullUnified || ablationMode == .noRouting || ablationMode == .noAdaptiveRepresentation {
            let (nextMem, mOut) = selectiveMemory.step(x: combinedExpertOut, previousState: state.memoryState)
            state.memoryState = nextMem
            memOut = mOut
        } else {
            memOut = MLXArray.zeros([1, memoryDim])
        }

        // 4. Output Projection
        let fusedForHead = concatenated([combinedExpertOut, memOut], axis: -1)
        let logits = outputHead(fusedForHead)
        return (logits, activeIndices, bProb)
    }

    /// Sequence forward pass for training with TBPTT.
    public func forwardSequence(
        tokens: MLXArray,
        initialState: UnifiedState? = nil
    ) -> (logits: MLXArray, finalState: UnifiedState, auxLoss: MLXArray, compressionRatio: Float) {
        let B = tokens.dim(0)
        let T = tokens.dim(1)

        var curState = initialState ?? createInitialState(batchSize: B)

        // 1. Representation sequence
        let zSeq: MLXArray
        var compRatio: Float = 1.0

        if ablationMode == .fullUnified || ablationMode == .noRouting || ablationMode == .noSelectiveMemory {
            let (_, nextB, nextM, ratio, fusedSeq) = adaptiveRep.forwardSequenceWithFused(
                tokens: tokens,
                initByteState: curState.byteState,
                initMacroState: curState.macroState
            )
            curState.byteState = nextB
            curState.macroState = nextM
            compRatio = ratio
            zSeq = fusedSeq
        } else {
            zSeq = standardEmbedding(tokens: tokens)
        }

        // 2. Routing and Parallel State forward
        var expertOutputs = [MLXArray]()
        expertOutputs.reserveCapacity(numExperts)
        var nextExpStates = [MLXArray]()
        nextExpStates.reserveCapacity(numExperts)

        for eIdx in 0..<numExperts {
            let (eOut, eLast) = experts[eIdx].forwardParallelScan(xSeq: zSeq, initialState: curState.expertStates[eIdx])
            expertOutputs.append(eOut)
            nextExpStates.append(eLast)
        }
        curState.expertStates = nextExpStates

        var combinedOut: MLXArray
        var auxLoss = MLXArray(Float(0.0))

        if ablationMode == .noRouting || ablationMode == .pureParallelBaseline {
            combinedOut = expertOutputs[0]
        } else {
            // Router evaluation across sequence: pure GPU tensor operations
            let routerLogits = matmul(zSeq, router.wRouter) + router.bRouter
            let probs = softmax(routerLogits, axis: -1) // [B, T, numExperts]

            // GPU-native batched routing without CPU synchronization or host sorting
            let stackedExperts = stacked(expertOutputs, axis: 2) // [B, T, numExperts, hiddenDim]
            let expandedProbs = expandedDimensions(probs, axis: -1) // [B, T, numExperts, 1]
            combinedOut = (stackedExperts * expandedProbs).sum(axis: 2) // [B, T, hiddenDim]

            // Differentiable Load balancing auxiliary loss
            let meanProbs = probs.mean(axis: 0).mean(axis: 0) // [numExperts]
            let expertUsage = MLXArray([Float](repeating: 1.0 / Float(numExperts), count: numExperts))
            auxLoss = (meanProbs * expertUsage).sum() * MLXArray(Float(numExperts) * 0.01)
        }

        // 3. Selective Memory Cell forward
        let memSeqOut: MLXArray
        if ablationMode == .fullUnified || ablationMode == .noRouting || ablationMode == .noAdaptiveRepresentation {
            let (mSeq, finalM) = selectiveMemory.forwardSequence(xSequence: combinedOut, initialState: curState.memoryState)
            curState.memoryState = finalM
            memSeqOut = mSeq
        } else {
            memSeqOut = MLXArray.zeros([B, T, memoryDim])
        }

        // 4. Output projection
        let finalFused = concatenated([combinedOut, memSeqOut], axis: -1)
        let logits = outputHead(finalFused)
        return (logits, curState, auxLoss, compRatio)
    }
}
