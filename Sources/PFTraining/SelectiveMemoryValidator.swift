import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Validates SelectiveMemoryCell on randomized associative recall tasks across 16 to 1024 bytes,
/// measuring exact match, byte accuracy, write-gate distributions, state retention, and gradient flow.
public final class SelectiveMemoryValidator: @unchecked Sendable {
    public struct ValidationMetrics: Sendable {
        public let distance: Int
        public let exactMatchAccuracy: Float
        public let byteAccuracy: Float
        public let randomByteBaseline: Float      // 1.61%
        public let randomExactBaseline: Float     // 1.76e-11
        public let meanWriteGateKey: Float        // w_t on key tokens
        public let meanWriteGateDistractor: Float // w_t on distractor tokens
        public let meanWriteGateQuery: Float      // w_t on query tokens
        public let stateRetentionRatio: Float     // ||S_query|| / ||S_key||
        public let gradientNormWrite: Float       // ||grad W_write||
        public let exactMatches: Int
        public let totalEvaluated: Int
    }

    public let cell: SelectiveMemoryCell
    public let embedding: ByteEmbedding
    public let outputHead: OutputProjection
    public let encoder = ByteEncoder()
    public let decoder = ByteDecoder()

    public init(embeddingDim: Int = 64, hiddenDim: Int = 96, vocabSize: Int = 264) {
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
        self.cell = SelectiveMemoryCell(inputDim: embeddingDim, hiddenDim: hiddenDim)
        self.embedding = ByteEmbedding(vocabSize: vocabSize, embeddingDim: embeddingDim, includeTemporal: false)
        self.outputHead = OutputProjection(hiddenDim: hiddenDim, vocabSize: vocabSize)
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            for (k, v) in embedding.parameters { dict["emb.\(k)"] = v }
            for (k, v) in cell.parameters { dict["cell.\(k)"] = v }
            for (k, v) in outputHead.parameters { dict["out.\(k)"] = v }
            return dict
        }
        set {
            var embDict = [String: MLXArray]()
            var cellDict = [String: MLXArray]()
            var outDict = [String: MLXArray]()
            for (k, v) in newValue {
                if k.hasPrefix("emb.") { embDict[String(k.dropFirst(4))] = v }
                else if k.hasPrefix("cell.") { cellDict[String(k.dropFirst(5))] = v }
                else if k.hasPrefix("out.") { outDict[String(k.dropFirst(4))] = v }
            }
            if !embDict.isEmpty { embedding.parameters = embDict }
            if !cellDict.isEmpty { cell.parameters = cellDict }
            if !outDict.isEmpty { outputHead.parameters = outDict }
        }
    }

    /// Forward pass with gate extraction.
    public func forward(
        tokens: MLXArray,
        initialState: MLXArray? = nil
    ) -> (logits: MLXArray, finalState: MLXArray, writeGates: MLXArray) {
        let xSeq = embedding(tokens: tokens) // [B, T, D_in]
        let T = tokens.dim(1)
        let B = tokens.dim(0)

        // Precompute input projections
        let uSeq = matmul(xSeq, cell.wInput)
        let gateSeq = matmul(xSeq, cell.wGate)
        let writeSeq = matmul(xSeq, cell.wWrite)
        let readSeq = matmul(xSeq, cell.wRead)

        var currentState = initialState ?? MLXArray.zeros([B, cell.hiddenDim])
        var outputs = [MLXArray]()
        outputs.reserveCapacity(T)
        var writeGateList = [MLXArray]()
        writeGateList.reserveCapacity(T)

        for t in 0..<T {
            let u_t = uSeq[0..., t, 0...]
            let gateIn_t = gateSeq[0..., t, 0...]
            let writeIn_t = writeSeq[0..., t, 0...]
            let readIn_t = readSeq[0..., t, 0...]

            let r = matmul(currentState, cell.wState)
            let candidate = tanh(u_t + r + cell.bState)

            let g = sigmoid(gateIn_t + matmul(currentState, cell.uGate) + cell.bGate)
            let w = sigmoid(writeIn_t + cell.bWrite)
            let effectiveGate = g * w

            let newState = ((MLXArray(Float(1.0)) - effectiveGate) * currentState) + (effectiveGate * candidate)
            let readG = sigmoid(readIn_t + cell.bRead)
            let readState = newState * readG

            let mean = readState.mean(axis: -1, keepDims: true)
            let diff = readState - mean
            let variance = (diff * diff).mean(axis: -1, keepDims: true)
            let normalized = diff / sqrt(variance + MLXArray(1e-5))
            let outStep = (normalized * cell.lnGamma) + cell.lnBeta

            currentState = newState
            outputs.append(expandedDimensions(outStep, axis: 1))
            writeGateList.append(expandedDimensions(w, axis: 1))
        }

        let fullOutputs = concatenated(outputs, axis: 1)
        let fullWrites = concatenated(writeGateList, axis: 1)
        let logits = outputHead(fullOutputs)
        return (logits, currentState, fullWrites)
    }

    /// Evaluates recall metrics across retention distances on fresh random identifiers.
    public func evaluateDistances(
        distances: [Int],
        examplesPerDistance: Int = 10,
        seed: UInt64 = 42
    ) -> [ValidationMetrics] {
        var rng = seed
        var results = [ValidationMetrics]()

        for dist in distances {
            var exactMatches = 0
            var totalKeyBytes = 0
            var matchedKeyBytes = 0

            var writeKeyAccum: Float = 0.0
            var writeDistAccum: Float = 0.0
            var writeQueryAccum: Float = 0.0
            var countKey = 0
            var countDist = 0
            var countQuery = 0
            var retentionAccum: Float = 0.0

            for _ in 0..<examplesPerDistance {
                let ex = AssociativeRecallEngine.generateExample(idLength: 6, distractorLength: dist, rng: &rng)
                let promptTokens = encoder.encode(text: ex.prompt).map { Int32($0) }
                let keyTokens = encoder.encode(text: ex.key)

                let inp = MLXArray(promptTokens).reshaped([1, promptTokens.count])
                let (logits, _, writes) = forward(tokens: inp)
                eval(logits, writes)

                // Measure write gate distribution across segments
                let writesArr = writes.squeezed(axis: 0).asArray(Float.self)
                let D = cell.hiddenDim
                let keyStart = 4 // After "KEY:"
                let keyEnd = keyStart + 6
                let distStart = keyEnd + 6 // After "|DIST:"
                let distEnd = distStart + dist
                let queryStart = distEnd + 10 // After "|RETRIEVE:"

                for t in 0..<promptTokens.count {
                    let avgW = (0..<D).map { writesArr[t * D + $0] }.reduce(0.0, +) / Float(D)
                    if t >= keyStart && t < keyEnd {
                        writeKeyAccum += avgW
                        countKey += 1
                    } else if t >= distStart && t < distEnd {
                        writeDistAccum += avgW
                        countDist += 1
                    } else if t >= queryStart {
                        writeQueryAccum += avgW
                        countQuery += 1
                    }
                }

                // Measure state retention: key state vs query state
                let keyStateSlice = forward(tokens: MLXArray(Array(promptTokens[0..<keyEnd])).reshaped([1, keyEnd]))
                eval(keyStateSlice.finalState)
                let normKey = sqrt((keyStateSlice.finalState * keyStateSlice.finalState).sum()).item(Float.self)

                let fullStateSlice = forward(tokens: inp)
                eval(fullStateSlice.finalState)
                let normQuery = sqrt((fullStateSlice.finalState * fullStateSlice.finalState).sum()).item(Float.self)
                let retRatio = normKey > 1e-6 ? normQuery / normKey : 0.0
                retentionAccum += retRatio

                // Autoregressively greedy decode 6 key bytes
                var curLogits = logits[0..., (promptTokens.count - 1), 0...]
                var genBytes = [UInt8]()
                var curState = fullStateSlice.finalState

                for _ in 0..<6 {
                    let nextTok = argMax(curLogits, axis: -1).item(Int.self)
                    let b = UInt8(nextTok % 256)
                    genBytes.append(b)

                    let stepInp = MLXArray([Int32(nextTok)]).reshaped([1, 1])
                    let (stepLogits, nextS, _) = forward(tokens: stepInp, initialState: curState)
                    eval(stepLogits, nextS)
                    curState = nextS
                    curLogits = stepLogits[0..., 0, 0...]
                }

                let keyBytes = keyTokens.map { UInt8($0 % 256) }
                let isExact = (genBytes == keyBytes)
                if isExact { exactMatches += 1 }

                for i in 0..<min(genBytes.count, keyBytes.count) {
                    totalKeyBytes += 1
                    if genBytes[i] == keyBytes[i] {
                        matchedKeyBytes += 1
                    }
                }
            }

            let exactAcc = Float(exactMatches) / Float(examplesPerDistance)
            let byteAcc = totalKeyBytes > 0 ? Float(matchedKeyBytes) / Float(totalKeyBytes) : 0.0
            let meanWKey = countKey > 0 ? writeKeyAccum / Float(countKey) : 0.5
            let meanWDist = countDist > 0 ? writeDistAccum / Float(countDist) : 0.5
            let meanWQuery = countQuery > 0 ? writeQueryAccum / Float(countQuery) : 0.5
            let avgRet = retentionAccum / Float(examplesPerDistance)

            // Measure gradient norm with respect to write gate
            let paramKeys = Array(self.parameters.keys).sorted()
            let paramValues = paramKeys.map { self.parameters[$0]! }
            let lossFn = CrossEntropyLoss()

            let lossAndGrad = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in paramKeys.enumerated() { pDict[k] = params[i] }
                self.parameters = pDict
                let dummyTok = MLXArray([Int32(65), Int32(66), Int32(67)]).reshaped([1, 3])
                let (log, _, _) = self.forward(tokens: dummyTok)
                let tgt = MLXArray([Int32(66), Int32(67), Int32(68)]).reshaped([1, 3])
                let l = lossFn(logits: log, targets: tgt)
                return [l]
            }, argumentNumbers: Array(0..<paramValues.count))

            let (_, grads) = lossAndGrad(paramValues)
            var gradNormW: Float = 0.0
            if let idx = paramKeys.firstIndex(of: "cell.wWrite") {
                let g = grads[idx]
                eval(g)
                gradNormW = sqrt((g * g).sum()).item(Float.self)
            }

            results.append(ValidationMetrics(
                distance: dist,
                exactMatchAccuracy: exactAcc,
                byteAccuracy: byteAcc,
                randomByteBaseline: 1.0 / 62.0, // 1.61%
                randomExactBaseline: pow(1.0 / 62.0, 6.0), // 1.76e-11
                meanWriteGateKey: meanWKey,
                meanWriteGateDistractor: meanWDist,
                meanWriteGateQuery: meanWQuery,
                stateRetentionRatio: avgRet,
                gradientNormWrite: gradNormW,
                exactMatches: exactMatches,
                totalEvaluated: examplesPerDistance
            ))
        }

        return results
    }

    /// Multi-seed associative recall evaluation across specified distances (e.g. 16 to 4096 bytes).
    public func evaluateMultiSeed(
        distances: [Int] = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
        seeds: [UInt64] = [42, 1337, 2026],
        examplesPerDistance: Int = 10
    ) -> [Int: (exactMatch: Float, byteAcc: Float, wKey: Float, wDist: Float, retRatio: Float)] {
        var distanceStats: [Int: [(exact: Float, byte: Float, wKey: Float, wDist: Float, ret: Float)]] = [:]
        for d in distances { distanceStats[d] = [] }

        for seed in seeds {
            let res = evaluateDistances(distances: distances, examplesPerDistance: examplesPerDistance, seed: seed)
            for m in res {
                distanceStats[m.distance]?.append((
                    exact: m.exactMatchAccuracy,
                    byte: m.byteAccuracy,
                    wKey: m.meanWriteGateKey,
                    wDist: m.meanWriteGateDistractor,
                    ret: m.stateRetentionRatio
                ))
            }
        }

        var aggregated: [Int: (exactMatch: Float, byteAcc: Float, wKey: Float, wDist: Float, retRatio: Float)] = [:]
        for (dist, entries) in distanceStats {
            guard !entries.isEmpty else { continue }
            let count = Float(entries.count)
            let meanExact = entries.map { $0.exact }.reduce(0, +) / count
            let meanByte = entries.map { $0.byte }.reduce(0, +) / count
            let meanWKey = entries.map { $0.wKey }.reduce(0, +) / count
            let meanWDist = entries.map { $0.wDist }.reduce(0, +) / count
            let meanRet = entries.map { $0.ret }.reduce(0, +) / count
            aggregated[dist] = (meanExact, meanByte, meanWKey, meanWDist, meanRet)
        }
        return aggregated
    }

    /// Trains the SelectiveMemoryCell write protection and read projections
    /// on synthetic associative recall tasks with contrastive retention regularization.
    @discardableResult
    public func train(
        numSteps: Int = 120,
        learningRate: Float = 0.008,
        retentionRegWeight: Float = 2.5,
        seed: UInt64 = 42
    ) -> [Float] {
        var rng = seed
        let optimizer = AdamWOptimizer(learningRate: learningRate, weightDecay: 0.001)
        var lossHistory = [Float]()
        lossHistory.reserveCapacity(numSteps)

        let trainDistances = [16, 24, 32, 48, 64, 128]

        for step in 0..<numSteps {
            let dist = trainDistances[step % trainDistances.count]
            let ex = AssociativeRecallEngine.generateExample(idLength: 6, distractorLength: dist, rng: &rng)
            let fullTokens = encoder.encode(text: ex.fullSequence).map { Int32($0) }
            guard fullTokens.count > 1 else { continue }

            let inpSlice = Array(fullTokens.dropLast())
            let tgtSlice = Array(fullTokens.dropFirst())
            let inpTensor = MLXArray(inpSlice).reshaped([1, inpSlice.count])
            let tgtTensor = MLXArray(tgtSlice).reshaped([1, tgtSlice.count])

            let paramKeys = Array(self.parameters.keys).sorted()
            let paramVals = paramKeys.map { self.parameters[$0]! }

            let keyStart = 4
            let keyEnd = keyStart + 6
            let distStart = keyEnd + 6
            let distEnd = distStart + dist
            let promptLen = encoder.encode(text: ex.prompt).count
            let regW = retentionRegWeight

            let lossGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in paramKeys.enumerated() { pDict[k] = params[i] }
                self.parameters = pDict

                let (logits, _, writes) = self.forward(tokens: inpTensor)
                let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
                let tgtExp = expandedDimensions(tgtTensor, axis: -1)
                let targetLogProbs = takeAlong(logProbs, tgtExp, axis: -1).squeezed(axis: -1)

                let retrieveStartIdx = max(promptLen - 1, 0)
                let taskLogProbs = targetLogProbs[0..., retrieveStartIdx...]
                let taskLoss = -mean(taskLogProbs)

                let T = inpSlice.count
                var regLoss = MLXArray(Float(0.0))
                if distEnd <= T && distStart < distEnd {
                    let distWrites = writes[0..., distStart..<distEnd, 0...]
                    let distPenalty = mean(distWrites * distWrites)
                    regLoss = regLoss + (MLXArray(regW) * distPenalty)
                }
                if keyEnd <= T && keyStart < keyEnd {
                    let keyWrites = writes[0..., keyStart..<keyEnd, 0...]
                    let keyEncouragement = mean((MLXArray(Float(1.0)) - keyWrites) * (MLXArray(Float(1.0)) - keyWrites))
                    regLoss = regLoss + (MLXArray(regW) * keyEncouragement)
                }

                let totalLoss = taskLoss + regLoss
                return [totalLoss, taskLoss]
            }, argumentNumbers: Array(0..<paramVals.count))

            let (lossArr, gradArr) = lossGradFn(paramVals)
            let taskLossVal = lossArr[1].item(Float.self)
            lossHistory.append(taskLossVal)

            var gradDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() { gradDict[k] = gradArr[i] }
            optimizer.update(parameters: &self.parameters, gradients: gradDict)
        }

        return lossHistory
    }
}
