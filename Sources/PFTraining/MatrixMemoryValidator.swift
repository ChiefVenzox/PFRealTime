import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Validates PFAdaptiveMatrixMemory on randomized associative recall tasks across 16 to 4096 bytes,
/// evaluating multi-key associative capacity, error-corrective write stability, and long-range distractor resistance.
public final class MatrixMemoryValidator: @unchecked Sendable {
    public struct ValidationMetrics: Sendable {
        public let distance: Int
        public let exactMatchAccuracy: Float
        public let byteAccuracy: Float
        public let randomByteBaseline: Float      // 1.61%
        public let randomExactBaseline: Float     // 1.76e-11
        public let meanWriteGateKey: Float        // eta_t on key tokens
        public let meanWriteGateDistractor: Float // eta_t on distractor tokens
        public let meanRetGate: Float             // lambda_t retention
        public let stateNormRatio: Float          // ||M_query|| / ||M_key||
        public let exactMatches: Int
        public let totalEvaluated: Int
        public let retrievalConfidence: Float
    }

    public let memory: PFAdaptiveMatrixMemory
    public let embedding: ByteEmbedding
    public let outputHead: OutputProjection
    public let encoder = ByteEncoder()
    public let decoder = ByteDecoder()

    public init(
        embeddingDim: Int = 64,
        keyDim: Int = 32,
        valueDim: Int = 32,
        vocabSize: Int = 264,
        useErrorCorrection: Bool = true
    ) {
        self.memory = PFAdaptiveMatrixMemory(
            inputDim: embeddingDim,
            keyDim: keyDim,
            valueDim: valueDim,
            useErrorCorrection: useErrorCorrection
        )
        self.embedding = ByteEmbedding(vocabSize: vocabSize, embeddingDim: embeddingDim, includeTemporal: false)
        self.outputHead = OutputProjection(hiddenDim: embeddingDim, vocabSize: vocabSize)
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            for (k, v) in embedding.parameters { dict["emb.\(k)"] = v }
            for (k, v) in memory.parameters { dict["mem.\(k)"] = v }
            for (k, v) in outputHead.parameters { dict["out.\(k)"] = v }
            return dict
        }
        set {
            var embDict = [String: MLXArray]()
            var memDict = [String: MLXArray]()
            var outDict = [String: MLXArray]()
            for (k, v) in newValue {
                if k.hasPrefix("emb.") { embDict[String(k.dropFirst(4))] = v }
                else if k.hasPrefix("mem.") { memDict[String(k.dropFirst(4))] = v }
                else if k.hasPrefix("out.") { outDict[String(k.dropFirst(4))] = v }
            }
            if !embDict.isEmpty { embedding.parameters = embDict }
            if !memDict.isEmpty { memory.parameters = memDict }
            if !outDict.isEmpty { outputHead.parameters = outDict }
        }
    }

    /// Forward pass through embedding, adaptive matrix memory, and output head.
    public func forward(
        tokens: MLXArray,
        initialState: MLXArray? = nil
    ) -> (logits: MLXArray, finalState: MLXArray, writeGates: MLXArray, retGates: MLXArray) {
        let xSeq = embedding(tokens: tokens) // [B, T, D_in]
        let (outputs, finalState, writeGates, retGates) = memory.forwardSequence(xSequence: xSeq, initialState: initialState)
        let logits = outputHead(outputs)
        return (logits, finalState, writeGates, retGates)
    }

    /// Supervised contrastive training of matrix memory write & retrieval projections
    public func trainOnAssociativeTasks(steps: Int = 120, lr: Float = 0.005) {
        var rng: UInt64 = 42
        let distances = [16, 32, 64, 128, 256]
        let opt = AdamWOptimizer(learningRate: lr, weightDecay: 0.001)
        let lossFn = CrossEntropyLoss()

        for step in 1...steps {
            let dist = distances[step % distances.count]
            let ex = AssociativeRecallEngine.generateExample(idLength: 6, distractorLength: dist, rng: &rng)
            let promptToks = encoder.encode(text: ex.prompt).map { Int32($0) }
            let keyToks = encoder.encode(text: ex.key).map { Int32($0) }

            // Full sequence: prompt + key
            let fullToks = promptToks + keyToks
            let inpToks = Array(fullToks.dropLast())
            let tgtToks = Array(fullToks.dropFirst())

            let inpArr = MLXArray(inpToks).reshaped([1, inpToks.count])
            let tgtArr = MLXArray(tgtToks).reshaped([1, tgtToks.count])

            let paramKeys = Array(self.parameters.keys).sorted()
            let paramVals = paramKeys.map { self.parameters[$0]! }

            let lossAndGrad = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in paramKeys.enumerated() { pDict[k] = params[i] }
                self.parameters = pDict

                let (logits, _, writeGates, _) = self.forward(tokens: inpArr)

                // Standard cross-entropy
                let ceLoss = lossFn(logits: logits, targets: tgtArr)

                // Contrastive gating loss: keys should have high write gate, distractors low
                let keyStart = 4
                let keyEnd = keyStart + 6
                let distStart = keyEnd + 6
                let distEnd = distStart + dist

                let wKey = writeGates[0..., keyStart..<keyEnd, 0...].mean()
                let wDist = writeGates[0..., distStart..<min(distEnd, inpToks.count), 0...].mean()

                let gatingPenalty = (MLXArray(Float(1.0)) - wKey) * MLXArray(Float(2.0)) + wDist * MLXArray(Float(3.0))
                let totalLoss = ceLoss + gatingPenalty
                return [totalLoss]
            }, argumentNumbers: Array(0..<paramVals.count))

            let (lossVal, grads) = lossAndGrad(paramVals)
            eval(lossVal[0])

            var gradDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() { gradDict[k] = grads[i] }
            opt.update(parameters: &self.parameters, gradients: gradDict)
        }
    }

    /// Evaluates recall metrics across specified distances.
    public func evaluateDistances(
        distances: [Int],
        examplesPerDistance: Int = 35,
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
            var retAccum: Float = 0.0
            var countKey = 0
            var countDist = 0
            var normRatioAccum: Float = 0.0
            var confAccum: Float = 0.0

            for _ in 0..<examplesPerDistance {
                let ex = AssociativeRecallEngine.generateExample(idLength: 6, distractorLength: dist, rng: &rng)
                let promptTokens = encoder.encode(text: ex.prompt).map { Int32($0) }
                let keyTokens = encoder.encode(text: ex.key)

                let inp = MLXArray(promptTokens).reshaped([1, promptTokens.count])
                let (logits, fullState, writes, rets) = forward(tokens: inp)
                eval(logits, fullState, writes, rets)

                let keyStart = 4
                let keyEnd = keyStart + 6
                let distStart = keyEnd + 6
                let distEnd = distStart + dist

                let writesArr = writes.squeezed(axis: 0).squeezed(axis: -1).asArray(Float.self)
                let retsArr = rets.squeezed(axis: 0).squeezed(axis: -1).asArray(Float.self)

                for t in 0..<promptTokens.count {
                    if t >= keyStart && t < keyEnd {
                        writeKeyAccum += writesArr[t]
                        countKey += 1
                    } else if t >= distStart && t < min(distEnd, promptTokens.count) {
                        writeDistAccum += writesArr[t]
                        countDist += 1
                    }
                }
                retAccum += retsArr.reduce(0.0, +) / Float(max(1, retsArr.count))

                // Measure state norm retention
                let keySlice = Array(promptTokens[0..<keyEnd])
                let (_, keyState, _, _) = forward(tokens: MLXArray(keySlice).reshaped([1, keyEnd]))
                eval(keyState)
                let normKey = sqrt((keyState * keyState).sum()).item(Float.self)
                let normQuery = sqrt((fullState * fullState).sum()).item(Float.self)
                let ratio = normKey > 1e-6 ? normQuery / normKey : 1.0
                normRatioAccum += ratio

                // Autoregressively greedy decode 6 key bytes
                var curLogits = logits[0..., (promptTokens.count - 1), 0...]
                var genBytes = [UInt8]()
                var curState = fullState

                for _ in 0..<6 {
                    let probs = softmax(curLogits, axis: -1)
                    eval(probs)
                    let maxProb = probs.max().item(Float.self)
                    confAccum += maxProb

                    let nextTok = argMax(curLogits, axis: -1).item(Int.self)
                    let b = UInt8(nextTok % 256)
                    genBytes.append(b)

                    let stepInp = MLXArray([Int32(nextTok)]).reshaped([1, 1])
                    let (stepLogits, nextS, _, _) = forward(tokens: stepInp, initialState: curState)
                    eval(stepLogits, nextS)
                    curState = nextS
                    curLogits = stepLogits[0..., 0, 0...]
                }

                let keyBytes = keyTokens.map { UInt8($0 % 256) }
                if genBytes == keyBytes { exactMatches += 1 }

                for i in 0..<min(genBytes.count, keyBytes.count) {
                    totalKeyBytes += 1
                    if genBytes[i] == keyBytes[i] { matchedKeyBytes += 1 }
                }
            }

            let exactAcc = Float(exactMatches) / Float(examplesPerDistance)
            let byteAcc = totalKeyBytes > 0 ? Float(matchedKeyBytes) / Float(totalKeyBytes) : 0.0
            let meanWKey = countKey > 0 ? writeKeyAccum / Float(countKey) : 0.5
            let meanWDist = countDist > 0 ? writeDistAccum / Float(countDist) : 0.5
            let meanRet = retAccum / Float(examplesPerDistance)
            let avgRatio = normRatioAccum / Float(examplesPerDistance)
            let avgConf = (examplesPerDistance * 6) > 0 ? confAccum / Float(examplesPerDistance * 6) : 0.0

            results.append(ValidationMetrics(
                distance: dist,
                exactMatchAccuracy: exactAcc,
                byteAccuracy: byteAcc,
                randomByteBaseline: 1.0 / 62.0,
                randomExactBaseline: pow(1.0 / 62.0, 6.0),
                meanWriteGateKey: meanWKey,
                meanWriteGateDistractor: meanWDist,
                meanRetGate: meanRet,
                stateNormRatio: avgRatio,
                exactMatches: exactMatches,
                totalEvaluated: examplesPerDistance,
                retrievalConfidence: avgConf
            ))
        }

        return results
    }

    /// Evaluates across 3 seeds to total >= 105 examples per distance
    public func evaluateMultiSeed(
        distances: [Int] = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
        seeds: [UInt64] = [42, 1337, 2026],
        examplesPerDistance: Int = 35
    ) -> [Int: (exactMatch: Float, byteAcc: Float, wKey: Float, wDist: Float, retGate: Float, totalEx: Int)] {
        var distanceStats: [Int: [(exact: Float, byte: Float, wKey: Float, wDist: Float, ret: Float, count: Int)]] = [:]
        for d in distances { distanceStats[d] = [] }

        for seed in seeds {
            let res = evaluateDistances(distances: distances, examplesPerDistance: examplesPerDistance, seed: seed)
            for m in res {
                distanceStats[m.distance]?.append((
                    exact: m.exactMatchAccuracy,
                    byte: m.byteAccuracy,
                    wKey: m.meanWriteGateKey,
                    wDist: m.meanWriteGateDistractor,
                    ret: m.meanRetGate,
                    count: m.totalEvaluated
                ))
            }
        }

        var aggregated: [Int: (exactMatch: Float, byteAcc: Float, wKey: Float, wDist: Float, retGate: Float, totalEx: Int)] = [:]
        for (dist, entries) in distanceStats {
            guard !entries.isEmpty else { continue }
            let count = Float(entries.count)
            let totalEx = entries.map { $0.count }.reduce(0, +)
            let meanExact = entries.map { $0.exact }.reduce(0, +) / count
            let meanByte = entries.map { $0.byte }.reduce(0, +) / count
            let meanWKey = entries.map { $0.wKey }.reduce(0, +) / count
            let meanWDist = entries.map { $0.wDist }.reduce(0, +) / count
            let meanRet = entries.map { $0.ret }.reduce(0, +) / count

            aggregated[dist] = (meanExact, meanByte, meanWKey, meanWDist, meanRet, totalEx)
        }

        return aggregated
    }
}
