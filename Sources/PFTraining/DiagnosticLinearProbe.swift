import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Diagnostic Linear Probe to test whether key information is physically preserved in the
/// recurrent hidden state after distractor sequences, or whether it has been destroyed.
public final class DiagnosticLinearProbe: @unchecked Sendable {
    public let stateDim: Int
    public let keyLength: Int
    public let vocabSize: Int
    
    // Linear classification weights with absorbed bias for each key byte position: [keyLength, stateDim + 1, vocabSize]
    public var probeWeights: MLXArray // [keyLength, stateDim + 1, vocabSize]
    
    public init(stateDim: Int, keyLength: Int = 6, vocabSize: Int = 264) {
        self.stateDim = stateDim
        self.keyLength = keyLength
        self.vocabSize = vocabSize
        
        let scale = Float(1.0 / sqrt(Double(stateDim + 1)))
        self.probeWeights = MLXRandom.uniform(low: -scale, high: scale, [keyLength, stateDim + 1, vocabSize])
    }
    
    /// Forward prediction of key byte logits given a batch of hidden states:
    /// - Parameter hiddenStates: Tensor of shape [Batch, stateDim]
    /// - Returns: Logits tensor of shape [Batch, keyLength, vocabSize]
    public func forward(hiddenStates: MLXArray) -> MLXArray {
        let B = hiddenStates.dim(0)
        let ones = MLXArray.ones([B, 1])
        let xAug = concatenated([hiddenStates, ones], axis: -1) // [B, stateDim + 1]
        
        var stepLogits = [MLXArray]()
        stepLogits.reserveCapacity(keyLength)
        
        for k in 0..<keyLength {
            let wK = probeWeights[k] // [stateDim + 1, vocabSize]
            let logitsK = matmul(xAug, wK) // [B, vocabSize]
            stepLogits.append(expandedDimensions(logitsK, axis: 1))
        }
        
        return concatenated(stepLogits, axis: 1) // [B, keyLength, vocabSize]
    }
    
    public var parameters: [String: MLXArray] {
        get {
            ["probeWeights": probeWeights]
        }
        set {
            if let w = newValue["probeWeights"] { probeWeights = w }
        }
    }
    
    /// Extracts the flat hidden state vector from a NeuralState.
    public static func extractStateVector(from state: NeuralState) -> MLXArray {
        let numLayers = state.state.dim(0)
        var slices = [MLXArray]()
        slices.reserveCapacity(numLayers)
        for l in 0..<numLayers {
            slices.append(state.state[l])
        }
        let flattened = concatenated(slices, axis: -1) // [B, numLayers * dim]
        return flattened
    }
    
    /// Trains the linear probe on a set of examples using extracted hidden states from a frozen model.
    public func train(
        model: PFRealTimeModel,
        trainExamples: [AssociativeRecallExample],
        epochs: Int = 30,
        learningRate: Float = 0.01
    ) {
        guard !trainExamples.isEmpty else { return }
        let encoder = ByteEncoder()
        let numExamples = trainExamples.count
        let promptTokens = trainExamples.map { encoder.encode(text: $0.prompt).map { Int32($0) } }
        let promptLen = promptTokens[0].count
        
        var flatTokens = [Int32]()
        flatTokens.reserveCapacity(numExamples * promptLen)
        for tokens in promptTokens {
            flatTokens.append(contentsOf: tokens)
        }
        
        // 1. Ingest prompt with frozen base model to extract hidden state right before retrieval
        let batchTokens = MLXArray(flatTokens).reshaped([numExamples, promptLen])
        let (_, finalState) = model.forwardPrompt(
            tokens: batchTokens,
            initialState: model.createInitialState(batchSize: numExamples)
        )
        eval(finalState.state)
        let xStates = Self.extractStateVector(from: finalState)
        let xAug = concatenated([xStates, MLXArray.ones([numExamples, 1])], axis: -1)
        eval(xAug)
        
        // 2. Prepare target labels [Batch, keyLength]
        var targetBytes = [Int32]()
        targetBytes.reserveCapacity(numExamples * keyLength)
        for ex in trainExamples {
            let keyBytes = Array(ex.key.utf8)
            for k in 0..<keyLength {
                let b = (k < keyBytes.count) ? Int32(keyBytes[k]) : Int32(ByteEncoder.eosTokenId)
                targetBytes.append(b)
            }
        }
        let targets = MLXArray(targetBytes).reshaped([numExamples, keyLength])
        eval(targets)
        
        // 3. Train probe weights with gradient descent
        let numK = keyLength
        let lossGradFunc = grad { (w: MLXArray) -> MLXArray in
            var stepLogits = [MLXArray]()
            stepLogits.reserveCapacity(numK)
            for k in 0..<numK {
                let wK = w[k] // [stateDim + 1, vocabSize]
                let logitsK = matmul(xAug, wK) // [B, vocabSize]
                stepLogits.append(expandedDimensions(logitsK, axis: 1))
            }
            let logits = concatenated(stepLogits, axis: 1)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExp = expandedDimensions(targets, axis: -1)
            let gathered = takeAlong(logProbs, targetsExp, axis: -1).squeezed(axis: -1)
            return -gathered.mean()
        }
        
        for _ in 0..<epochs {
            let wGrad = lossGradFunc(self.probeWeights)
            eval(wGrad)
            self.probeWeights = self.probeWeights - (MLXArray(learningRate) * wGrad)
            eval(self.probeWeights)
        }
    }
    
    public struct ProbeEvaluationResult: Sendable {
        public let distance: Int
        public let totalEvaluated: Int
        public let exactMatchAccuracy: Float
        public let byteAccuracy: Float
        public let averageLoss: Float
        public let randomByteBaseline: Float = 1.0 / 256.0      // 0.39%
        public let alphanumericBaseline: Float = 1.0 / 62.0     // 1.61%
        public let randomExactBaseline: Float = pow(1.0 / 62.0, 6.0) // ~1.76e-11
        public let samplePredictions: [(expected: String, predicted: String)]
    }
    
    /// Evaluates the trained probe on unseen test examples.
    public func evaluate(
        model: PFRealTimeModel,
        testExamples: [AssociativeRecallExample]
    ) -> ProbeEvaluationResult {
        guard !testExamples.isEmpty else {
            return ProbeEvaluationResult(distance: 0, totalEvaluated: 0, exactMatchAccuracy: 0, byteAccuracy: 0, averageLoss: 0, samplePredictions: [])
        }
        let encoder = ByteEncoder()
        let decoder = ByteDecoder()
        let numExamples = testExamples.count
        let promptTokens = testExamples.map { encoder.encode(text: $0.prompt).map { Int32($0) } }
        let promptLen = promptTokens[0].count
        let dist = testExamples[0].distractorLength
        
        var flatTokens = [Int32]()
        flatTokens.reserveCapacity(numExamples * promptLen)
        for tokens in promptTokens {
            flatTokens.append(contentsOf: tokens)
        }
        
        let batchTokens = MLXArray(flatTokens).reshaped([numExamples, promptLen])
        let (_, finalState) = model.forwardPrompt(
            tokens: batchTokens,
            initialState: model.createInitialState(batchSize: numExamples)
        )
        eval(finalState.state)
        let xStates = Self.extractStateVector(from: finalState)
        eval(xStates)
        
        let logits = forward(hiddenStates: xStates) // [B, keyLength, vocabSize]
        eval(logits)
        let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
        eval(logProbs)
        
        let predTokens = argMax(logits, axis: -1) // [B, keyLength]
        eval(predTokens)
        let predTokensArray = predTokens.asArray(Int32.self)
        
        var exactMatches = 0
        var totalBytes = 0
        var matchingBytes = 0
        var totalLoss: Float = 0.0
        var samples = [(expected: String, predicted: String)]()
        let logProbsFlat = logProbs.asArray(Float.self)
        
        for b in 0..<numExamples {
            let key = testExamples[b].key
            let keyBytes = Array(key.utf8)
            var predBytesForSample = [Int]()
            var isExact = true
            
            for k in 0..<keyLength {
                let predB = Int(predTokensArray[b * keyLength + k])
                predBytesForSample.append(predB)
                let expB = (k < keyBytes.count) ? Int(keyBytes[k]) : ByteEncoder.eosTokenId
                
                totalBytes += 1
                if predB == expB {
                    matchingBytes += 1
                } else {
                    isExact = false
                }
                
                let logP = logProbsFlat[(b * keyLength + k) * vocabSize + expB]
                totalLoss += -Float(logP)
            }
            
            if isExact { exactMatches += 1 }
            if b < 3 {
                let predStr = decoder.decodeToString(predBytesForSample.filter { $0 != ByteEncoder.eosTokenId })
                samples.append((expected: key, predicted: predStr))
            }
        }
        
        let exactAcc = Float(exactMatches) / Float(numExamples)
        let byteAcc = totalBytes > 0 ? (Float(matchingBytes) / Float(totalBytes)) : 0.0
        let avgLoss = totalBytes > 0 ? (totalLoss / Float(totalBytes)) : 0.0
        
        return ProbeEvaluationResult(
            distance: dist,
            totalEvaluated: numExamples,
            exactMatchAccuracy: exactAcc,
            byteAccuracy: byteAcc,
            averageLoss: avgLoss,
            samplePredictions: samples
        )
    }
}
