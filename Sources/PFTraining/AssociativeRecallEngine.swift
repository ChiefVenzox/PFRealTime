import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// Represents a single synthetic associative recall task item.
public struct AssociativeRecallExample: Sendable {
    public let key: String
    public let distractorLength: Int
    public let prompt: String
    public let fullSequence: String

    public init(key: String, distractorLength: Int, prompt: String, fullSequence: String) {
        self.key = key
        self.distractorLength = distractorLength
        self.prompt = prompt
        self.fullSequence = fullSequence
    }
}

/// Evaluation metrics for an associative recall experiment.
public struct AssociativeRecallResult: Sendable {
    public let distance: Int
    public let totalEvaluated: Int
    public let exactMatches: Int
    public let exactMatchAccuracy: Float
    public let byteAccuracy: Float
    public let averageLoss: Float
    public let samplePairs: [(expected: String, generated: String)]
    public let dominantFailurePattern: String

    public init(
        distance: Int,
        totalEvaluated: Int,
        exactMatches: Int,
        exactMatchAccuracy: Float,
        byteAccuracy: Float,
        averageLoss: Float,
        samplePairs: [(expected: String, generated: String)],
        dominantFailurePattern: String
    ) {
        self.distance = distance
        self.totalEvaluated = totalEvaluated
        self.exactMatches = exactMatches
        self.exactMatchAccuracy = exactMatchAccuracy
        self.byteAccuracy = byteAccuracy
        self.averageLoss = averageLoss
        self.samplePairs = samplePairs
        self.dominantFailurePattern = dominantFailurePattern
    }
}

/// Generates randomized associative recall tasks and performs rigorous evaluations
/// on unseen keys and distractor sequences across specified retention distances.
public final class AssociativeRecallEngine: @unchecked Sendable {
    private static let keyChars = Array("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    private static let distractorWords = [
        "quantum", "neural", "tensor", "vector", "state", "signal", "matrix", "stream",
        "buffer", "memory", "packet", "event", "clock", "kernel", "binary", "system",
        "entropy", "process", "cycle", "logic", "dynamic", "static", "compute", "delta"
    ]

    public init() {}

    /// Generates a single associative recall example with a guaranteed fresh random key.
    public static func generateExample(
        idLength: Int = 6,
        distractorLength: Int,
        rng: inout UInt64
    ) -> AssociativeRecallExample {
        func nextRand() -> UInt64 {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return rng
        }

        // 1. Generate random key
        var keyChars = [Character]()
        keyChars.reserveCapacity(idLength)
        for _ in 0..<idLength {
            let idx = Int(nextRand() % UInt64(Self.keyChars.count))
            keyChars.append(Self.keyChars[idx])
        }
        let key = String(keyChars)

        // 2. Generate distractor sequence of requested length
        var distractor = ""
        while distractor.utf8.count < distractorLength {
            let wordIdx = Int(nextRand() % UInt64(Self.distractorWords.count))
            let word = Self.distractorWords[wordIdx]
            if distractor.isEmpty {
                distractor = word
            } else {
                distractor += " " + word
            }
        }
        // Trim or pad to exact distractor byte length
        var distBytes = Array(distractor.utf8)
        if distBytes.count > distractorLength {
            distBytes = Array(distBytes[0..<distractorLength])
        } else if distBytes.count < distractorLength {
            distBytes.append(contentsOf: Array(repeating: UInt8(ascii: "."), count: distractorLength - distBytes.count))
        }
        let finalDistractor = String(decoding: distBytes, as: UTF8.self)

        let prompt = "KEY:\(key)|DIST:\(finalDistractor)|RETRIEVE:"
        let full = "\(prompt)\(key)\n"

        return AssociativeRecallExample(
            key: key,
            distractorLength: distractorLength,
            prompt: prompt,
            fullSequence: full
        )
    }

    /// Generates a dataset of independent examples with distinct random keys.
    public static func generateDataset(
        numExamples: Int,
        idLength: Int = 6,
        distractorDistances: [Int],
        seed: UInt64
    ) -> [AssociativeRecallExample] {
        var rng = seed
        var dataset = [AssociativeRecallExample]()
        dataset.reserveCapacity(numExamples)

        for i in 0..<numExamples {
            let dist = distractorDistances[i % distractorDistances.count]
            let ex = generateExample(idLength: idLength, distractorLength: dist, rng: &rng)
            dataset.append(ex)
        }
        return dataset
    }

    /// Evaluates exact-match retrieval, byte accuracy, and cross-entropy loss over a batch of test examples.
    public func evaluateRecall(
        model: PFRealTimeModel,
        testExamples: [AssociativeRecallExample]
    ) -> AssociativeRecallResult {
        guard !testExamples.isEmpty else {
            return AssociativeRecallResult(
                distance: 0, totalEvaluated: 0, exactMatches: 0,
                exactMatchAccuracy: 0, byteAccuracy: 0, averageLoss: 0,
                samplePairs: [], dominantFailurePattern: "Empty"
            )
        }

        let encoder = ByteEncoder()
        let decoder = ByteDecoder()
        let dist = testExamples[0].distractorLength
        let numExamples = testExamples.count
        let idLen = testExamples[0].key.utf8.count

        // Vectorized forward pass across batch
        var allPromptTokens = [[Int32]]()
        allPromptTokens.reserveCapacity(numExamples)
        for ex in testExamples {
            allPromptTokens.append(encoder.encode(text: ex.prompt).map { Int32($0) })
        }

        let promptLen = allPromptTokens[0].count
        var flatTokens = [Int32]()
        flatTokens.reserveCapacity(numExamples * promptLen)
        for tokens in allPromptTokens {
            flatTokens.append(contentsOf: tokens)
        }

        let batchTokens = MLXArray(flatTokens).reshaped([numExamples, promptLen])
        var (currentLogits, currentState) = model.forwardPrompt(
            tokens: batchTokens,
            initialState: model.createInitialState(batchSize: numExamples)
        )
        eval(currentState.state, currentLogits)

        var generatedTokens = Array(repeating: [Int](), count: numExamples)
        var totalKeyLoss: Float = 0.0
        var totalKeyTargetCount: Int = 0

        // Step through the idLen generation steps
        for step in 0..<idLen {
            eval(currentLogits)
            let logProbs = currentLogits - logSumExp(currentLogits, axis: -1, keepDims: true)
            eval(logProbs)
            let logProbsFlat = logProbs.asArray(Float.self)
            let vocabSize = currentLogits.dim(1)

            // Compute loss against expected target byte
            for b in 0..<numExamples {
                let expKeyBytes = Array(testExamples[b].key.utf8)
                if step < expKeyBytes.count {
                    let targetByte = Int(expKeyBytes[step])
                    let logP = logProbsFlat[b * vocabSize + targetByte]
                    totalKeyLoss += -Float(logP)
                    totalKeyTargetCount += 1
                }
            }

            let nextTokensTensor = argMax(currentLogits, axis: -1)
            eval(nextTokensTensor)
            let nextTokenValues: [Int32]
            if nextTokensTensor.dtype == .int32 {
                nextTokenValues = nextTokensTensor.asArray(Int32.self)
            } else if nextTokensTensor.dtype == .uint32 {
                nextTokenValues = nextTokensTensor.asArray(UInt32.self).map { Int32($0) }
            } else {
                nextTokenValues = nextTokensTensor.asArray(Int.self).map { Int32($0) }
            }

            for b in 0..<numExamples {
                generatedTokens[b].append(Int(nextTokenValues[b]))
            }

            let stepInput = MLXArray(nextTokenValues).reshaped([numExamples, 1])
            let (stepLogits, nextState) = model.forwardPrompt(tokens: stepInput, initialState: currentState)
            eval(nextState.state, stepLogits)
            currentState = nextState
            currentLogits = stepLogits
        }

        var exactMatches = 0
        var totalMatchingBytes = 0
        var samplePairs = [(String, String)]()
        var failureCounts = [String: Int]()

        for b in 0..<numExamples {
            let key = testExamples[b].key
            let keyBytes = Array(key.utf8)
            let genTokens = generatedTokens[b].filter { $0 != ByteEncoder.eosTokenId }
            let generated = decoder.decodeToString(genTokens)

            let isExact = (generated == key)
            if isExact { exactMatches += 1 }

            var matchingBytesInSample = 0
            for i in 0..<min(keyBytes.count, genTokens.count) {
                if genTokens[i] >= 0 && genTokens[i] <= 255 && keyBytes[i] == UInt8(genTokens[i]) {
                    matchingBytesInSample += 1
                }
            }
            totalMatchingBytes += matchingBytesInSample

            if b < 3 {
                samplePairs.append((key, generated))
            }

            // Categorize failure pattern
            if !isExact {
                let pattern: String
                if generated.isEmpty {
                    pattern = "EmptyOutput"
                } else if generated.contains("KEY") || generated.contains("DIST") {
                    pattern = "PromptEcho"
                } else if Set(generated).count <= 1 {
                    pattern = "RepetitiveCollapse"
                } else {
                    pattern = "AttenuatedNoise"
                }
                failureCounts[pattern, default: 0] += 1
            }
        }

        let exactAcc = Float(exactMatches) / Float(numExamples)
        let byteAcc = Float(totalMatchingBytes) / Float(numExamples * idLen)
        let avgLoss = totalKeyTargetCount > 0 ? (totalKeyLoss / Float(totalKeyTargetCount)) : 0.0

        let dominantPattern = failureCounts.max(by: { $0.value < $1.value })?.key ?? "None (100% Exact)"

        return AssociativeRecallResult(
            distance: dist,
            totalEvaluated: numExamples,
            exactMatches: exactMatches,
            exactMatchAccuracy: exactAcc,
            byteAccuracy: byteAcc,
            averageLoss: avgLoss,
            samplePairs: samplePairs,
            dominantFailurePattern: dominantPattern
        )
    }
}
