import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Result structure for controlled contextual learning evaluation across distractor distances.
public struct ContextualDistanceBenchmark: Sendable, Codable {
    public let distance: Int
    public let sampleCount: Int
    public let correctContextExactAcc: Float
    public let correctContextByteAcc: Float
    public let shuffledContextExactAcc: Float
    public let shuffledContextByteAcc: Float
    public let resetContextExactAcc: Float
    public let resetContextByteAcc: Float
    public let chanceExactAcc: Float
    public let mostFrequentByteAcc: Float
    public let confidenceIntervalLow: Float
    public let confidenceIntervalHigh: Float
    public let hasContextualAdvantage: Bool
    public let notes: String
}

/// Comprehensive controlled suite for validating contextual intelligence and long-horizon persistence.
public final class ControlledContextualLearningSuite: @unchecked Sendable {
    private let encoder = ByteEncoder()
    private let decoder = ByteDecoder()

    public init() {}

    /// Wilson score 95% confidence interval computation for binomial accuracy.
    public func computeConfidenceInterval(accuracy: Float, sampleCount: Int) -> (low: Float, high: Float) {
        guard sampleCount > 0 else { return (0.0, 0.0) }
        let z: Float = 1.96
        let n = Float(sampleCount)
        let p = max(0.0, min(1.0, accuracy))
        let denominator = 1.0 + (z * z) / n
        let center = (p + (z * z) / (2.0 * n)) / denominator
        let spread = (z * sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))) / denominator
        return (max(0.0, center - spread), min(1.0, center + spread))
    }

    /// Evaluates delayed key-value information retrieval across distances 8 to 512 bytes
    /// under 4 context conditions: Correct Context, Shuffled Context, Reset Context, Chance.
    public func evaluateDelayedContextualRetrieval(
        model: PretrainableModel,
        distances: [Int] = [8, 16, 32, 64, 128, 256, 512],
        samplesPerDistance: Int = 30,
        seed: UInt64 = 42
    ) -> [ContextualDistanceBenchmark] {
        var rng = seed
        var results = [ContextualDistanceBenchmark]()
        let chars = Array("abcdefghijklmnopqrstuvwxyz0123456789")

        func nextRand() -> UInt64 {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return rng
        }

        for dist in distances {
            var correctExact = 0
            var correctByteTotal = 0
            var correctByteMatch = 0

            var shuffledExact = 0
            var shuffledByteMatch = 0

            var resetExact = 0
            var resetByteMatch = 0

            // Baseline chance for 1 byte = 1/264 = 0.003787
            let chanceAcc: Float = 1.0 / 264.0
            var freqMap: [UInt8: Int] = [:]

            for _ in 0..<samplesPerDistance {
                // Generate distinct key and target byte
                let keyByte = chars[Int(nextRand() % UInt64(chars.count))]
                let targetByte = chars[Int(nextRand() % UInt64(chars.count))]
                let tgtU8 = UInt8(targetByte.asciiValue!)
                freqMap[tgtU8, default: 0] += 1

                // Distractor sequence
                var distBytes = [UInt8]()
                distBytes.reserveCapacity(dist)
                for _ in 0..<dist {
                    let b = chars[Int(nextRand() % UInt64(chars.count))]
                    distBytes.append(UInt8(b.asciiValue!))
                }

                // Format: "BIND:K->V;NOISE:[dist];QUERY:K->ANS:"
                let prefix = Array("BIND:\(keyByte)->\(targetByte);NOISE:".utf8)
                let suffix = Array(";QUERY:\(keyByte)->ANS:".utf8)

                let correctFullBytes = prefix + distBytes + suffix
                let shuffledDistBytes = distBytes.shuffled()
                let shuffledFullBytes = prefix + shuffledDistBytes + suffix
                let queryOnlyBytes = suffix // for reset context baseline

                let inCorrect = MLXArray(correctFullBytes.map { Int32($0) }).reshaped([1, correctFullBytes.count])
                let inShuffled = MLXArray(shuffledFullBytes.map { Int32($0) }).reshaped([1, shuffledFullBytes.count])
                let inReset = MLXArray(queryOnlyBytes.map { Int32($0) }).reshaped([1, queryOnlyBytes.count])

                // Predict next token after prompt
                let predCorrect = lastTokenPrediction(from: model.forwardTokens(tokens: inCorrect))
                let predShuffled = lastTokenPrediction(from: model.forwardTokens(tokens: inShuffled))
                let predReset = lastTokenPrediction(from: model.forwardTokens(tokens: inReset))

                let isCorrectMatch = (predCorrect == Int32(tgtU8))
                let isShuffledMatch = (predShuffled == Int32(tgtU8))
                let isResetMatch = (predReset == Int32(tgtU8))

                if isCorrectMatch { correctExact += 1; correctByteMatch += 1 }
                if isShuffledMatch { shuffledExact += 1; shuffledByteMatch += 1 }
                if isResetMatch { resetExact += 1; resetByteMatch += 1 }

                correctByteTotal += 1
            }

            let correctAcc = Float(correctExact) / Float(samplesPerDistance)
            let shuffledAcc = Float(shuffledExact) / Float(samplesPerDistance)
            let resetAcc = Float(resetExact) / Float(samplesPerDistance)

            let mostFreqCount = freqMap.values.max() ?? 0
            let mostFreqAcc = Float(mostFreqCount) / Float(samplesPerDistance)

            let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: correctAcc, sampleCount: samplesPerDistance)
            let hasAdvantage = (correctAcc > resetAcc) && (correctAcc > chanceAcc)

            results.append(ContextualDistanceBenchmark(
                distance: dist,
                sampleCount: samplesPerDistance,
                correctContextExactAcc: correctAcc,
                correctContextByteAcc: Float(correctByteMatch) / Float(correctByteTotal),
                shuffledContextExactAcc: shuffledAcc,
                shuffledContextByteAcc: Float(shuffledByteMatch) / Float(correctByteTotal),
                resetContextExactAcc: resetAcc,
                resetContextByteAcc: Float(resetByteMatch) / Float(correctByteTotal),
                chanceExactAcc: chanceAcc,
                mostFrequentByteAcc: mostFreqAcc,
                confidenceIntervalLow: ciLow,
                confidenceIntervalHigh: ciHigh,
                hasContextualAdvantage: hasAdvantage,
                notes: hasAdvantage ? "Contextual persistence verified over distractors." : "Distractor interference dominates state."
            ))
        }

        return results
    }

    /// Single helper to extract last token prediction from logits [1, T, V]
    private func lastTokenPrediction(from logits: MLXArray) -> Int32 {
        let T = logits.dim(1)
        let lastSlice = logits[0, T - 1, 0...]
        let best = argMax(lastSlice, axis: -1)
        eval(best)
        return best.item(Int32.self)
    }
}
