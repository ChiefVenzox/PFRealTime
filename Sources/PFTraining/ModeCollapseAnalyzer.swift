import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// Comprehensive diagnostic analyzer investigating the 98% repetition mode-collapse problem
/// and evaluating decoding strategies, entropy dynamics, byte bias, and exposure bias.
public final class ModeCollapseAnalyzer: @unchecked Sendable {
    public init() {}

    /// Result of empirical byte frequency analysis on a corpus.
    public struct ByteFrequencyProfile: Sendable {
        public let totalBytes: Int
        public let uniqueBytes: Int
        public let entropyBits: Float
        public let topBytes: [(byte: UInt8, char: String, count: Int, percentage: Float)]
        public let probabilities: [Float] // Length 256
    }

    /// Result of output logit entropy analysis across sequence positions.
    public struct LogitEntropyResult: Sendable {
        public let meanEntropyBits: Float
        public let minEntropyBits: Float
        public let maxEntropyBits: Float
        public let lowEntropyRatio: Float // Ratio of positions with H < 1.0 bit
        public let positionEntropies: [Float]
    }

    /// Comparison of generation outputs across decoding configurations.
    public struct DecodingComparisonResult: Sendable {
        public let strategyName: String
        public let generatedText: String
        public let uniqueByteCount: Int
        public let isLoop: Bool
        public let loopRatio: Float
        public let isValidUTF8: Bool
        public let lcsLength: Int
    }

    /// Computes byte frequency distribution and Shannon entropy on arbitrary byte stream.
    public func analyzeByteFrequencies(bytes: [UInt8]) -> ByteFrequencyProfile {
        var counts = [Int](repeating: 0, count: 256)
        for b in bytes {
            counts[Int(b)] += 1
        }

        let total = bytes.count
        var probs = [Float](repeating: 0.0, count: 256)
        var entropy: Float = 0.0

        for i in 0..<256 {
            let p = total > 0 ? Float(counts[i]) / Float(total) : 0.0
            probs[i] = p
            if p > 0 {
                entropy -= p * (log(p) / log(2.0))
            }
        }

        let sorted = (0..<256).map { i -> (byte: UInt8, char: String, count: Int, percentage: Float) in
            let b = UInt8(i)
            let charStr: String
            if (32...126).contains(b) {
                charStr = String(UnicodeScalar(b))
            } else if b == 10 {
                charStr = "\\n"
            } else {
                charStr = String(format: "0x%02X", b)
            }
            let pct = total > 0 ? (Float(counts[i]) / Float(total)) * 100.0 : 0.0
            return (b, charStr, counts[i], pct)
        }.sorted { $0.count > $1.count }

        let unique = counts.filter { $0 > 0 }.count
        return ByteFrequencyProfile(
            totalBytes: total,
            uniqueBytes: unique,
            entropyBits: entropy,
            topBytes: Array(sorted.prefix(8)),
            probabilities: probs
        )
    }

    /// Computes Shannon entropy of vocabulary distribution at each sequence position from raw logits.
    public func measureLogitEntropy(logits: MLXArray) -> LogitEntropyResult {
        eval(logits)
        _ = logits.dim(0)
        let T = logits.dim(1)
        let V = logits.dim(2)

        // Compute softmax probabilities
        let probs = softmax(logits, axis: -1)
        eval(probs)

        let probsFlat = probs.asArray(Float.self)
        var positionEntropies = [Float]()
        positionEntropies.reserveCapacity(T)

        for t in 0..<T {
            var ent: Float = 0.0
            let offset = t * V // Batch 0
            for v in 0..<V {
                let p = probsFlat[offset + v]
                if p > 1e-12 {
                    ent -= p * (log(p) / log(2.0))
                }
            }
            positionEntropies.append(ent)
        }

        let meanEnt = positionEntropies.reduce(0.0, +) / Float(max(T, 1))
        let minEnt = positionEntropies.min() ?? 0.0
        let maxEnt = positionEntropies.max() ?? 0.0
        let lowCount = positionEntropies.filter { $0 < 1.0 }.count
        let lowRatio = Float(lowCount) / Float(max(T, 1))

        return LogitEntropyResult(
            meanEntropyBits: meanEnt,
            minEntropyBits: minEnt,
            maxEntropyBits: maxEnt,
            lowEntropyRatio: lowRatio,
            positionEntropies: positionEntropies
        )
    }

    /// Verifies next-byte target alignment: targets[t] == inputs[t + 1] in training pairs.
    public func verifyTargetAlignment(inputs: [Int32], targets: [Int32]) -> (isAligned: Bool, mismatchCount: Int) {
        guard inputs.count == targets.count else { return (false, -1) }
        var mismatches = 0
        for i in 0..<(inputs.count - 1) {
            if targets[i] != inputs[i + 1] {
                mismatches += 1
            }
        }
        return (mismatches == 0, mismatches)
    }

    /// Analyzes hidden state saturation dynamics and dynamic range.
    public func analyzeHiddenStateSaturation(state: MLXArray) -> (meanAbs: Float, variance: Float, saturationRatio: Float) {
        eval(state)
        let absS = abs(state)
        let meanAbs = absS.mean().item(Float.self)
        let meanVal = state.mean().item(Float.self)
        let diffS = state - MLXArray(meanVal)
        let variance = (diffS * diffS).mean().item(Float.self)

        let vals = state.asArray(Float.self)
        let satCount = vals.filter { abs($0) > 0.95 }.count
        let satRatio = Float(satCount) / Float(max(vals.count, 1))

        return (meanAbs, variance, satRatio)
    }

    /// Evaluates multiple decoding strategies on the same prompt to analyze mode-collapse mitigation.
    public func compareDecoding(
        generate: (InferenceConfiguration) -> String,
        evaluator: GeneralizationEvaluator,
        prompt: String,
        maxBytes: Int = 16
    ) -> [DecodingComparisonResult] {
        let configs: [(name: String, config: InferenceConfiguration)] = [
            ("Greedy (T=0.0)", InferenceConfiguration(temperature: 0.0, maxOutputBytes: maxBytes)),
            ("Temp (T=0.5)", InferenceConfiguration(temperature: 0.5, maxOutputBytes: maxBytes)),
            ("Temp (T=0.8)", InferenceConfiguration(temperature: 0.8, maxOutputBytes: maxBytes)),
            ("Top-K (K=10, T=0.8)", InferenceConfiguration(temperature: 0.8, topK: 10, maxOutputBytes: maxBytes)),
            ("Top-P (p=0.9, T=0.8)", InferenceConfiguration(temperature: 0.8, topP: 0.9, maxOutputBytes: maxBytes))
        ]

        var results = [DecodingComparisonResult]()
        for item in configs {
            let gen = generate(item.config)
            let genBytes = Array(gen.utf8)
            let (isLoop, loopRatio) = evaluator.detectRepetitiveLoops(bytes: genBytes)
            let (_, _, isValid) = evaluator.detectInvalidUTF8(bytes: genBytes)
            let (_, lcs, _) = evaluator.detectMemorization(generatedText: gen, trainingCorpusTexts: [prompt])
            let uniqueBytes = Set(genBytes).count

            results.append(DecodingComparisonResult(
                strategyName: item.name,
                generatedText: gen,
                uniqueByteCount: uniqueBytes,
                isLoop: isLoop,
                loopRatio: loopRatio,
                isValidUTF8: isValid,
                lcsLength: lcs
            ))
        }
        return results
    }
}
