import Foundation
import MLX
import MLXRandom
import PFCore

/// Autoregressive sampling engine supporting Greedy, Temperature, Top-K, and Top-P (Nucleus) decoding.
public final class SamplingEngine: @unchecked Sendable {
    public init() {}

    /// Samples a token ID from raw logits of shape [1, vocabSize] or [vocabSize].
    public func sample(
        logits: MLXArray,
        config: InferenceConfiguration
    ) -> Int {
        eval(logits)
        let flatLogits = logits.squeezed()
        let V = flatLogits.dim(0)

        // 1. Greedy decoding
        if config.temperature <= 0.0 || config.topK == 1 {
            let maxIdx = argMax(flatLogits, axis: -1).item(Int.self)
            return maxIdx
        }

        // 2. Temperature scaling
        let scaledLogits = flatLogits / MLXArray(config.temperature)

        // Convert to array for Top-K / Top-P CPU processing
        var logitValues = scaledLogits.asArray(Float.self)

        // 3. Top-K filtering
        if config.topK > 0 && config.topK < V {
            let sortedIndices = (0..<V).sorted { logitValues[$0] > logitValues[$1] }
            let cutoff = logitValues[sortedIndices[config.topK - 1]]
            for i in 0..<V {
                if logitValues[i] < cutoff {
                    logitValues[i] = -Float.infinity
                }
            }
        }

        // 4. Top-P (Nucleus) filtering
        if config.topP < 1.0 && config.topP > 0.0 {
            let sortedIndices = (0..<V).sorted { logitValues[$0] > logitValues[$1] }
            var probs = [Float](repeating: 0, count: V)

            // Compute exp and softmax over available logits
            var maxLogit: Float = -Float.infinity
            for i in 0..<V {
                if logitValues[i] > maxLogit { maxLogit = logitValues[i] }
            }

            var sumExp: Float = 0.0
            for i in 0..<V {
                if logitValues[i] > -Float.infinity {
                    probs[i] = exp(logitValues[i] - maxLogit)
                    sumExp += probs[i]
                }
            }
            for i in 0..<V {
                probs[i] /= sumExp
            }

            var cumulative: Float = 0.0
            var keptAtLeastOne = false
            for idx in sortedIndices {
                if keptAtLeastOne && cumulative >= config.topP {
                    logitValues[idx] = -Float.infinity
                } else {
                    cumulative += probs[idx]
                    keptAtLeastOne = true
                }
            }
        }

        // 5. Categorical sampling with Gumbel-Max or Softmax CDF
        var maxL: Float = -Float.infinity
        for val in logitValues where val > maxL {
            maxL = val
        }
        guard maxL > -Float.infinity else {
            let cpuLogits = flatLogits.asArray(Float.self)
            return (0..<V).max(by: { cpuLogits[$0] < cpuLogits[$1] }) ?? 0
        }

        var sumExp: Float = 0.0
        var unnormProbs = [Float](repeating: 0, count: V)
        for i in 0..<V {
            if logitValues[i] > -Float.infinity {
                let e = exp(logitValues[i] - maxL)
                unnormProbs[i] = e
                sumExp += e
            }
        }

        guard sumExp > 0.0 && !sumExp.isNaN && !sumExp.isInfinite else {
            return (0..<V).max(by: { logitValues[$0] < logitValues[$1] }) ?? 0
        }

        let r = Float.random(in: 0..<sumExp)
        var runningSum: Float = 0.0
        for i in 0..<V {
            runningSum += unnormProbs[i]
            if runningSum >= r {
                return i
            }
        }

        return (0..<V).max(by: { logitValues[$0] < logitValues[$1] }) ?? 0
    }
}
