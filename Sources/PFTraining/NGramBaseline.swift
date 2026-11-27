import Foundation
import PFByteEngine

/// Comprehensive evaluation result for N-Gram baseline with byte vs control token separation and perplexity.
public struct NGramEvaluationResult: Sendable, Codable {
    public let totalLoss: Double
    public let totalBpc: Double
    public let totalPerplexity: Double
    public let totalAccuracy: Double

    public let byteLoss: Double
    public let byteBpc: Double
    public let bytePerplexity: Double
    public let byteAccuracy: Double

    public let controlLoss: Double
    public let controlBpc: Double
    public let controlPerplexity: Double
    public let controlAccuracy: Double
}

/// Pure Swift Byte-Level N-Gram language model with additive (Laplace/Lidstone) smoothing.
/// Serves as a standard statistical baseline to verify that neural state models learn
/// richer multi-step linguistic representations rather than merely memorizing local byte frequencies.
public final class ByteNGramBaseline: @unchecked Sendable {
    public let n: Int
    public let vocabSize: Int
    public let smoothingAlpha: Double

    /// Context history mapped to next-token counts.
    /// Context is represented as [Int] of length (n - 1).
    private var contextCounts: [[Int]: [Int: Int]] = [:]
    private var contextTotals: [[Int]: Int] = [:]
    private var unigramCounts: [Int: Int] = [:]
    private var totalUnigrams: Int = 0

    public init(n: Int = 3, vocabSize: Int = 264, smoothingAlpha: Double = 0.1) {
        self.n = max(1, n)
        self.vocabSize = vocabSize
        self.smoothingAlpha = smoothingAlpha
    }

    /// Fits the n-gram model on an array of discrete byte tokens.
    public func train(tokens: [Int]) {
        guard tokens.count >= n else { return }

        for t in tokens {
            unigramCounts[t, default: 0] += 1
            totalUnigrams += 1
        }

        if n == 1 { return }

        let contextLen = n - 1
        for i in 0...(tokens.count - n) {
            let context = Array(tokens[i..<(i + contextLen)])
            let nextToken = tokens[i + contextLen]

            var nextCounts = contextCounts[context] ?? [:]
            nextCounts[nextToken, default: 0] += 1
            contextCounts[context] = nextCounts
            contextTotals[context, default: 0] += 1
        }
    }

    /// Computes the conditional probability P(next | context) with smoothing.
    public func probability(next: Int, given context: [Int]) -> Double {
        let trimmedContext: [Int]
        if context.count > (n - 1) {
            trimmedContext = Array(context.suffix(n - 1))
        } else {
            trimmedContext = context
        }

        let denomVocab = Double(vocabSize) * smoothingAlpha

        if let counts = contextCounts[trimmedContext], let total = contextTotals[trimmedContext] {
            let countNext = Double(counts[next, default: 0])
            return (countNext + smoothingAlpha) / (Double(total) + denomVocab)
        }

        // Backoff to unigram with smoothing
        let unigramCount = Double(unigramCounts[next, default: 0])
        let unigramTotal = Double(totalUnigrams)
        return (unigramCount + smoothingAlpha) / (unigramTotal + denomVocab)
    }

    /// Predicts the top-1 next token for a given context.
    public func predictNext(given context: [Int]) -> Int {
        var bestToken = 0
        var bestProb: Double = -1.0

        for token in 0..<vocabSize {
            let p = probability(next: token, given: context)
            if p > bestProb {
                bestProb = p
                bestToken = token
            }
        }
        return bestToken
    }

    /// Evaluates cross-entropy loss, bits-per-byte (BPC), perplexity, and top-1 accuracy on unseen tokens.
    public func evaluateDetailed(tokens: [Int]) -> NGramEvaluationResult {
        let emptyResult = NGramEvaluationResult(
            totalLoss: 0, totalBpc: 0, totalPerplexity: 1, totalAccuracy: 0,
            byteLoss: 0, byteBpc: 0, bytePerplexity: 1, byteAccuracy: 0,
            controlLoss: 0, controlBpc: 0, controlPerplexity: 1, controlAccuracy: 0
        )
        guard tokens.count >= n else { return emptyResult }

        var totalNLL: Double = 0.0
        var totalCorrect = 0
        var totalCount = 0

        var byteNLL: Double = 0.0
        var byteCorrect = 0
        var byteCount = 0

        var controlNLL: Double = 0.0
        var controlCorrect = 0
        var controlCount = 0

        let contextLen = n - 1
        for i in 0...(tokens.count - n) {
            let context = Array(tokens[i..<(i + contextLen)])
            let trueNext = tokens[i + contextLen]

            let p = probability(next: trueNext, given: context)
            let nll = -log(max(p, 1e-12))
            let isCorrect = (predictNext(given: context) == trueNext)

            totalNLL += nll
            if isCorrect { totalCorrect += 1 }
            totalCount += 1

            if trueNext < 256 {
                byteNLL += nll
                if isCorrect { byteCorrect += 1 }
                byteCount += 1
            } else {
                controlNLL += nll
                if isCorrect { controlCorrect += 1 }
                controlCount += 1
            }
        }

        guard totalCount > 0 else { return emptyResult }

        let tLoss = totalNLL / Double(totalCount)
        let tBpc = tLoss / log(2.0)
        let tPpl = exp(min(tLoss, 30.0))
        let tAcc = Double(totalCorrect) / Double(totalCount)

        let bLoss = byteCount > 0 ? (byteNLL / Double(byteCount)) : tLoss
        let bBpc = bLoss / log(2.0)
        let bPpl = exp(min(bLoss, 30.0))
        let bAcc = byteCount > 0 ? (Double(byteCorrect) / Double(byteCount)) : 0.0

        let cLoss = controlCount > 0 ? (controlNLL / Double(controlCount)) : 0.0
        let cBpc = cLoss / log(2.0)
        let cPpl = exp(min(cLoss, 30.0))
        let cAcc = controlCount > 0 ? (Double(controlCorrect) / Double(controlCount)) : 0.0

        return NGramEvaluationResult(
            totalLoss: tLoss, totalBpc: tBpc, totalPerplexity: tPpl, totalAccuracy: tAcc,
            byteLoss: bLoss, byteBpc: bBpc, bytePerplexity: bPpl, byteAccuracy: bAcc,
            controlLoss: cLoss, controlBpc: cBpc, controlPerplexity: cPpl, controlAccuracy: cAcc
        )
    }

    /// Evaluates cross-entropy loss, bits-per-byte (BPC), and top-1 accuracy on unseen tokens.
    public func evaluate(tokens: [Int]) -> (loss: Double, bpc: Double, accuracy: Double) {
        let res = evaluateDetailed(tokens: tokens)
        return (res.totalLoss, res.totalBpc, res.totalAccuracy)
    }

    /// Autoregressive text generation using n-gram model.
    public func generate(prompt: String, maxBytes: Int = 64) -> String {
        let encoder = ByteEncoder()
        let decoder = ByteDecoder()
        var currentTokens = encoder.encode(text: prompt)

        for _ in 0..<maxBytes {
            let nextToken = predictNext(given: currentTokens)
            if nextToken == ByteEncoder.eosTokenId { break }
            currentTokens.append(nextToken)
        }

        return decoder.decodeToString(currentTokens)
    }
}
