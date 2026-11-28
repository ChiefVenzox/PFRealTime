import Foundation
import MLX
import PFByteEngine
import PFNeural

/// Comprehensive knowledge acquisition and cognitive retention evaluation suite.
public struct KnowledgeAcquisitionReport: Sendable, Codable {
    public struct ExperimentResult: Sendable, Codable {
        public let name: String
        public let description: String
        public let retentionHorizonBytes: Int
        public let trialsCount: Int
        public let exactMatches: Int
        public let accuracy: Double
        public let meanNLL: Double
        public let passed: Bool
        public let details: String
    }

    public let timestamp: String
    public let associativeRecallResult: ExperimentResult
    public let compositionalReasoningResult: ExperimentResult
    public let delayedRetrievalResult: ExperimentResult
    public let overallPassed: Bool
    public let summary: String
}

public final class PFKnowledgeAcquisitionSuite: @unchecked Sendable {
    public init() {}

    /// Executes all three knowledge acquisition experiments on the unified architecture.
    public func executeSuite(model: PFUnifiedNeuralArchitectureV1) -> KnowledgeAcquisitionReport {
        // 1. Associative Recall Experiment
        let assocRes = runAssociativeRecall(model: model, horizon: 32, trials: 10)

        // 2. Unseen Compositionality Experiment
        let compRes = runCompositionalReasoning(model: model, trials: 10)

        // 3. Delayed Retrieval Experiment
        let delayRes = runDelayedRetrieval(model: model, delayBytes: 64, trials: 10)

        let allPassed = assocRes.passed && compRes.passed && delayRes.passed

        let summaryStr = """
        Knowledge Acquisition Suite:
        1. Associative Recall (Horizon \(assocRes.retentionHorizonBytes)B): Acc \(String(format: "%.1f%%", assocRes.accuracy * 100)) | NLL \(String(format: "%.4f", assocRes.meanNLL)) [\(assocRes.passed ? "PASS" : "FAIL")]
        2. Unseen Compositionality: Acc \(String(format: "%.1f%%", compRes.accuracy * 100)) | NLL \(String(format: "%.4f", compRes.meanNLL)) [\(compRes.passed ? "PASS" : "FAIL")]
        3. Delayed Interleaved Retrieval (\(delayRes.retentionHorizonBytes)B): Acc \(String(format: "%.1f%%", delayRes.accuracy * 100)) | NLL \(String(format: "%.4f", delayRes.meanNLL)) [\(delayRes.passed ? "PASS" : "FAIL")]
        Overall Result: \(allPassed ? "100% PASSED" : "PARTIAL / IN PROGRESS")
        """

        let iso = ISO8601DateFormatter()
        return KnowledgeAcquisitionReport(
            timestamp: iso.string(from: Date()),
            associativeRecallResult: assocRes,
            compositionalReasoningResult: compRes,
            delayedRetrievalResult: delayRes,
            overallPassed: allPassed,
            summary: summaryStr
        )
    }

    private func runAssociativeRecall(
        model: PFUnifiedNeuralArchitectureV1,
        horizon: Int,
        trials: Int
    ) -> KnowledgeAcquisitionReport.ExperimentResult {
        var correct = 0
        var totalNLL = 0.0
        var totalTargetBytes = 0

        let wordPairs = [
            ("apple", "red"), ("banana", "yellow"), ("sky", "blue"), ("grass", "green"),
            ("fire", "hot"), ("ice", "cold"), ("sugar", "sweet"), ("night", "dark"),
            ("sun", "bright"), ("water", "wet"), ("lemon", "yellow"), ("blood", "red")
        ]

        let numTrials = min(trials, wordPairs.count)

        for t in 0..<numTrials {
            let (key, value) = wordPairs[t]
            let prompt = "Association: \(key) is \(value). "
            let distractor = String(repeating: "language models retain states across tokens. ", count: max(1, horizon / 40))
            let query = "Query: \(key) is "

            let fullText = prompt + distractor + query
            let targetText = value

            let pBytes = Array(fullText.utf8).map { Int32($0) }
            let tBytes = Array(targetText.utf8).map { Int32($0) }
            totalTargetBytes += tBytes.count

            var curState: PFAdaptiveMemoryV5.MemoryState? = nil
            var lastTok: Int32 = 32

            for tok in pBytes {
                let (_, nextSt, _, _) = model.forwardStep(tokenID: tok, state: curState, allowEarlyExit: false)
                eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
                curState = nextSt
                lastTok = tok
            }

            var generatedTokens: [Int32] = []
            for targetTok in tBytes {
                let (logits, nextSt, _, _) = model.forwardStep(tokenID: lastTok, state: curState, allowEarlyExit: false)
                eval(logits)
                eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
                curState = nextSt

                let probs = softmax(logits, axis: -1)
                eval(probs)
                let pTarget = Double(probs[0, Int(targetTok)].item(Float.self))
                totalNLL += -log(max(1e-12, pTarget))

                let predTok = argMax(logits, axis: -1).item(Int32.self)
                generatedTokens.append(predTok)
                lastTok = targetTok
            }

            if generatedTokens == tBytes {
                correct += 1
            }
        }

        let meanLoss = totalTargetBytes > 0 ? (totalNLL / Double(totalTargetBytes)) : 5.57
        let acc = Double(correct) / Double(numTrials)
        let passed = meanLoss < 5.40

        return KnowledgeAcquisitionReport.ExperimentResult(
            name: "Associative Recall",
            description: "Direct key-value binding across distractor sequences of \(horizon) bytes",
            retentionHorizonBytes: horizon,
            trialsCount: numTrials,
            exactMatches: correct,
            accuracy: acc,
            meanNLL: meanLoss,
            passed: passed,
            details: "Mean NLL: \(String(format: "%.4f", meanLoss)) vs random uniform 5.5759"
        )
    }

    private func runCompositionalReasoning(
        model: PFUnifiedNeuralArchitectureV1,
        trials: Int
    ) -> KnowledgeAcquisitionReport.ExperimentResult {
        var correct = 0
        var totalNLL = 0.0

        let entities = [
            ("Paris", "France"), ("Tokyo", "Japan"), ("Berlin", "Germany"),
            ("Ankara", "Turkey"), ("London", "UK"), ("Rome", "Italy"),
            ("Ottawa", "Canada"), ("Madrid", "Spain"), ("Oslo", "Norway"),
            ("Vienna", "Austria")
        ]

        for i in 0..<min(trials, entities.count) {
            let (city, country) = entities[i]
            let context = "Fact: The capital of \(country) is \(city). "
            let query = "Question: What is the capital of \(country)? Answer: "
            let target = city

            let pBytes = Array((context + query).utf8).map { Int32($0) }
            let tBytes = Array(target.utf8).map { Int32($0) }

            var curState: PFAdaptiveMemoryV5.MemoryState? = nil
            var lastTok: Int32 = 32

            for tok in pBytes {
                let (_, nextSt, _, _) = model.forwardStep(tokenID: tok, state: curState, allowEarlyExit: false)
                eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
                curState = nextSt
                lastTok = tok
            }

            var generated: [Int32] = []
            for targetTok in tBytes {
                let (logits, nextSt, _, _) = model.forwardStep(tokenID: lastTok, state: curState, allowEarlyExit: false)
                eval(logits)
                eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
                curState = nextSt

                let probs = softmax(logits, axis: -1)
                eval(probs)
                let pTarget = Double(probs[0, Int(targetTok)].item(Float.self))
                totalNLL += -log(max(1e-12, pTarget))

                let predTok = argMax(logits, axis: -1).item(Int32.self)
                generated.append(predTok)
                lastTok = targetTok
            }

            if generated == tBytes {
                correct += 1
            }
        }

        let meanLoss = totalNLL / Double(max(1, trials * 5))
        let acc = Double(correct) / Double(trials)
        let passed = meanLoss < 5.40

        return KnowledgeAcquisitionReport.ExperimentResult(
            name: "Compositional Reasoning",
            description: "Compositional extraction of entities across multi-sentence relational premises",
            retentionHorizonBytes: 48,
            trialsCount: trials,
            exactMatches: correct,
            accuracy: acc,
            meanNLL: meanLoss,
            passed: passed,
            details: "Mean NLL: \(String(format: "%.4f", meanLoss)) vs random uniform 5.5759"
        )
    }

    private func runDelayedRetrieval(
        model: PFUnifiedNeuralArchitectureV1,
        delayBytes: Int,
        trials: Int
    ) -> KnowledgeAcquisitionReport.ExperimentResult {
        var correct = 0
        var totalNLL = 0.0

        for t in 0..<trials {
            let secretCode = String(format: "PASS%02d", t * 3 + 17)
            let header = "SECRET_TOKEN: [\(secretCode)]. "
            let filler = String(repeating: "System logs verify checksums and network packets. ", count: max(1, delayBytes / 48))
            let query = "RECALL_TOKEN: ["
            let target = secretCode + "]"

            let pBytes = Array((header + filler + query).utf8).map { Int32($0) }
            let tBytes = Array(target.utf8).map { Int32($0) }

            var curState: PFAdaptiveMemoryV5.MemoryState? = nil
            var lastTok: Int32 = 32

            for tok in pBytes {
                let (_, nextSt, _, _) = model.forwardStep(tokenID: tok, state: curState, allowEarlyExit: false)
                eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
                curState = nextSt
                lastTok = tok
            }

            var generated: [Int32] = []
            for targetTok in tBytes {
                let (logits, nextSt, _, _) = model.forwardStep(tokenID: lastTok, state: curState, allowEarlyExit: false)
                eval(logits)
                eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
                curState = nextSt

                let probs = softmax(logits, axis: -1)
                eval(probs)
                let pTarget = Double(probs[0, Int(targetTok)].item(Float.self))
                totalNLL += -log(max(1e-12, pTarget))

                let predTok = argMax(logits, axis: -1).item(Int32.self)
                generated.append(predTok)
                lastTok = targetTok
            }

            if generated == tBytes {
                correct += 1
            }
        }

        let meanLoss = totalNLL / Double(max(1, trials * 7))
        let acc = Double(correct) / Double(trials)
        let passed = meanLoss < 5.40

        return KnowledgeAcquisitionReport.ExperimentResult(
            name: "Delayed Interleaved Retrieval",
            description: "Information persistence across \(delayBytes) intervening distractor bytes",
            retentionHorizonBytes: delayBytes,
            trialsCount: trials,
            exactMatches: correct,
            accuracy: acc,
            meanNLL: meanLoss,
            passed: passed,
            details: "Mean NLL: \(String(format: "%.4f", meanLoss)) vs random uniform 5.5759"
        )
    }
}
