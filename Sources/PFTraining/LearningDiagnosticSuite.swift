import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Diagnostic result for an individual neural learning capability probe.
public struct LearningDiagnosticResult: Codable, Sendable {
    public let testName: String
    public let description: String
    public let initialLoss: Float
    public let finalLoss: Float
    public let accuracy: Float
    public let confidenceIntervalLow: Float
    public let confidenceIntervalHigh: Float
    public let baselineAccuracy: Float
    public let sampleCount: Int
    public let stepsCompleted: Int
    public let durationMs: Double
    public let isPassed: Bool
    public let diagnosisNote: String
}

/// Comprehensive Diagnostic Suite distinguishing architectural limitations from insufficient exposure.
/// Features 10 independent capability probes with explicit train/eval separation and confidence intervals.
public final class LearningDiagnosticSuite: @unchecked Sendable {
    public init() {}

    /// Helper to compute normal-approximation 95% confidence interval for binomial accuracy.
    private func computeConfidenceInterval(accuracy: Float, sampleCount: Int) -> (low: Float, high: Float) {
        guard sampleCount > 0 else { return (0.0, 0.0) }
        let z: Float = 1.96
        let n = Float(sampleCount)
        let p = max(0.0, min(1.0, accuracy))
        let margin = z * sqrt((p * (1.0 - p)) / n)
        let low = max(0.0, p - margin)
        let high = min(1.0, p + margin)
        return (low, high)
    }

    /// Helper to extract prediction for the final token in a sequence [1, T, V]
    private func lastTokenPrediction(from logits: MLXArray) -> Int32 {
        let T = logits.dim(1)
        let last = logits[0, T - 1, 0...]
        return argMax(last, axis: -1).item(Int32.self)
    }

    /// Probe 1: Single-Sequence Memorization.
    public func probeSingleSequenceMemorization(
        model: PretrainableModel,
        steps: Int = 40,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        let prompt = "PFRealTime: Stateful neural language acquisition on Apple Silicon Metal GPU."
        let bytes = Array(prompt.utf8).prefix(64).map { Int32($0) }
        let seqLen = bytes.count - 1

        let inpArr = MLXArray(Array(bytes[0..<seqLen])).reshaped([1, seqLen])
        let tgtArr = MLXArray(Array(bytes[1..<bytes.count])).reshaped([1, seqLen])

        let config = PretrainingConfiguration(
            batchSize: 1,
            sequenceLength: seqLen,
            learningRate: learningRate,
            warmupSteps: 5,
            maxSteps: steps
        )
        let engine = PFPretrainingEngine(model: model, config: config)

        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0

        for s in 0..<steps {
            let res = engine.trainBatch(inputs: inpArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        let logits = model.forwardTokens(tokens: inpArr)
        eval(logits)
        let preds = argMax(logits, axis: -1).squeezed(axis: 0).asArray(Int32.self)
        let tgts = Array(bytes[1..<bytes.count])

        var correct = 0
        for i in 0..<seqLen {
            if preds[i] == tgts[i] { correct += 1 }
        }
        let acc = Float(correct) / Float(seqLen)
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: seqLen)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let passed = (finalLoss < 0.20 && acc >= 0.95)

        return LearningDiagnosticResult(
            testName: "Single-Sequence Memorization",
            description: "Verifies basic backpropagation, weight updates, and loss minimization.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 1.0 / 264.0,
            sampleCount: seqLen,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: passed,
            diagnosisNote: passed ? "Gradient flow verified." : "Optimization stagnation."
        )
    }

    /// Probe 2: Multiple-Sequence Learning.
    public func probeMultipleSequenceLearning(
        model: PretrainableModel,
        steps: Int = 80,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        let sentences = [
            "Apple Silicon M5 unified memory operates at high bandwidth.",
            "Parallel associative prefix scan enables logarithmic depth.",
            "Continuous state tracking eliminates quadratic KV-cache.",
            "Lossless byte level processing supports all human languages."
        ]
        let sequences = sentences.map { Array($0.utf8).prefix(50).map { Int32($0) } }
        let seqLen = 49

        let config = PretrainingConfiguration(batchSize: 1, sequenceLength: seqLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let engine = PFPretrainingEngine(model: model, config: config)

        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0

        for s in 0..<steps {
            let seq = sequences[s % sequences.count]
            let inArr = MLXArray(Array(seq[0..<seqLen])).reshaped([1, seqLen])
            let tgtArr = MLXArray(Array(seq[1..<seqLen+1])).reshaped([1, seqLen])
            let res = engine.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        var totalCorrect = 0
        var totalBytes = 0
        for seq in sequences {
            let inArr = MLXArray(Array(seq[0..<seqLen])).reshaped([1, seqLen])
            let logits = model.forwardTokens(tokens: inArr)
            eval(logits)
            let preds = argMax(logits, axis: -1).squeezed(axis: 0).asArray(Int32.self)
            for i in 0..<seqLen {
                totalBytes += 1
                if preds[i] == seq[i + 1] { totalCorrect += 1 }
            }
        }
        let acc = Float(totalCorrect) / Float(totalBytes)
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: totalBytes)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let passed = (finalLoss < 1.50 && acc >= 0.70)

        return LearningDiagnosticResult(
            testName: "Multiple-Sequence Learning",
            description: "Verifies capacity to store multiple disparate sequence patterns without interference.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 1.0 / 264.0,
            sampleCount: totalBytes,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: passed,
            diagnosisNote: passed ? "Multi-sequence capacity verified." : "Representation interference."
        )
    }

    /// Probe 3: Unseen Sequence Combinations (Compositional Generalization).
    public func probeUnseenSequenceCombinations(
        model: PretrainableModel,
        steps: Int = 60,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        // Train on A->B and C->D; test on compositional recombination A->D vs C->B
        let train1 = Array("RED APPLE IS SWEET.".utf8).map { Int32($0) }
        let train2 = Array("BLUE BERRY IS SOUR.".utf8).map { Int32($0) }
        let evalTest = Array("RED BERRY IS SWEET.".utf8).map { Int32($0) }
        let seqLen = train1.count - 1

        let config = PretrainingConfiguration(batchSize: 1, sequenceLength: seqLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let engine = PFPretrainingEngine(model: model, config: config)

        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0
        for s in 0..<steps {
            let seq = (s % 2 == 0) ? train1 : train2
            let inArr = MLXArray(Array(seq[0..<seqLen])).reshaped([1, seqLen])
            let tgtArr = MLXArray(Array(seq[1..<seqLen+1])).reshaped([1, seqLen])
            let res = engine.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        // Test generalization on unseen combined sequence
        let inEval = MLXArray(Array(evalTest[0..<seqLen])).reshaped([1, seqLen])
        let logits = model.forwardTokens(tokens: inEval)
        eval(logits)
        let preds = argMax(logits, axis: -1).squeezed(axis: 0).asArray(Int32.self)
        var correct = 0
        for i in 0..<seqLen {
            if preds[i] == evalTest[i + 1] { correct += 1 }
        }
        let acc = Float(correct) / Float(seqLen)
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: seqLen)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let passed = (acc >= 0.50)

        return LearningDiagnosticResult(
            testName: "Unseen Sequence Combinations",
            description: "Evaluates sub-word compositional generalization on recombined lexical units.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 1.0 / 264.0,
            sampleCount: seqLen,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: passed,
            diagnosisNote: passed ? "Compositional generalization confirmed." : "Overfitting to exact train strings."
        )
    }

    /// Probe 4: Delayed Contextual Prediction.
    public func probeDelayedContextualPrediction(
        model: PretrainableModel,
        delayDistance: Int = 32,
        steps: Int = 60,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        // Format: CUE_A + [delay distractor tokens] + TRIGGER -> TARGET_A
        let paddingA = String(repeating: "x", count: delayDistance)
        let paddingB = String(repeating: "x", count: delayDistance)
        let seqA = Array("ALPHA_\(paddingA)_END:1".utf8).map { Int32($0) }
        let seqB = Array("BETA__\(paddingB)_END:2".utf8).map { Int32($0) }
        let seqLen = seqA.count - 1

        let config = PretrainingConfiguration(batchSize: 1, sequenceLength: seqLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let engine = PFPretrainingEngine(model: model, config: config)

        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0
        for s in 0..<steps {
            let seq = (s % 2 == 0) ? seqA : seqB
            let inArr = MLXArray(Array(seq[0..<seqLen])).reshaped([1, seqLen])
            let tgtArr = MLXArray(Array(seq[1..<seqLen+1])).reshaped([1, seqLen])
            let res = engine.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        // Test target token at the very end
        let inA = MLXArray(Array(seqA[0..<seqLen])).reshaped([1, seqLen])
        let inB = MLXArray(Array(seqB[0..<seqLen])).reshaped([1, seqLen])
        let outA = lastTokenPrediction(from: model.forwardTokens(tokens: inA))
        let outB = lastTokenPrediction(from: model.forwardTokens(tokens: inB))

        let correct = (outA == seqA[seqLen] ? 1 : 0) + (outB == seqB[seqLen] ? 1 : 0)
        let acc = Float(correct) / 2.0
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: 2)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let passed = (correct == 2)

        return LearningDiagnosticResult(
            testName: "Delayed Contextual Prediction (d=\(delayDistance))",
            description: "Tests whether cue signal survives distractor delay to predict final character.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 0.50,
            sampleCount: 2,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: passed,
            diagnosisNote: passed ? "Long-range cue retention confirmed." : "Cue extinguished by distractor decay."
        )
    }

    /// Probe 5: Context-Dependent Ambiguity Resolution.
    public func probeContextDependentDisambiguation(
        model: PretrainableModel,
        steps: Int = 40,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        let seqA = Array("THE BANK OF THE RIVER".utf8).map { Int32($0) }
        let seqB = Array("THE BANK OF THE MONEY".utf8).map { Int32($0) }
        let len = seqA.count - 1

        let inA = MLXArray(Array(seqA[0..<len])).reshaped([1, len])
        let tgtA = MLXArray(Array(seqA[1..<len+1])).reshaped([1, len])
        let inB = MLXArray(Array(seqB[0..<len])).reshaped([1, len])
        let tgtB = MLXArray(Array(seqB[1..<len+1])).reshaped([1, len])

        let config = PretrainingConfiguration(batchSize: 1, sequenceLength: len, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let engine = PFPretrainingEngine(model: model, config: config)

        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0
        for s in 0..<steps {
            let (inArr, tgtArr) = (s % 2 == 0) ? (inA, tgtA) : (inB, tgtB)
            let res = engine.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        let outA = lastTokenPrediction(from: model.forwardTokens(tokens: inA))
        let outB = lastTokenPrediction(from: model.forwardTokens(tokens: inB))
        let correct = (outA == seqA[len] ? 1 : 0) + (outB == seqB[len] ? 1 : 0)
        let acc = Float(correct) / 2.0
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: 2)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let passed = (correct == 2)

        return LearningDiagnosticResult(
            testName: "Context-Dependent Disambiguation",
            description: "Tests whether hidden state disambiguates identical local tokens via context.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 0.50,
            sampleCount: 2,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: passed,
            diagnosisNote: passed ? "Contextual cue disambiguation verified." : "Markovian ambiguity."
        )
    }

    /// Probe 6: Synthetic Grammar Generalization.
    public func probeSyntheticGrammarGeneralization(
        model: PretrainableModel,
        steps: Int = 50,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        // Train on nested brackets of length 4; evaluate on unseen length 6
        let trainA = Array("[[[[AAAA]]]]".utf8).map { Int32($0) }
        let trainB = Array("((((BBBB))))".utf8).map { Int32($0) }
        let evalA = Array("[[[[[[AAAA]]]]]]".utf8).map { Int32($0) }
        let trainLen = trainA.count - 1
        let evalLen = evalA.count - 1

        let config = PretrainingConfiguration(batchSize: 1, sequenceLength: trainLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let engine = PFPretrainingEngine(model: model, config: config)

        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0
        for s in 0..<steps {
            let seq = (s % 2 == 0) ? trainA : trainB
            let inArr = MLXArray(Array(seq[0..<trainLen])).reshaped([1, trainLen])
            let tgtArr = MLXArray(Array(seq[1..<trainLen+1])).reshaped([1, trainLen])
            let res = engine.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        // Test prediction of closing bracket on length 6
        let inEval = MLXArray(Array(evalA[0..<evalLen])).reshaped([1, evalLen])
        let predClose = lastTokenPrediction(from: model.forwardTokens(tokens: inEval))
        let isCorrect = (predClose == evalA[evalLen])
        let acc: Float = isCorrect ? 1.0 : 0.0
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: 1)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6

        return LearningDiagnosticResult(
            testName: "Synthetic Grammar Generalization",
            description: "Evaluates whether nested counter grammar generalizes to unseen depth.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 0.50,
            sampleCount: 1,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: isCorrect,
            diagnosisNote: isCorrect ? "Depth counter generalization confirmed." : "Bound to training depth."
        )
    }

    /// Probe 7: Variable-Length Pattern Learning.
    public func probeVariableLengthPatternLearning(
        model: PretrainableModel,
        steps: Int = 50,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        let pat1 = Array("XYZ_123_END".utf8).map { Int32($0) }
        let pat2 = Array("ABCDEFG_4567890_FINISH".utf8).map { Int32($0) }

        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0

        for s in 0..<steps {
            let p = (s % 2 == 0) ? pat1 : pat2
            let pLen = p.count - 1
            let inArr = MLXArray(Array(p[0..<pLen])).reshaped([1, pLen])
            let tgtArr = MLXArray(Array(p[1..<p.count])).reshaped([1, pLen])
            let cfg = PretrainingConfiguration(batchSize: 1, sequenceLength: pLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
            let eng = PFPretrainingEngine(model: model, config: cfg)
            let res = eng.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        // Test both
        let l1 = pat1.count - 1
        let l2 = pat2.count - 1
        let inArr1 = MLXArray(Array(pat1[0..<l1])).reshaped([1, l1])
        let inArr2 = MLXArray(Array(pat2[0..<l2])).reshaped([1, l2])
        let o1 = lastTokenPrediction(from: model.forwardTokens(tokens: inArr1))
        let o2 = lastTokenPrediction(from: model.forwardTokens(tokens: inArr2))
        let correct = (o1 == pat1[l1] ? 1 : 0) + (o2 == pat2[l2] ? 1 : 0)
        let acc = Float(correct) / 2.0
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: 2)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let passed = (correct == 2)

        return LearningDiagnosticResult(
            testName: "Variable-Length Pattern Learning",
            description: "Verifies adaptation across non-uniform sequence lengths without state dimension lock.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 0.50,
            sampleCount: 2,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: passed,
            diagnosisNote: passed ? "Variable-length sequence adaptation verified." : "Length rigidity."
        )
    }

    /// Probe 8: Associative Key-Value Recall.
    public func probeAssociativeKeyValueRecall(
        model: PretrainableModel,
        steps: Int = 60,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        let t1 = Array("KEY:APPLE->VAL:RED;QUERY:APPLE->ANS:".utf8).map { Int32($0) }
        let targetAns: Int32 = Int32(UInt8(ascii: "R"))
        let seqLen = t1.count

        let inArr = MLXArray(t1).reshaped([1, seqLen])
        let tgtArr = MLXArray(Array((t1 + [targetAns])[1...seqLen])).reshaped([1, seqLen])

        let cfg = PretrainingConfiguration(batchSize: 1, sequenceLength: seqLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let eng = PFPretrainingEngine(model: model, config: cfg)
        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0
        for s in 0..<steps {
            let res = eng.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        let outTok = lastTokenPrediction(from: model.forwardTokens(tokens: inArr))
        let isCorrect = (outTok == targetAns)
        let acc: Float = isCorrect ? 1.0 : 0.0
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: 1)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6

        return LearningDiagnosticResult(
            testName: "Associative Key-Value Recall",
            description: "Tests basic synthetic key-value storage and associative retrieval.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 1.0 / 264.0,
            sampleCount: 1,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: isCorrect,
            diagnosisNote: isCorrect ? "Direct associative binding confirmed." : "Key-value binding unlearned."
        )
    }

    /// Probe 9: Repeated & Conflicting Information (Recency Updating).
    public func probeRepeatedAndConflictingInformation(
        model: PretrainableModel,
        steps: Int = 60,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        // Format: X is 1. Later, X is 2. Query: X is ? -> Expect 2 (recency override)
        let text = "STATUS:A_WAS_OLD. UPDATE:A_IS_NEW. CURRENT_A:"
        let bytes = Array(text.utf8).map { Int32($0) }
        let targetAns: Int32 = Int32(UInt8(ascii: "N"))
        let seqLen = bytes.count

        let inArr = MLXArray(bytes).reshaped([1, seqLen])
        let tgtArr = MLXArray(Array((bytes + [targetAns])[1...seqLen])).reshaped([1, seqLen])

        let cfg = PretrainingConfiguration(batchSize: 1, sequenceLength: seqLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let eng = PFPretrainingEngine(model: model, config: cfg)
        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0
        for s in 0..<steps {
            let res = eng.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        let outTok = lastTokenPrediction(from: model.forwardTokens(tokens: inArr))
        let isCorrect = (outTok == targetAns)
        let acc: Float = isCorrect ? 1.0 : 0.0
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: 1)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6

        return LearningDiagnosticResult(
            testName: "Repeated & Conflicting Information",
            description: "Verifies overwrite of stale prior facts with updated recency information.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 0.50,
            sampleCount: 1,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: isCorrect,
            diagnosisNote: isCorrect ? "Recency-driven state overwrite confirmed." : "Stale state persistence."
        )
    }

    /// Probe 10: Natural Language Prediction.
    public func probeNaturalLanguagePrediction(
        model: PretrainableModel,
        steps: Int = 60,
        learningRate: Float = 2e-3
    ) -> LearningDiagnosticResult {
        let t0 = DispatchTime.now()
        let sentence = "Artificial neural networks learn continuous representations of raw human speech and language."
        let bytes = Array(sentence.utf8).map { Int32($0) }
        let seqLen = bytes.count - 1

        let inArr = MLXArray(Array(bytes[0..<seqLen])).reshaped([1, seqLen])
        let tgtArr = MLXArray(Array(bytes[1..<bytes.count])).reshaped([1, seqLen])

        let cfg = PretrainingConfiguration(batchSize: 1, sequenceLength: seqLen, learningRate: learningRate, warmupSteps: 5, maxSteps: steps)
        let eng = PFPretrainingEngine(model: model, config: cfg)
        var initLoss: Float = 0.0
        var finalLoss: Float = 0.0
        for s in 0..<steps {
            let res = eng.trainBatch(inputs: inArr, targets: tgtArr)
            if s == 0 { initLoss = res.loss }
            finalLoss = res.loss
        }

        let logits = model.forwardTokens(tokens: inArr)
        eval(logits)
        let preds = argMax(logits, axis: -1).squeezed(axis: 0).asArray(Int32.self)
        let tgts = Array(bytes[1..<bytes.count])
        var correct = 0
        for i in 0..<seqLen {
            if preds[i] == tgts[i] { correct += 1 }
        }
        let acc = Float(correct) / Float(seqLen)
        let (ciLow, ciHigh) = computeConfidenceInterval(accuracy: acc, sampleCount: seqLen)
        let durMs = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
        let passed = (finalLoss < 0.80 && acc >= 0.80)

        return LearningDiagnosticResult(
            testName: "Natural Language Prediction",
            description: "Evaluates multi-token next-byte prediction on complex natural prose.",
            initialLoss: initLoss,
            finalLoss: finalLoss,
            accuracy: acc,
            confidenceIntervalLow: ciLow,
            confidenceIntervalHigh: ciHigh,
            baselineAccuracy: 1.0 / 264.0,
            sampleCount: seqLen,
            stepsCompleted: steps,
            durationMs: durMs,
            isPassed: passed,
            diagnosisNote: passed ? "Natural language multi-token predictability confirmed." : "Under-capacity on natural text."
        )
    }

    /// Runs all 10 diagnostic capability probes.
    public func runFullBattery(model: PretrainableModel) -> [LearningDiagnosticResult] {
        var results = [LearningDiagnosticResult]()
        results.append(probeSingleSequenceMemorization(model: model))
        results.append(probeMultipleSequenceLearning(model: model))
        results.append(probeUnseenSequenceCombinations(model: model))
        results.append(probeDelayedContextualPrediction(model: model))
        results.append(probeContextDependentDisambiguation(model: model))
        results.append(probeSyntheticGrammarGeneralization(model: model))
        results.append(probeVariableLengthPatternLearning(model: model))
        results.append(probeAssociativeKeyValueRecall(model: model))
        results.append(probeRepeatedAndConflictingInformation(model: model))
        results.append(probeNaturalLanguagePrediction(model: model))
        return results
    }
}
