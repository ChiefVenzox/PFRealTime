import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

extension Phase27AuditContext {
    private func maxDifference(_ a: [Float], _ b: [Float]) -> Double {
        guard a.count == b.count else { return Double.infinity }
        return zip(a, b).reduce(0.0) { max($0, abs(Double($1.0) - Double($1.1))) }
    }

    private func logitsFor(_ tokens: [Int32]) -> [Float] {
        let input = MLXArray(tokens).reshaped([1, tokens.count])
        let (logits, _, _, _) = model.forwardSequence(tokens: input, isDocumentStart: true)
        eval(logits)
        return logits.asArray(Float.self)
    }

    func objectiveAudit() throws -> [String: Any] {
        let tokens: [Int32] = [Int32(ByteEncoder.resetTokenId)] + Array("ABABABACAB".utf8).map(Int32.init)
        let all = MLXArray(tokens).reshaped([1, tokens.count])
        let input = MLXArray(Array(tokens.dropLast())).reshaped([1, tokens.count - 1])
        let (loss, _) = model.loss(tokens: all, isDocumentStart: true)
        let (logits, _, _, _) = model.forwardSequence(tokens: input, isDocumentStart: true)
        eval(loss, logits)
        let raw = logits.asArray(Float.self)
        var manualSum = 0.0
        var perTarget: [Double] = []
        for pos in 0..<(tokens.count - 1) {
            let start = pos * model.vocabSize
            let slice = Array(raw[start..<(start + model.vocabSize)])
            let nll = -logSoftmax(slice, target: Int(tokens[pos + 1]))
            manualSum += nll
            perTarget.append(nll)
        }
        let manualMean = manualSum / Double(perTarget.count)
        var mask = [Float](repeating: 0, count: tokens.count)
        for pos in 1..<tokens.count where pos % 2 == 1 { mask[pos] = 1 }
        let maskArr = MLXArray(mask).reshaped([1, mask.count])
        let (maskedLoss, _) = model.loss(tokens: all, lossMask: maskArr, isDocumentStart: true)
        eval(maskedLoss)
        let maskedTargets = (1..<tokens.count).filter { mask[$0] > 0 }
        let manualMasked = maskedTargets.reduce(0.0) { $0 + perTarget[$1 - 1] } / Double(maskedTargets.count)

        var changedMaskedTokens = tokens
        changedMaskedTokens[changedMaskedTokens.count - 1] = Int32(UInt8(ascii: "Z"))
        let changed = MLXArray(changedMaskedTokens).reshaped([1, changedMaskedTokens.count])
        let (maskedChangedLoss, _) = model.loss(tokens: changed, lossMask: maskArr, isDocumentStart: true)
        eval(maskedChangedLoss)

        let causalBase = [Int32(ByteEncoder.resetTokenId)] + Array("0123456789abcdefghijklmnopqrstuvw".utf8).map(Int32.init)
        var causalChanged = causalBase
        let changedIndex = 23
        causalChanged[changedIndex] = Int32(UInt8(ascii: "Z"))
        let before = logitsFor(causalBase)
        let after = logitsFor(causalChanged)
        var futureLeakageMax = 0.0
        for pos in 0..<changedIndex {
            let start = pos * model.vocabSize
            futureLeakageMax = max(futureLeakageMax,
                                   maxDifference(Array(before[start..<(start + model.vocabSize)]),
                                                 Array(after[start..<(start + model.vocabSize)])))
        }

        let originalBias = model.bFinalOut
        let vg = valueAndGrad({ (biasList: [MLXArray]) -> [MLXArray] in
            self.model.bFinalOut = biasList[0]
            let (objective, _) = self.model.loss(tokens: all, isDocumentStart: true)
            return [objective]
        }, argumentNumbers: [0])
        let (_, gradients) = vg([originalBias])
        eval(gradients[0])
        let targetIndex = Int(UInt8(ascii: "A"))
        let automaticGradient = Double(gradients[0].asArray(Float.self)[targetIndex])
        let biasValues = originalBias.asArray(Float.self)
        let epsilon: Float = 0.01
        var plus = biasValues, minus = biasValues
        plus[targetIndex] += epsilon
        minus[targetIndex] -= epsilon
        model.bFinalOut = MLXArray(plus)
        let (plusLoss, _) = model.loss(tokens: all, isDocumentStart: true)
        eval(plusLoss)
        let plusValue = Double(plusLoss.item(Float.self))
        model.bFinalOut = MLXArray(minus)
        let (minusLoss, _) = model.loss(tokens: all, isDocumentStart: true)
        eval(minusLoss)
        let minusValue = Double(minusLoss.item(Float.self))
        model.bFinalOut = originalBias
        let finiteDifference = (plusValue - minusValue) / (2.0 * Double(epsilon))
        let relativeGradientError = abs(automaticGradient - finiteDifference) / max(1e-5, abs(finiteDifference))

        let shuffledTargets = Array(Array(tokens.dropFirst()).reversed())
        var wrongSum = 0.0
        for pos in 0..<shuffledTargets.count {
            let start = pos * model.vocabSize
            wrongSum -= logSoftmax(Array(raw[start..<(start + model.vocabSize)]), target: Int(shuffledTargets[pos]))
        }
        let result: [String: Any] = [
            "syntheticTokens": tokens.map(Int.init),
            "lossFunctionNLL": Double(loss.item(Float.self)),
            "manualShiftedTargetNLL": manualMean,
            "absoluteLossDifference": abs(Double(loss.item(Float.self)) - manualMean),
            "maskedLossNLL": Double(maskedLoss.item(Float.self)),
            "manualMaskedNLL": manualMasked,
            "absoluteMaskedLossDifference": abs(Double(maskedLoss.item(Float.self)) - manualMasked),
            "maskedFinalTargetChangeNLLDifference": abs(Double(maskedLoss.item(Float.self)) - Double(maskedChangedLoss.item(Float.self))),
            "futureTokenChangedAtIndex": changedIndex,
            "priorLogitsMaxAbsDifference": futureLeakageMax,
            "biasGradientIndex": targetIndex,
            "automaticBiasGradient": automaticGradient,
            "finiteDifferenceBiasGradient": finiteDifference,
            "relativeGradientError": relativeGradientError,
            "shuffledTargetManualNLL": wrongSum / Double(shuffledTargets.count),
            "auxiliaryLossUsedInProduction": false,
            "causalAttentionMaskApplicable": false,
            "causalMechanism": "recurrent state; sequence scan and incremental step",
            "teacherForcing": "inputs=tokens[0..<T-1], targets=tokens[1..<T]",
        ]
        try writeJSON(result, "experiment027_objective_audit.json")
        return result
    }

    func inferenceAudit() throws -> [String: Any] {
        func compare(_ tokens: [Int32], label: String) -> [String: Any] {
            let seq = logitsFor(tokens)
            var state: [String: MLXArray]? = nil
            var incremental: [Float] = []
            for token in tokens {
                let (z, next, _, _, _) = model.forwardStepOpaque(tokenID: token, state: state, allowEarlyExit: false)
                eval(z)
                incremental += z.asArray(Float.self)
                state = next
            }
            var argmaxMismatch = 0
            for pos in 0..<tokens.count {
                let start = pos * model.vocabSize
                let a = Array(seq[start..<(start + model.vocabSize)])
                let b = Array(incremental[start..<(start + model.vocabSize)])
                if a.enumerated().max(by: { $0.element < $1.element })?.offset !=
                    b.enumerated().max(by: { $0.element < $1.element })?.offset { argmaxMismatch += 1 }
            }
            return ["label": label, "tokens": tokens.count,
                    "maxAbsLogitDifference": maxDifference(seq, incremental),
                    "meanAbsLogitDifference": zip(seq, incremental).reduce(0.0) { $0 + abs(Double($1.0) - Double($1.1)) } / Double(seq.count),
                    "argmaxMismatchPositions": argmaxMismatch]
        }
        let plain = Array("Hello, dünya! Testing 123.".utf8).map(Int32.init)
        let reset = Array("hello".utf8).map(Int32.init) + [Int32(ByteEncoder.resetTokenId)] + Array("world".utf8).map(Int32.init)
        let comparisons = [compare(plain, label: "plain"), compare(reset, label: "middle_reset")]

        let first = Array(plain.prefix(10))
        let second = Array(plain.dropFirst(10))
        let full = logitsFor(plain)
        let (firstLogits, _, _, firstState) = model.forwardSequence(tokens: MLXArray(first).reshaped([1, first.count]), isDocumentStart: true)
        eval(firstLogits, firstState.sFast, firstState.matrixMem)
        let (secondLogits, _, _, _) = model.forwardSequence(tokens: MLXArray(second).reshaped([1, second.count]), initialState: firstState)
        eval(secondLogits)
        let expectedSecond = Array(full[(first.count * model.vocabSize)...])
        let cacheDifference = maxDifference(expectedSecond, secondLogits.asArray(Float.self))

        model.memoryV6.useAcceleratedMetalKernels = false
        let sequential = logitsFor(plain)
        model.memoryV6.useAcceleratedMetalKernels = true
        let metalDifference = maxDifference(full, sequential)

        var samplingLogits = [Float](repeating: -20, count: 264)
        samplingLogits[65] = 4
        samplingLogits[66] = 2
        samplingLogits[257] = 5
        let sampleArray = MLXArray(samplingLogits).reshaped([1, 264])
        var rngA = SplitMix64(seed: 270_029), rngB = SplitMix64(seed: 270_029)
        let greedy = PFPromptConditioningInvestigator.sampleToken(logits: sampleArray, greedy: true, temperature: 1,
                                                                   topK: 0, topP: 1, allowEOS: false, rng: &rngA)
        let eosGreedy = PFPromptConditioningInvestigator.sampleToken(logits: sampleArray, greedy: true, temperature: 1,
                                                                      topK: 0, topP: 1, allowEOS: true, rng: &rngA)
        let topK1 = PFPromptConditioningInvestigator.sampleToken(logits: sampleArray, greedy: false, temperature: 1,
                                                                  topK: 1, topP: 1, allowEOS: false, rng: &rngA)
        let topP01 = PFPromptConditioningInvestigator.sampleToken(logits: sampleArray, greedy: false, temperature: 1,
                                                                   topK: 0, topP: 0.1, allowEOS: false, rng: &rngA)
        rngA = SplitMix64(seed: 270_029)
        let sequenceA = (0..<50).map { _ in PFPromptConditioningInvestigator.sampleToken(
            logits: sampleArray, greedy: false, temperature: 1.3, topK: 5, topP: 0.95,
            allowEOS: false, rng: &rngA) }
        let sequenceB = (0..<50).map { _ in PFPromptConditioningInvestigator.sampleToken(
            logits: sampleArray, greedy: false, temperature: 1.3, topK: 5, topP: 0.95,
            allowEOS: false, rng: &rngB) }
        var stable = [Float](repeating: -10_000, count: 264)
        stable[65] = 10_000; stable[66] = 9_999
        var stableRNG = SplitMix64(seed: 270_029)
        let stableToken = PFPromptConditioningInvestigator.sampleToken(
            logits: MLXArray(stable).reshaped([1, 264]), greedy: false,
            temperature: 1, topK: 2, topP: 1, allowEOS: false, rng: &stableRNG
        )
        let result: [String: Any] = [
            "fullVsIncremental": comparisons,
            "cachedVsFullMaxAbsLogitDifference": cacheDifference,
            "metalVsSequentialMaxAbsLogitDifference": metalDifference,
            "greedyWithoutEOS": Int(greedy), "greedyWithEOS": Int(eosGreedy),
            "topK1WithoutEOS": Int(topK1), "topP01WithoutEOS": Int(topP01),
            "stabilizedExtremeLogitSample": Int(stableToken),
            "seededSamplingSequencesEqual": sequenceA == sequenceB,
            "samplingSequenceA": sequenceA.map(Int.init),
            "samplingSequenceB": sequenceB.map(Int.init),
            "fixedPositionalEmbeddingPresent": false,
            "explicitContextTruncationInInference": false,
            "trainingChunkLength": metadata.chunkSize,
        ]
        try writeJSON(result, "experiment027_inference_audit.json")
        return result
    }
}
