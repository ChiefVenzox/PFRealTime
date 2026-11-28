import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Multi-metric outcome report for continual learning evaluation.
public struct ContinualLearningReport: Codable, Sendable {
    public let accuracyA_afterA: Float
    public let accuracyA_afterB_unconstrained: Float
    public let accuracyA_afterB_plasticity: Float
    public let accuracyB_afterB_unconstrained: Float
    public let accuracyB_afterB_plasticity: Float
    public let catastrophicForgettingUnconstrained: Float
    public let catastrophicForgettingPlasticity: Float
    public let backwardTransferPlasticity: Float
    public let forwardTransferPlasticity: Float
    public let knowledgeRetentionPercentage: Float
    public let meanFisherImportance: Float
    public let consolidatedParameterRatio: Float
    public let elapsedSeconds: Double
}

/// Experimental neural plasticity and synaptic consolidation engine.
/// Protects vital consolidated pathways using empirical Fisher Information estimation (Elastic Weight Consolidation)
/// and dynamically modulates learning rates via surprise/error signals to prevent catastrophic forgetting.
public final class PFNeuralPlasticityEngine: @unchecked Sendable {
    public struct SynapticImportance: @unchecked Sendable {
        public var fisherDiagonal: [String: MLXArray]
        public var optimalWeights: [String: MLXArray]
        public var totalParameters: Int
    }

    public var lambdaPlasticity: Float // Consolidation penalty weight
    public var gammaSensitivity: Float // Error-modulated damping factor
    public private(set) var consolidatedTaskCount: Int = 0
    private var consolidatedState: SynapticImportance?

    public init(lambdaPlasticity: Float = 100.0, gammaSensitivity: Float = 0.5) {
        self.lambdaPlasticity = lambdaPlasticity
        self.gammaSensitivity = gammaSensitivity
    }

    /// Estimates the diagonal empirical Fisher Information matrix F_i = E[(∂L/∂θ_i)^2] over sample tokens.
    public func estimateFisherInformation(
        model: PFAdaptiveStateV4,
        tokens: [Int],
        chunkLength: Int = 32,
        sampleCount: Int = 8
    ) -> SynapticImportance {
        let paramKeys = Array(model.parameters.keys).sorted()
        var fisherDiag: [String: MLXArray] = [:]
        for k in paramKeys {
            fisherDiag[k] = MLXArray.zeros(model.parameters[k]!.shape)
        }

        let strideLen = max(1, (tokens.count - chunkLength) / max(1, sampleCount))
        var actualSamples = 0

        for s in 0..<sampleCount {
            let offset = s * strideLen
            guard offset + chunkLength <= tokens.count else { break }
            let slice = Array(tokens[offset..<(offset + chunkLength)])
            let inputTokens = MLXArray(slice.map { Int32($0) }).reshaped([1, chunkLength])

            let paramValues = paramKeys.map { model.parameters[$0]! }
            let lossAndGradFn = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in paramKeys.enumerated() {
                    pDict[k] = pList[i]
                }
                model.parameters = pDict
                let (loss, _) = model.loss(tokens: inputTokens, isDocumentStart: true)
                return [loss]
            }, argumentNumbers: Array(0..<paramValues.count))

            let (_, gradList) = lossAndGradFn(paramValues)
            for (i, k) in paramKeys.enumerated() {
                let g = gradList[i]
                if let cur = fisherDiag[k] {
                    fisherDiag[k] = cur + (g * g)
                }
            }
            actualSamples += 1
        }

        if actualSamples > 0 {
            let scale = Float(1.0 / Float(actualSamples))
            for k in paramKeys {
                fisherDiag[k] = fisherDiag[k]! * MLXArray(scale)
            }
        }

        var optWeights: [String: MLXArray] = [:]
        var totalCount = 0
        for (k, v) in model.parameters {
            optWeights[k] = v
            totalCount += v.size
        }

        return SynapticImportance(
            fisherDiagonal: fisherDiag,
            optimalWeights: optWeights,
            totalParameters: totalCount
        )
    }

    /// Consolidates synaptic weights from a completed task into persistent memory.
    public func consolidateTask(importance: SynapticImportance) {
        if let existing = consolidatedState {
            var mergedFisher: [String: MLXArray] = [:]
            for (k, fNew) in importance.fisherDiagonal {
                if let fOld = existing.fisherDiagonal[k] {
                    mergedFisher[k] = fOld + fNew
                } else {
                    mergedFisher[k] = fNew
                }
            }
            consolidatedState = SynapticImportance(
                fisherDiagonal: mergedFisher,
                optimalWeights: importance.optimalWeights,
                totalParameters: importance.totalParameters
            )
        } else {
            consolidatedState = importance
        }
        consolidatedTaskCount += 1
    }

    /// Computes the synaptic consolidation penalty: L_consolidation = (λ/2) * Σ F_i * (θ_i - θ*_i)^2
    public func computeConsolidationLoss(currentParameters: [String: MLXArray]) -> MLXArray {
        guard let state = consolidatedState, lambdaPlasticity > 0 else {
            return MLXArray(0.0)
        }

        var totalPenalty = MLXArray(0.0)
        let halfLambda = MLXArray(lambdaPlasticity * 0.5)

        for (k, theta) in currentParameters {
            guard let fDiag = state.fisherDiagonal[k],
                  let thetaOpt = state.optimalWeights[k] else { continue }
            let diff = theta - thetaOpt
            let penalty = (fDiag * (diff * diff)).sum()
            totalPenalty = totalPenalty + penalty
        }

        return totalPenalty * halfLambda
    }

    /// Applies error-modulated plasticity gradients to parameter updates.
    /// Modulates update magnitude: Δθ_i = -lr * g_i / (1 + γ * F_i)
    public func modulateGradients(
        gradients: inout [String: MLXArray],
        currentParameters: [String: MLXArray]
    ) {
        guard let state = consolidatedState else { return }

        for (k, grad) in gradients {
            guard let fDiag = state.fisherDiagonal[k],
                  let thetaOpt = state.optimalWeights[k],
                  let theta = currentParameters[k] else { continue }

            // 1. Add analytic consolidation gradient: λ * F_i * (θ_i - θ*_i)
            let diff = theta - thetaOpt
            let ewcGrad = fDiag * diff * MLXArray(lambdaPlasticity)
            let totalGrad = grad + ewcGrad

            // 2. Modulate sensitivity inversely with synaptic importance: 1 / (1 + γ * F_i)
            let damping = MLXArray(1.0) / (MLXArray(1.0) + (fDiag * MLXArray(gammaSensitivity)))
            gradients[k] = totalGrad * damping
        }
    }

    /// Evaluates accuracy of the model on a token sequence.
    public func evaluateAccuracy(model: PFAdaptiveStateV4, tokens: [Int], chunkLength: Int = 32) -> Float {
        guard tokens.count > chunkLength else { return 0.0 }
        var correct = 0
        var total = 0

        let numChunks = min(8, (tokens.count - chunkLength) / chunkLength)
        for c in 0..<numChunks {
            let offset = c * chunkLength
            let slice = Array(tokens[offset..<(offset + chunkLength)])
            let inTokens = MLXArray(slice.map { Int32($0) }).reshaped([1, chunkLength])
            let (logits, _) = model.forwardSequence(tokens: inTokens, isDocumentStart: true)
            eval(logits)

            let targetTokens = Array(slice[1...])
            let predTokens = argMax(logits, axis: -1)[0, 0..<(chunkLength - 1)]
            eval(predTokens)

            let predArr = predTokens.asArray(Int32.self)
            for (idx, target) in targetTokens.enumerated() {
                if Int(predArr[idx]) == target {
                    correct += 1
                }
                total += 1
            }
        }

        return total > 0 ? (Float(correct) / Float(total)) : 0.0
    }

    /// Runs a complete Continual Learning experiment comparing unconstrained learning vs synaptic plasticity.
    public func evaluateContinualLearning(
        trainTokensA: [Int],
        trainTokensB: [Int],
        testTokensA: [Int],
        testTokensB: [Int],
        steps: Int = 30,
        learningRate: Float = 1e-3
    ) -> ContinualLearningReport {
        let t0 = DispatchTime.now()

        // 1. Initialize two identical models for A/B ablation
        let modelUnconstrained = PFAdaptiveStateV4(vocabSize: 264, embeddingDim: 160, fastDim: 64, midDim: 64, slowDim: 64, ultraDim: 64)
        let modelPlastic = PFAdaptiveStateV4(vocabSize: 264, embeddingDim: 160, fastDim: 64, midDim: 64, slowDim: 64, ultraDim: 64)
        modelPlastic.parameters = modelUnconstrained.parameters

        let optUnconstrained = PFMetalOptimizerV2(learningRate: learningRate, blockSize: 64)
        let optPlastic = PFMetalOptimizerV2(learningRate: learningRate, blockSize: 64)

        let pKeys = Array(modelPlastic.parameters.keys).sorted()
        let chunkLen = 32

        // 2. Train both models on Task A (e.g. Turkish Literature)
        for s in 0..<steps {
            let offset = (s * chunkLen) % max(1, trainTokensA.count - chunkLen)
            let slice = Array(trainTokensA[offset..<(offset + chunkLen)])
            let inArr = MLXArray(slice.map { Int32($0) }).reshaped([1, chunkLen])

            // Model Unconstrained
            let pValsU = pKeys.map { modelUnconstrained.parameters[$0]! }
            let lossGradU = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in pKeys.enumerated() { pDict[k] = pList[i] }
                modelUnconstrained.parameters = pDict
                let (loss, _) = modelUnconstrained.loss(tokens: inArr, isDocumentStart: true)
                return [loss]
            }, argumentNumbers: Array(0..<pValsU.count))

            let (_, gradsUList) = lossGradU(pValsU)
            var gradDictU = [String: MLXArray]()
            for (i, k) in pKeys.enumerated() { gradDictU[k] = gradsUList[i] }
            var pU = modelUnconstrained.parameters
            optUnconstrained.update(parameters: &pU, gradients: gradDictU)
            modelUnconstrained.parameters = pU

            // Model Plastic
            let pValsP = pKeys.map { modelPlastic.parameters[$0]! }
            let lossGradP = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in pKeys.enumerated() { pDict[k] = pList[i] }
                modelPlastic.parameters = pDict
                let (loss, _) = modelPlastic.loss(tokens: inArr, isDocumentStart: true)
                return [loss]
            }, argumentNumbers: Array(0..<pValsP.count))

            let (_, gradsPList) = lossGradP(pValsP)
            var gradDictP = [String: MLXArray]()
            for (i, k) in pKeys.enumerated() { gradDictP[k] = gradsPList[i] }
            var pP = modelPlastic.parameters
            optPlastic.update(parameters: &pP, gradients: gradDictP)
            modelPlastic.parameters = pP
        }

        // Measure Task A baseline accuracy
        let accA_afterA = evaluateAccuracy(model: modelPlastic, tokens: testTokensA, chunkLength: chunkLen)

        // 3. Compute Fisher Information & Consolidate on modelPlastic
        let importance = estimateFisherInformation(model: modelPlastic, tokens: trainTokensA, chunkLength: chunkLen, sampleCount: 6)
        consolidateTask(importance: importance)

        var totalFisherSum: Float = 0.0
        var totalParamCount = 0
        var highImportanceCount = 0

        for (_, f) in importance.fisherDiagonal {
            eval(f)
            let fArr = f.asArray(Float.self)
            for v in fArr {
                totalFisherSum += v
                totalParamCount += 1
                if v > 1e-3 { highImportanceCount += 1 }
            }
        }
        let meanFisher = totalParamCount > 0 ? (totalFisherSum / Float(totalParamCount)) : 0.0
        let consolidatedRatio = totalParamCount > 0 ? (Float(highImportanceCount) / Float(totalParamCount)) : 0.0

        // 4. Train both models on Task B (e.g. English Science)
        for s in 0..<steps {
            let offset = (s * chunkLen) % max(1, trainTokensB.count - chunkLen)
            let slice = Array(trainTokensB[offset..<(offset + chunkLen)])
            let inArr = MLXArray(slice.map { Int32($0) }).reshaped([1, chunkLen])

            // Unconstrained model trains on B with standard gradients
            let pValsU = pKeys.map { modelUnconstrained.parameters[$0]! }
            let lossGradU = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in pKeys.enumerated() { pDict[k] = pList[i] }
                modelUnconstrained.parameters = pDict
                let (loss, _) = modelUnconstrained.loss(tokens: inArr, isDocumentStart: true)
                return [loss]
            }, argumentNumbers: Array(0..<pValsU.count))

            let (_, gradsUList) = lossGradU(pValsU)
            var gradDictU = [String: MLXArray]()
            for (i, k) in pKeys.enumerated() { gradDictU[k] = gradsUList[i] }
            var pU = modelUnconstrained.parameters
            optUnconstrained.update(parameters: &pU, gradients: gradDictU)
            modelUnconstrained.parameters = pU

            // Plastic model trains on B with EWC synaptic penalty and gradient modulation
            let pValsP = pKeys.map { modelPlastic.parameters[$0]! }
            let lossGradP = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var pDict = [String: MLXArray]()
                for (i, k) in pKeys.enumerated() { pDict[k] = pList[i] }
                modelPlastic.parameters = pDict
                let (loss, _) = modelPlastic.loss(tokens: inArr, isDocumentStart: true)
                return [loss]
            }, argumentNumbers: Array(0..<pValsP.count))

            let (_, gradsPList) = lossGradP(pValsP)
            var gradDictP = [String: MLXArray]()
            for (i, k) in pKeys.enumerated() { gradDictP[k] = gradsPList[i] }
            var pP = modelPlastic.parameters
            modulateGradients(gradients: &gradDictP, currentParameters: pP)
            optPlastic.update(parameters: &pP, gradients: gradDictP)
            modelPlastic.parameters = pP
        }

        // 5. Evaluate retained accuracy on Task A and acquired accuracy on Task B
        let accA_afterB_unconstrained = evaluateAccuracy(model: modelUnconstrained, tokens: testTokensA, chunkLength: chunkLen)
        let accA_afterB_plastic = evaluateAccuracy(model: modelPlastic, tokens: testTokensA, chunkLength: chunkLen)

        let accB_afterB_unconstrained = evaluateAccuracy(model: modelUnconstrained, tokens: testTokensB, chunkLength: chunkLen)
        let accB_afterB_plastic = evaluateAccuracy(model: modelPlastic, tokens: testTokensB, chunkLength: chunkLen)

        let cf_unconstrained = max(0.0, accA_afterA - accA_afterB_unconstrained)
        let cf_plastic = max(0.0, accA_afterA - accA_afterB_plastic)
        let bwt_plastic = accA_afterB_plastic - accA_afterA
        let fwt_plastic = accB_afterB_plastic
        let kr_percentage = accA_afterA > 0 ? (accA_afterB_plastic / accA_afterA) * 100.0 : 100.0

        let elapsed = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9

        return ContinualLearningReport(
            accuracyA_afterA: accA_afterA,
            accuracyA_afterB_unconstrained: accA_afterB_unconstrained,
            accuracyA_afterB_plasticity: accA_afterB_plastic,
            accuracyB_afterB_unconstrained: accB_afterB_unconstrained,
            accuracyB_afterB_plasticity: accB_afterB_plastic,
            catastrophicForgettingUnconstrained: cf_unconstrained,
            catastrophicForgettingPlasticity: cf_plastic,
            backwardTransferPlasticity: bwt_plastic,
            forwardTransferPlasticity: fwt_plastic,
            knowledgeRetentionPercentage: kr_percentage,
            meanFisherImportance: meanFisher,
            consolidatedParameterRatio: consolidatedRatio,
            elapsedSeconds: elapsed
        )
    }
}
