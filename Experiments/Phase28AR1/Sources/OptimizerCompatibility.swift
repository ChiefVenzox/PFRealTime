import Foundation
import MLX
import PFNeural
import PFTraining

func optimizerCompatibility(_ model: PFUnifiedNeuralArchitectureV2_10M,
                            root: URL) throws -> [String: Any] {
    let source = root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207/latest/optimizer_fp32.bin")
    let restored = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.995,
                                    eps: 1e-8, weightDecay: 1e-5, maxNormalizedStep: 20)
    guard restored.restoreBinaryState(try Data(contentsOf: source)) else {
        throw NSError(domain: "OptimizerCompatibility", code: 1)
    }
    restored.learningRate = 1e-4
    let fresh = PFFP32MetalAdamW(learningRate: 1e-4, beta1: restored.beta1,
                                 beta2: restored.beta2, eps: restored.eps,
                                 weightDecay: restored.weightDecay,
                                 maxNormalizedStep: restored.maxNormalizedStep)
    let e = makeSemanticDataset().first { $0.split == "train" && $0.language == "tr" }!
    let ids = e.allTokens
    let input = MLXArray(ids).reshaped([1, ids.count])
    let mask = MLXArray(e.allMask).reshaped([1, ids.count])
    let original = model.parameters
    let keys = original.keys.sorted()
    let values = keys.map { original[$0]! }
    let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
        var p: [String: MLXArray] = [:]
        for (i, key) in keys.enumerated() { p[key] = pList[i] }
        model.parameters = p
        return [model.loss(tokens: input, lossMask: mask, isDocumentStart: true).loss]
    }, argumentNumbers: Array(values.indices))
    let (losses, gradients) = vg(values)
    var gradientMap: [String: MLXArray] = [:]
    for (i, key) in keys.enumerated() { gradientMap[key] = gradients[i] }
    let (clipped, norm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1)
    eval(losses[0], norm)
    var freshParams = original, restoredParams = original
    fresh.update(parameters: &freshParams, gradients: clipped)
    restored.update(parameters: &restoredParams, gradients: clipped)
    var maxDifference = 0.0, maxFreshMove = 0.0, maxRestoredMove = 0.0
    for key in keys {
        let f = freshParams[key]!, r = restoredParams[key]!, p = original[key]!
        let d = abs(f - r).max(), fm = abs(f - p).max(), rm = abs(r - p).max()
        eval(d, fm, rm)
        maxDifference = max(maxDifference, Double(d.item(Float.self)))
        maxFreshMove = max(maxFreshMove, Double(fm.item(Float.self)))
        maxRestoredMove = max(maxRestoredMove, Double(rm.item(Float.self)))
    }
    model.parameters = original
    return ["sourceOptimizerStepBefore": restored.stepCount - 1,
            "freshOptimizerStepAfter": fresh.stepCount,
            "restoredOptimizerStepAfter": restored.stepCount,
            "sameStartingWeightsAndGradient": true,
            "maskedLossNLL": Double(losses[0].item(Float.self)),
            "preclipGradientNorm": Double(norm.item(Float.self)),
            "maxWeightDifferenceAfterOneUpdate": maxDifference,
            "maxFreshWeightMovement": maxFreshMove,
            "maxRestoredWeightMovement": maxRestoredMove,
            "originalOptimizerWasNotUsedForResearchTraining": true]
}
