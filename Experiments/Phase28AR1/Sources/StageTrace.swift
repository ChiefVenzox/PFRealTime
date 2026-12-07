import Foundation
import MLX
import PFNeural

func stageTrace(_ model: PFUnifiedNeuralArchitectureV2_10M,
                x: MLXArray, memory: MLXArray) -> [String: MLXArray] {
    let ctx1 = tanh(matmul(memory, model.wMemToStage1)) * model.gateStage1
    let h1 = maximum(matmul(x, model.wStage1) + model.bStage1 + ctx1, MLXArray(Float(0)))
    let ctx2 = tanh(matmul(memory, model.wMemToStage2)) * model.gateStage2
    let h2 = maximum(matmul(h1, model.wStage1To2) + model.bStage1To2 + ctx2, MLXArray(Float(0)))
    let latent = tanh(matmul(memory, model.wMemCtxBottleneck))
    let ctx3 = matmul(latent, model.wCtxToStage3) * model.gateStage3
    let h3 = maximum(matmul(h2, model.wStage2To3) + model.bStage2To3 + ctx3, MLXArray(Float(0)))
    let combined = concatenated([h3, memory], axis: -1)
    let mean = combined.mean(axis: -1, keepDims: true)
    let variance = ((combined - mean) * (combined - mean)).mean(axis: -1, keepDims: true)
    let norm = ((combined - mean) / sqrt(variance + 1e-5)) * model.lnGamma + model.lnBeta
    let logits = matmul(norm, model.wFinalOut) + model.bFinalOut
    return ["context1": ctx1, "stage1": h1, "context2": ctx2, "stage2": h2,
            "contextLatent": latent, "context3": ctx3, "stage3": h3,
            "finalNormalization": norm, "outputLogits": logits]
}

func tensorTrace(_ a: MLXArray, _ b: MLXArray) -> [String: Double] {
    eval(a, b)
    let aa = a.asArray(Float.self), bb = b.asArray(Float.self)
    let errors = zip(aa, bb).map { abs(Double($0) - Double($1)) }
    let count = Double(max(1, errors.count))
    return ["maxAbs": errors.max() ?? 0,
            "meanAbs": errors.reduce(0, +) / count,
            "rms": sqrt(errors.reduce(0) { $0 + $1 * $1 } / count),
            "maxRelativeFloor1e-6": zip(errors, bb).map { $0 / max(1e-6, abs(Double($1))) }.max() ?? 0,
            "referenceMaxAbs": bb.map { abs(Double($0)) }.max() ?? 0]
}

func stageDifferences(_ model: PFUnifiedNeuralArchitectureV2_10M,
                      x: MLXArray, fullMemory: MLXArray, stepMemory: MLXArray,
                      fullLogits: MLXArray, stepLogits: MLXArray) -> [String: Any] {
    let full = stageTrace(model, x: x, memory: fullMemory)
    let step = stageTrace(model, x: x, memory: stepMemory)
    var components: [String: [String: Double]] = [:]
    for key in full.keys.sorted() { components[key] = tensorTrace(full[key]!, step[key]!) }
    return ["components": components,
            "manualFullMemoryStageVsSequenceLogit": tensorTrace(full["outputLogits"]!, fullLogits),
            "manualStepMemoryStageVsStepLogit": tensorTrace(step["outputLogits"]!, stepLogits)]
}
