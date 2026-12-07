import Foundation
import MLX
import PFByteEngine
import PFNeural

func optimizedObjectiveAudit(_ model: PFUnifiedNeuralArchitectureV2_10M) -> [String: Any] {
    let ids = [Int32(ByteEncoder.resetTokenId)] + Array("ABABABACAB".utf8).map(Int32.init)
    let tokens = MLXArray(ids).reshaped([1, ids.count])
    let (modelLoss, _) = model.loss(tokens: tokens, isDocumentStart: true)
    let (logits, _, _, _) = model.forwardSequence(
        tokens: MLXArray(Array(ids.dropLast())).reshaped([1, ids.count - 1]), isDocumentStart: true)
    eval(modelLoss, logits)
    let raw = logits.asArray(Float.self)
    func nll(_ row: [Float], _ target: Int) -> Double {
        let top = Double(row.max() ?? 0)
        return top + log(row.reduce(0.0) { $0 + exp(Double($1) - top) }) - Double(row[target])
    }
    let per = (0..<(ids.count - 1)).map { t in
        nll(Array(raw[(t * model.vocabSize)..<((t + 1) * model.vocabSize)]), Int(ids[t + 1]))
    }
    let manual = per.reduce(0, +) / Double(per.count)
    var mask = [Float](repeating: 0, count: ids.count)
    for t in 1..<ids.count where t % 2 == 1 { mask[t] = 1 }
    let maskArray = MLXArray(mask).reshaped([1, ids.count])
    let (masked, _) = model.loss(tokens: tokens, lossMask: maskArray, isDocumentStart: true)
    eval(masked)
    let manualMasked = (1..<ids.count).filter { mask[$0] > 0 }.map { per[$0 - 1] }.reduce(0, +) /
        Double(mask.filter { $0 > 0 }.count)
    let causal = [Int32(ByteEncoder.resetTokenId)] + Array("0123456789abcdefghijklmnopqrstuvw".utf8).map(Int32.init)
    var changed = causal
    changed[23] = 90
    let (before, _, _, _) = model.forwardSequence(tokens: MLXArray(causal).reshaped([1, causal.count]), isDocumentStart: true)
    let (after, _, _, _) = model.forwardSequence(tokens: MLXArray(changed).reshaped([1, changed.count]), isDocumentStart: true)
    eval(before, after)
    let b = before.asArray(Float.self), a = after.asArray(Float.self)
    let leakage = zip(b.prefix(23 * model.vocabSize), a.prefix(23 * model.vocabSize))
        .map { abs(Double($0) - Double($1)) }.max() ?? 0
    let original = model.wFinalOut
    let vg = valueAndGrad({ (weights: [MLXArray]) -> [MLXArray] in
        model.wFinalOut = weights[0]
        let (loss, _) = model.loss(tokens: tokens, lossMask: maskArray, isDocumentStart: true)
        return [loss]
    }, argumentNumbers: [0])
    let (_, grads) = vg([original])
    eval(grads[0])
    let grad = grads[0].asArray(Float.self)
    let index = grad.indices.max(by: { abs(grad[$0]) < abs(grad[$1]) }) ?? 0
    let originalValues = original.asArray(Float.self)
    let epsilon: Float = 0.01
    var plus = originalValues, minus = originalValues
    plus[index] += epsilon; minus[index] -= epsilon
    model.wFinalOut = MLXArray(plus).reshaped(original.shape)
    let (plusLoss, _) = model.loss(tokens: tokens, lossMask: maskArray, isDocumentStart: true)
    eval(plusLoss)
    model.wFinalOut = MLXArray(minus).reshaped(original.shape)
    let (minusLoss, _) = model.loss(tokens: tokens, lossMask: maskArray, isDocumentStart: true)
    eval(minusLoss)
    model.wFinalOut = original
    let finite = Double(plusLoss.item(Float.self) - minusLoss.item(Float.self)) / (2 * Double(epsilon))
    let relative = abs(Double(grad[index]) - finite) / max(1e-5, abs(finite))
    let nllError = abs(Double(modelLoss.item(Float.self)) - manual)
    let maskedError = abs(Double(masked.item(Float.self)) - manualMasked)
    return ["shiftedNLL": Double(modelLoss.item(Float.self)), "manualShiftedNLL": manual,
            "shiftedNLLError": nllError, "maskedNLL": Double(masked.item(Float.self)),
            "manualMaskedNLL": manualMasked, "maskedNLLError": maskedError,
            "futureLeakage": leakage, "gradientWeightFlatIndex": index,
            "automaticGradient": Double(grad[index]), "finiteDifferenceGradient": finite,
            "gradientRelativeError": relative,
            "pass": nllError <= 1e-4 && maskedError <= 1e-4 && leakage <= 1e-4 && relative <= 0.05]
}
