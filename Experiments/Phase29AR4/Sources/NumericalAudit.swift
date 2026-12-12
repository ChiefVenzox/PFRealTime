import Foundation
import MLX
import PFByteEngine

private func r4MaxDiff(_ a: MLXArray, _ b: MLXArray) -> Double {
    eval(a, b)
    return zip(a.asArray(Float.self), b.asArray(Float.self))
        .map { abs(Double($0) - Double($1)) }.max() ?? 0
}

func runR4NumericalAudit() throws {
    let model = PFRelationalBindingEngineV1(mode: "memory", seed: 291401)
    let example = R4EpisodeEngine.pair(seed: 291401, index: 0).left
    let keys = model.parameters.keys.sorted()
    let initial = model.parameters
    let values = keys.map { initial[$0]! }
    let vg = valueAndGrad({ (arrays: [MLXArray]) -> [MLXArray] in
        model.parameters = Dictionary(uniqueKeysWithValues: zip(keys, arrays))
        return [model.loss(example)]
    }, argumentNumbers: Array(values.indices))
    let (loss, gradients) = vg(values)
    eval(loss[0], gradients)
    let lossValue = Double(loss[0].item(Float.self))
    let gradientByKey = Dictionary(uniqueKeysWithValues: zip(keys, gradients))
    var gradientRows: [[String: Any]] = []
    var worstRelative = 0.0
    for key in keys {
        let grad = gradientByKey[key]!.asArray(Float.self)
        let norm = sqrt(grad.reduce(0.0) { $0 + Double($1) * Double($1) })
        let maxAbs = grad.map { abs(Double($0)) }.max() ?? 0
        var row: [String: Any] = ["parameter": key, "gradientL2": norm,
                                  "maxAbsGradient": maxAbs, "nonzero": norm > 1e-12]
        if ["embedding", "wInput", "wRecurrent", "wAddress", "wValue", "wBridge", "wWrite", "wRead", "wOutput"].contains(key),
           let index = grad.indices.max(by: { abs(grad[$0]) < abs(grad[$1]) }) {
            let original = initial[key]!.asArray(Float.self)
            let epsilon: Float = 1e-3
            func perturbed(_ sign: Float) -> Double {
                var changed = original
                changed[index] += sign * epsilon
                var parameters = initial
                parameters[key] = MLXArray(changed).reshaped(initial[key]!.shape)
                model.parameters = parameters
                let result = model.loss(example)
                eval(result)
                return Double(result.item(Float.self))
            }
            let numerical = (perturbed(1) - perturbed(-1)) / Double(2 * epsilon)
            let analytic = Double(grad[index])
            let relative = abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-3)
            worstRelative = max(worstRelative, relative)
            row["finiteDifferenceIndex"] = index
            row["analytic"] = analytic
            row["numerical"] = numerical
            row["relativeError"] = relative
        }
        gradientRows.append(row)
    }
    model.parameters = initial
    let tokens = example.prefix
    let full = model.forward(tokens: tokens, accelerated: true)
    let reference = model.forward(tokens: tokens, accelerated: false)
    let fullReferenceLogit = r4MaxDiff(full.logits, reference.logits)
    let fullReferenceMemory = r4MaxDiff(full.state.memory, reference.state.memory)
    var state: PFRelationalBindingEngineV1.State? = nil
    var finalIncremental: MLXArray? = nil
    for token in tokens {
        let step = model.forward(tokens: [token], initialState: state, accelerated: false)
        state = step.state
        finalIncremental = step.logits
    }
    let last = full.logits[0..., (tokens.count - 1)..<tokens.count, 0...]
    let incrementalDiff = r4MaxDiff(last, finalIncremental!)
    let prefix = Array(tokens.prefix(tokens.count - 5))
    let prefixLogits = model.forward(tokens: prefix, accelerated: true).logits
    let causalPrefixDiff = r4MaxDiff(prefixLogits, full.logits[0..., 0..<prefix.count, 0...])
    let reset = Int32(ByteEncoder.resetTokenId)
    let priorA = [reset] + "unrelatedA".utf8.map(Int32.init)
    let priorB = [reset] + "unrelatedB".utf8.map(Int32.init)
    let target = [reset] + "target".utf8.map(Int32.init)
    func runStepwise(_ ids: [Int32]) -> PFRelationalBindingEngineV1.State {
        var current: PFRelationalBindingEngineV1.State? = nil
        for id in ids { current = model.forward(tokens: [id], initialState: current, accelerated: false).state }
        return current!
    }
    let independent = runStepwise(target)
    let withA = runStepwise(priorA + target)
    let withB = runStepwise(priorB + target)
    let resetMemoryDiff = max(r4MaxDiff(independent.memory, withA.memory), r4MaxDiff(independent.memory, withB.memory))
    let resetHiddenDiff = max(r4MaxDiff(independent.hidden, withA.hidden), r4MaxDiff(independent.hidden, withB.hidden))
    let resetFullLong = model.forward(tokens: priorA + target, accelerated: true).logits
    let resetFullShort = model.forward(tokens: target, accelerated: true).logits
    let crossLength = r4MaxDiff(resetFullLong[0..., priorA.count..<(priorA.count + target.count), 0...], resetFullShort)
    let plist = try PropertyListSerialization.data(fromPropertyList:
        Dictionary(uniqueKeysWithValues: keys.map { ($0, initial[$0]!.asArray(Float.self)) }),
        format: .binary, options: 0)
    let restored = try PropertyListSerialization.propertyList(from: plist, format: nil) as! [String: [Float]]
    let roundTrip = keys.allSatisfy { restored[$0] == initial[$0]!.asArray(Float.self) }
    let finitePass = worstRelative <= 0.05 && gradientRows.allSatisfy { $0["nonzero"] as? Bool == true }
    let numericalPass = fullReferenceLogit <= 0.02 && fullReferenceMemory <= 0.02 &&
        incrementalDiff <= 0.02 && causalPrefixDiff <= 0.0001 &&
        resetMemoryDiff <= 0.0001 && resetHiddenDiff <= 0.0001 &&
        crossLength <= 0.0001 && roundTrip
    try r4Write(["model": "PFRelationalBindingEngineV1", "loss": lossValue,
                 "finiteDifferenceRelativeBound": 0.05, "maxRelativeError": worstRelative,
                 "parameterGradients": gradientRows, "pass": finitePass], "gradient_validation.json")
    try r4Write(["fullMetalReferenceMaxLogit": fullReferenceLogit,
                 "fullMetalReferenceMaxMemory": fullReferenceMemory,
                 "fullIncrementalMaxLogit": incrementalDiff,
                 "futurePrefixMaxLogit": causalPrefixDiff,
                 "independentResetMaxMemory": resetMemoryDiff,
                 "independentResetMaxHidden": resetHiddenDiff,
                 "crossLengthFusedMaxLogit": crossLength,
                 "crossLengthStrictPass": crossLength <= 0.0001,
                 "checkpointArrayRoundTrip": roundTrip,
                 "historicalRawLogitBound": 0.02, "futureLeakBound": 0.0001,
                 "strictResetBound": 0.0001, "passForStandalone": numericalPass,
                 "r3OriginalCrossLengthStillFailed": true,
                 "interpretation": "New module checks are distinct from the unresolved R3 trained-V3 fused cross-length discrepancy"],
                "reset_numerical_audit.json")
    let count = model.parameterCount
    try r4Write(["backbone": ["name": "V2", "frozenParameters": 10_130_329],
                 "newTrainableParameters": count, "totalIfIntegrated": 10_130_329 + count,
                 "onePercentLimit": 101_303, "withinLimit": count <= 101_303,
                 "parameterMatchedRecurrentControl": count,
                 "neuralStateElements": model.stateElements,
                 "matrixStateElements": PFRelationalBindingEngineV1.valueDim * PFRelationalBindingEngineV1.keyDim,
                 "stateBytesFP32": model.stateElements * 4,
                 "adamMomentBytesFP32": count * 8,
                 "newComponentOnly": true], "parameter_accounting.json")
    guard finitePass && numericalPass && count <= 101_303 else {
        throw R4Error("R4 numerical/gradient/parameter gate failed")
    }
}
