import Foundation
import MLX
import MLXRandom
import PFByteEngine
import PFNeural

extension Phase27AuditContext {
    func activationAudit() throws -> [String: Any] {
        func stats(_ x: MLXArray) -> [String: Any] {
            eval(x)
            let values = x.asArray(Float.self).map(Double.init)
            let count = Double(max(1, values.count))
            let mean = values.reduce(0, +) / count
            let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / count
            let norm = sqrt(values.reduce(0) { $0 + $1 * $1 })
            return ["count": values.count, "mean": mean, "variance": variance,
                    "l2Norm": norm,
                    "nearZeroFraction": Double(values.filter { abs($0) < 1e-5 }.count) / count,
                    "absAboveFiveFraction": Double(values.filter { abs($0) > 5 }.count) / count,
                    "nonfiniteCount": values.filter { !$0.isFinite }.count]
        }
        let input = Array("A quiet river carries silver stones. Sessiz bir nehir gümüş taşlar taşır. A quiet river carries silver stones.".utf8)
            .prefix(64).map { Int($0) }
        var state = model.memoryV6.initialMemoryState(batchSize: 1)
        var byLayer: [String: [[String: Any]]] = [:]
        var hiddenVectors: [[Double]] = []
        for token in input {
            let x = model.embedding[token].reshaped([1, model.embeddingDim])
            let (memOut, nextState) = model.memoryV6.step(x: x, state: state)
            let ctx1 = tanh(matmul(memOut, model.wMemToStage1)) * model.gateStage1
            let h1 = maximum(matmul(x, model.wStage1) + model.bStage1 + ctx1, MLXArray(Float(0)))
            let ctx2 = tanh(matmul(memOut, model.wMemToStage2)) * model.gateStage2
            let h2 = maximum(matmul(h1, model.wStage1To2) + model.bStage1To2 + ctx2, MLXArray(Float(0)))
            let ctxLatent = tanh(matmul(memOut, model.wMemCtxBottleneck))
            let ctx3 = matmul(ctxLatent, model.wCtxToStage3) * model.gateStage3
            let h3 = maximum(matmul(h2, model.wStage2To3) + model.bStage2To3 + ctx3, MLXArray(Float(0)))
            let fused = concatenated([h3, memOut], axis: -1)
            let mean = fused.mean(axis: -1, keepDims: true)
            let variance = ((fused - mean) * (fused - mean)).mean(axis: -1, keepDims: true)
            let hidden = ((fused - mean) / sqrt(variance + 1e-5)) * model.lnGamma + model.lnBeta
            let logits = matmul(hidden, model.wFinalOut) + model.bFinalOut
            for (name, value) in [("embedding", x), ("memory", memOut), ("stage1", h1),
                                  ("stage2", h2), ("stage3", h3), ("normalized", hidden),
                                  ("logits", logits)] {
                byLayer[name, default: []].append(stats(value))
            }
            eval(hidden)
            hiddenVectors.append(hidden.asArray(Float.self).map(Double.init))
            state = nextState
        }
        var layerSummary: [[String: Any]] = []
        for name in byLayer.keys.sorted() {
            let rows = byLayer[name] ?? []
            let n = Double(max(1, rows.count))
            func avg(_ key: String) -> Double { rows.reduce(0) { $0 + (($1[key] as? Double) ?? 0) } / n }
            layerSummary.append(["layer": name, "positions": rows.count,
                                 "meanActivation": avg("mean"), "meanVariance": avg("variance"),
                                 "meanL2Norm": avg("l2Norm"), "meanNearZeroFraction": avg("nearZeroFraction"),
                                 "meanAbsAboveFiveFraction": avg("absAboveFiveFraction"),
                                 "nonfiniteCount": rows.reduce(0) { $0 + (($1["nonfiniteCount"] as? Int) ?? 0) }])
        }
        let n = hiddenVectors.count, d = hiddenVectors.first?.count ?? 0
        var featureMean = [Double](repeating: 0, count: d)
        for row in hiddenVectors { for j in 0..<d { featureMean[j] += row[j] / Double(n) } }
        let centered = hiddenVectors.map { row in (0..<d).map { row[$0] - featureMean[$0] } }
        func dot(_ a: [Double], _ b: [Double]) -> Double {
            var s = 0.0
            for j in 0..<d { s += a[j] * b[j] }
            return s
        }
        var trace = 0.0, gramFrobSquared = 0.0
        for i in 0..<n {
            trace += dot(centered[i], centered[i])
            for j in 0..<n {
                let g = dot(centered[i], centered[j])
                gramFrobSquared += g * g
            }
        }
        let rankProxy = trace * trace / max(1e-15, gramFrobSquared)
        func cosine(_ a: [Double], _ b: [Double]) -> Double {
            let denom = sqrt(dot(a, a) * dot(b, b))
            return dot(a, b) / max(1e-15, denom)
        }
        let adjacent = (0..<(n - 1)).map { cosine(hiddenVectors[$0], hiddenVectors[$0 + 1]) }
        let far = (0..<(n - 32)).map { cosine(hiddenVectors[$0], hiddenVectors[$0 + 32]) }
        let finalState: [String: [String: Any]] = [
            "fast": stats(state.sFast), "mid": stats(state.sMid), "phrase": stats(state.sPhrase),
            "slow": stats(state.sSlow), "ultra": stats(state.sUltra), "matrix": stats(state.matrixMem),
        ]
        MLXRandom.seed(seed)
        let random = PFUnifiedNeuralArchitectureV2_10M()
        var randomState = random.memoryV6.initialMemoryState(batchSize: 1)
        var randomZeros: [String: Int] = ["stage1": 0, "stage2": 0, "stage3": 0]
        var randomCounts: [String: Int] = ["stage1": 0, "stage2": 0, "stage3": 0]
        for token in input {
            let x = random.embedding[token].reshaped([1, random.embeddingDim])
            let (mem, nextState) = random.memoryV6.step(x: x, state: randomState)
            let h1 = maximum(matmul(x, random.wStage1) + random.bStage1 +
                             tanh(matmul(mem, random.wMemToStage1)) * random.gateStage1, MLXArray(Float(0)))
            let h2 = maximum(matmul(h1, random.wStage1To2) + random.bStage1To2 +
                             tanh(matmul(mem, random.wMemToStage2)) * random.gateStage2, MLXArray(Float(0)))
            let h3 = maximum(matmul(h2, random.wStage2To3) + random.bStage2To3 +
                             matmul(tanh(matmul(mem, random.wMemCtxBottleneck)), random.wCtxToStage3) * random.gateStage3,
                             MLXArray(Float(0)))
            for (name, value) in [("stage1", h1), ("stage2", h2), ("stage3", h3)] {
                eval(value)
                let values = value.asArray(Float.self)
                randomZeros[name, default: 0] += values.filter { abs($0) < 1e-5 }.count
                randomCounts[name, default: 0] += values.count
            }
            randomState = nextState
        }
        var randomFractions: [String: Double] = [:]
        for name in randomZeros.keys {
            randomFractions[name] = Double(randomZeros[name] ?? 0) / Double(max(1, randomCounts[name] ?? 0))
        }
        let result: [String: Any] = [
            "inputUTF8Bytes": input, "positions": n, "hiddenDimension": d,
            "layers": layerSummary, "finalMemoryState": finalState,
            "centeredHiddenParticipationRatioRankProxy": rankProxy,
            "rankProxyUpperBound": min(n - 1, d),
            "meanAdjacentHiddenCosine": adjacent.reduce(0, +) / Double(max(1, adjacent.count)),
            "mean32ByteSeparatedHiddenCosine": far.reduce(0, +) / Double(max(1, far.count)),
            "gateStage1": stats(model.gateStage1),
            "gateStage2": stats(model.gateStage2),
            "gateStage3": stats(model.gateStage3),
            "randomModelStageNearZeroFractions": randomFractions,
            "measurementPath": "Sequential forwardStep-equivalent equations; no architecture mutation",
        ]
        try writeJSON(result, "experiment027_activation_propagation.json")
        return result
    }
}
