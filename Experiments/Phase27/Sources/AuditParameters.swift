import Foundation
import MLX
import MLXRandom
import PFNeural
import PFTraining

extension Phase27AuditContext {
    func parameterEfficiencyAudit() throws -> [String: Any] {
        func component(_ key: String) -> String {
            if key == "embedding" { return "embedding" }
            if key.hasPrefix("mem_") { return "memory" }
            if key.hasPrefix("wMem") || key.hasPrefix("wCtx") || key.hasPrefix("gate") { return "context_modulation" }
            if key.hasPrefix("wExit") || key.hasPrefix("bExit") { return "early_exit" }
            if key.hasPrefix("wStage") || key.hasPrefix("bStage") { return "hierarchical_stages" }
            return "final_output"
        }
        let parameters = model.parameters
        let keys = parameters.keys.sorted()
        let values = keys.map { parameters[$0]! }
        let tokens = [Int32(258)] + Array("A blue key opens a quiet door.".utf8).map(Int32.init)
        let sequence = MLXArray(tokens).reshaped([1, tokens.count])
        let gradientFunction = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
            var map: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { map[key] = pList[index] }
            self.model.parameters = map
            let (loss, _) = self.model.loss(tokens: sequence, isDocumentStart: true)
            return [loss]
        }, argumentNumbers: Array(0..<values.count))
        let (losses, gradients) = gradientFunction(values)
        eval(losses[0])
        eval(gradients)
        model.parameters = parameters

        var tensorRows: [[String: Any]] = []
        var byComponent: [String: (count: Int, tensorCount: Int, gradNormSquared: Double, gradNearZero: Int)] = [:]
        var totalNonfiniteGradients = 0
        for (index, key) in keys.enumerated() {
            let weight = values[index], gradient = gradients[index]
            eval(weight, gradient)
            let w = weight.asArray(Float.self).map(Double.init)
            let g = gradient.asArray(Float.self).map(Double.init)
            let n = max(1, w.count)
            let wL2 = sqrt(w.reduce(0) { $0 + $1 * $1 })
            let gSq = g.reduce(0) { $0 + $1 * $1 }
            let gradZero = g.filter { abs($0) < 1e-8 }.count
            let gradNonfinite = g.filter { !$0.isFinite }.count
            totalNonfiniteGradients += gradNonfinite
            let group = component(key)
            var agg = byComponent[group] ?? (0, 0, 0, 0)
            agg.count += w.count; agg.tensorCount += 1; agg.gradNormSquared += gSq; agg.gradNearZero += gradZero
            byComponent[group] = agg
            tensorRows.append([
                "name": key, "component": group, "shape": weight.shape, "parameters": w.count,
                "meanAbsWeight": w.reduce(0) { $0 + abs($1) } / Double(n),
                "maxAbsWeight": w.map(abs).max() ?? 0,
                "weightL2Norm": wL2,
                "nearZeroWeightFraction": Double(w.filter { abs($0) < 1e-8 }.count) / Double(n),
                "gradientL2Norm": sqrt(gSq),
                "nearZeroGradientFraction": Double(gradZero) / Double(max(1, g.count)),
                "nonfiniteGradientCount": gradNonfinite,
            ])
        }
        let componentRows: [[String: Any]] = byComponent.keys.sorted().map { group in
            let a = byComponent[group]!
            return ["component": group, "parameters": a.count, "tensorCount": a.tensorCount,
                    "parameterFraction": Double(a.count) / Double(model.parameterCount),
                    "oneBatchGradientL2Norm": sqrt(a.gradNormSquared),
                    "oneBatchNearZeroGradientFraction": Double(a.gradNearZero) / Double(max(1, a.count))]
        }
        let rankKeys = ["wFinalOut", "wMemCtxBottleneck", "wStage1", "wMemToStage1"]
        var ranks: [[String: Any]] = []
        for key in rankKeys {
            guard let w = parameters[key], w.shape.count == 2 else { continue }
            let gram = matmul(w.transposed(1, 0), w)
            eval(gram)
            let raw = gram.asArray(Float.self).map(Double.init)
            let dimension = gram.shape[0]
            let trace = (0..<dimension).reduce(0.0) { $0 + raw[$1 * dimension + $1] }
            let frobSquared = raw.reduce(0.0) { $0 + $1 * $1 }
            ranks.append(["tensor": key, "shape": w.shape,
                          "participationRatioRankProxy": trace * trace / max(1e-15, frobSquared),
                          "maximumPossibleRank": min(w.shape[0], w.shape[1])])
        }
        let sourceModel = PFUnifiedNeuralArchitectureV2_10M()
        let sourceScheduler = PFPhase26CorpusScheduler(baseDirectory: corpusURL, datasetVersion: "corpus_phase26_v2",
                                                       records: records, numLanes: 2)
        let sourceLoader = PFSustainedLearningEngineV4(model: sourceModel, scheduler: sourceScheduler,
                                                       batchSize: 2, chunkSize: 1024)
        _ = try sourceLoader.migrateOrRestore(from: root.appendingPathComponent("Checkpoints/phase26_production_10m/latest"),
                                             preserveOptimizerState: false)
        MLXRandom.seed(seed)
        let randomModel = PFUnifiedNeuralArchitectureV2_10M()
        func rankProxy(_ w: MLXArray) -> Double {
            let gram = matmul(w.transposed(1, 0), w)
            eval(gram)
            let raw = gram.asArray(Float.self).map(Double.init)
            let n = gram.shape[0]
            let trace = (0..<n).reduce(0.0) { $0 + raw[$1 * n + $1] }
            return trace * trace / max(1e-15, raw.reduce(0) { $0 + $1 * $1 })
        }
        let rankControls: [[String: Any]] = rankKeys.compactMap { key in
            guard let source = sourceModel.parameters[key], let rand = randomModel.parameters[key],
                  let final = parameters[key] else { return nil }
            return ["tensor": key, "sourceRankProxy": rankProxy(source),
                    "finalRankProxy": rankProxy(final), "randomRankProxy": rankProxy(rand)]
        }
        let result: [String: Any] = [
            "parameterCount": model.parameterCount,
            "registeredTrainableParameterCount": model.parameterCount,
            "nontrainablePersistentParameterCount": 0,
            "tensorCount": keys.count,
            "oneBatchLossNLL": losses[0].item(Float.self),
            "oneBatchNonfiniteGradientCount": totalNonfiniteGradients,
            "components": componentRows,
            "tensors": tensorRows,
            "selectedMatrixEffectiveRankProxies": ranks,
            "selectedMatrixRankControls": rankControls,
            "rankCaveat": "Participation ratio is not algebraic rank; gradient participation comes from one fixed synthetic batch.",
        ]
        try writeJSON(result, "experiment027_parameter_efficiency.json")
        let header = "component,parameters,parameter_fraction,tensor_count,one_batch_gradient_l2,one_batch_near_zero_gradient_fraction\n"
        let csv = header + componentRows.map { row in
            "\(row["component"]!),\(row["parameters"]!),\(row["parameterFraction"]!),\(row["tensorCount"]!),\(row["oneBatchGradientL2Norm"]!),\(row["oneBatchNearZeroGradientFraction"]!)"
        }.joined(separator: "\n") + "\n"
        try writeText(csv, "experiment027_parameter_efficiency.csv")
        return result
    }
}
