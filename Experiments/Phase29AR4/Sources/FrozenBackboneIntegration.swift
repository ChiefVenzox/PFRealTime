import Foundation
import MLX
import PFByteEngine
import PFNeural
import PFTraining

/// Research-only residual wrapper. Not registered in production architecture selection.
final class PFFrozenBackboneResidualResearch {
    let backbone: PFUnifiedNeuralArchitectureV2_10M
    let pathway: PFRelationalBindingEngineV1
    var outputScale = MLXArray.zeros([PFRelationalBindingEngineV1.vocabSize])

    init(backbone: PFUnifiedNeuralArchitectureV2_10M, pathwayMode: String, seed: UInt64) {
        self.backbone = backbone
        self.pathway = PFRelationalBindingEngineV1(mode: pathwayMode, seed: seed)
    }

    var newParameterCount: Int { pathway.parameterCount + PFRelationalBindingEngineV1.vocabSize }

    func combined(tokens: [Int32], scale: MLXArray? = nil) -> MLXArray {
        let input = MLXArray(tokens).reshaped([1, tokens.count])
        let base = stopGradient(backbone.forwardSequence(tokens: input, isDocumentStart: true).logits)
        let binding = pathway.forward(tokens: tokens).logits
        // Gate is bounded and inferred from causal neural logits, without an external task-type flag.
        let gate = sigmoid(binding.mean(axis: -1, keepDims: true))
        return base + gate * binding * (scale ?? outputScale)
    }
}

private func r4LoadFrozenV2() throws -> PFUnifiedNeuralArchitectureV2_10M {
    let model = PFUnifiedNeuralArchitectureV2_10M()
    let corpus = URL(fileURLWithPath: "Datasets/corpus_phase26")
    let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpus)
    guard let manifest = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
        throw R4Error("Phase 26 corpus unavailable")
    }
    let scheduler = PFPhase26CorpusScheduler(baseDirectory: corpus, datasetVersion: manifest.datasetVersion,
                                              records: acquisition.records, numLanes: 2)
    let loader = PFSustainedLearningEngineV4(model: model, scheduler: scheduler, batchSize: 2, chunkSize: 1024)
    _ = try loader.migrateOrRestore(from: r4V2Source, preserveOptimizerState: false)
    guard model.parameterCount == 10_130_329 else { throw R4Error("Frozen V2 parameter count changed") }
    return model
}

func runR4IntegrationStructureAudit() throws {
    let base = try r4LoadFrozenV2()
    let wrapper = PFFrozenBackboneResidualResearch(backbone: base, pathwayMode: "memory", seed: 291401)
    let control = PFFrozenBackboneResidualResearch(backbone: base, pathwayMode: "recurrent", seed: 291401)
    let tokens = R4EpisodeEngine.pair(seed: 291501, index: 0, partition: "iid").left.prefix
    let source = base.forwardSequence(tokens: MLXArray(tokens).reshaped([1,tokens.count]), isDocumentStart: true).logits
    let combined = wrapper.combined(tokens: tokens)
    let identical = r4Norm(source - combined)
    let zeroScale = wrapper.outputScale
    let vg = valueAndGrad({ (values: [MLXArray]) -> [MLXArray] in
        let result = wrapper.combined(tokens: tokens, scale: values[0])
        return [result[0..., (tokens.count - 1)..<tokens.count, 97..<98].sum()]
    }, argumentNumbers: [0])
    let (_, gradients) = vg([zeroScale])
    eval(gradients)
    let firstGradient = r4Norm(gradients[0])
    let underLimit = wrapper.newParameterCount <= 101_303 && control.newParameterCount == wrapper.newParameterCount
    try r4Write(["researchOnly": true, "productionSelectionChanged": false,
                 "baseParametersFrozen": base.parameterCount,
                 "bindingNewParameters": wrapper.newParameterCount,
                 "conventionalRecurrentAdapterNewParameters": control.newParameterCount,
                 "withinOnePercent": underLimit,
                 "initialCombinedMinusBaseLogitL2": identical,
                 "initialOutputScaleIsExactlyZero": true,
                 "gradientIntoZeroInitializedOutputScaleL2": firstGradient,
                 "backboneOptimizerParameters": 0,
                 "gate": "sigmoid of causal learned pathway logits; no task flag",
                 "integratedTrainingStatus": "not_eligible_until_standalone_targets_pass",
                 "pass": underLimit && identical == 0 && firstGradient > 0],
                "architecture_initial_equivalence.json")
}
