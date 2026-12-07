import Foundation
import MLX
import MLXRandom
import PFByteEngine
import PFNeural
import PFTraining

extension Phase27AuditContext {
    func microOverfitAudit() throws -> [String: Any] {
        struct Example {
            let label: String
            let prompt: String
            let answer: String
            func arrays() -> (tokens: MLXArray, mask: MLXArray) {
                let promptBytes = Array(prompt.utf8)
                let answerBytes = Array(answer.utf8)
                let tokens = [Int32(ByteEncoder.resetTokenId)] + promptBytes.map(Int32.init) + answerBytes.map(Int32.init)
                let mask = [Float](repeating: 0, count: 1 + promptBytes.count) +
                    [Float](repeating: 1, count: answerBytes.count)
                return (MLXArray(tokens).reshaped([1, tokens.count]), MLXArray(mask).reshaped([1, mask.count]))
            }
        }
        let train: [Example] = [
            .init(label: "deterministic_pattern", prompt: "Pattern: ABABAB. Continue: ", answer: "ABAB"),
            .init(label: "entity_attribute", prompt: "Fact: K=red. Question: K? Answer: ", answer: "red"),
            .init(label: "question_answer", prompt: "Question: two plus two? Answer: ", answer: "four"),
            .init(label: "context_response", prompt: "Fact: Mira owns a blue key. Question: key color? Answer: ", answer: "blue"),
        ]
        let heldout: [Example] = [
            .init(label: "heldout_entity", prompt: "Fact: L=green. Question: L? Answer: ", answer: "green"),
            .init(label: "heldout_composition", prompt: "Fact: Every miv is a dorn. Sela is a miv. Question: Sela? Answer: ", answer: "dorn"),
        ]
        let diagnostic = PFUnifiedNeuralArchitectureV2_10M()
        diagnostic.memoryV6.useAcceleratedMetalKernels = true
        let diagnosticScheduler = PFPhase26CorpusScheduler(
            baseDirectory: corpusURL, datasetVersion: "corpus_phase26_v2", records: records, numLanes: 2
        )
        let loader = PFSustainedLearningEngineV4(model: diagnostic, scheduler: diagnosticScheduler,
                                                 batchSize: 2, chunkSize: 1024)
        _ = try loader.migrateOrRestore(from: checkpoint, preserveOptimizerState: false)
        MLXRandom.seed(270_031)
        let optimizer = PFFP32MetalAdamW(learningRate: 1e-4, beta1: 0.9, beta2: 0.999,
                                         eps: 1e-8, weightDecay: 0, maxNormalizedStep: 20)
        func nll(_ example: Example) -> Double {
            let data = example.arrays()
            let (loss, _) = diagnostic.loss(tokens: data.tokens, lossMask: data.mask, isDocumentStart: true)
            eval(loss)
            return Double(loss.item(Float.self))
        }
        let initialTrain = train.map(nll)
        let initialHeld = heldout.map(nll)
        var history: [[String: Any]] = []
        var nonfinite = false
        for step in 1...40 {
            let example = train[(step - 1) % train.count]
            let data = example.arrays()
            let current = diagnostic.parameters
            let keys = current.keys.sorted()
            let pVals = keys.map { current[$0]! }
            let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var map: [String: MLXArray] = [:]
                for (index, key) in keys.enumerated() { map[key] = pList[index] }
                diagnostic.parameters = map
                let (loss, _) = diagnostic.loss(tokens: data.tokens, lossMask: data.mask, isDocumentStart: true)
                return [loss]
            }, argumentNumbers: Array(0..<pVals.count))
            let (losses, gradients) = vg(pVals)
            var gradientMap: [String: MLXArray] = [:]
            for (index, key) in keys.enumerated() { gradientMap[key] = gradients[index] }
            let (clipped, norm) = GradientEngine.clipGradientsGPU(gradientMap, maxNorm: 1.0)
            eval(losses[0], norm)
            let lossValue = losses[0].item(Float.self)
            let normValue = norm.item(Float.self)
            if !lossValue.isFinite || !normValue.isFinite { nonfinite = true; break }
            var updated = current
            optimizer.update(parameters: &updated, gradients: clipped)
            diagnostic.parameters = updated
            if step == 1 || step % 10 == 0 {
                history.append(["step": step, "currentTrainingNLL": lossValue,
                                "preclipGradientNorm": normValue,
                                "meanTrainingNLL": train.map(nll).reduce(0, +) / Double(train.count),
                                "meanHeldoutNLL": heldout.map(nll).reduce(0, +) / Double(heldout.count)])
            }
        }
        let finalTrain = train.map(nll)
        let finalHeld = heldout.map(nll)
        let initialMean = initialTrain.reduce(0, +) / Double(train.count)
        let finalMean = finalTrain.reduce(0, +) / Double(train.count)
        let reduction = (initialMean - finalMean) / max(1e-9, initialMean)
        let result: [String: Any] = [
            "seed": 270_031, "isolatedModel": true, "sourceCheckpointStep": metadata.globalStep,
            "productionWeightsModified": false, "maximumSteps": 40,
            "actualOptimizerSteps": optimizer.stepCount,
            "learningRate": 1e-4, "gradientClipNorm": 1.0,
            "trainExamples": train.map { ["label": $0.label, "prompt": $0.prompt, "answer": $0.answer] },
            "heldoutExamples": heldout.map { ["label": $0.label, "prompt": $0.prompt, "answer": $0.answer] },
            "initialTrainNLLByExample": initialTrain,
            "finalTrainNLLByExample": finalTrain,
            "initialHeldoutNLLByExample": initialHeld,
            "finalHeldoutNLLByExample": finalHeld,
            "initialMeanTrainNLL": initialMean,
            "finalMeanTrainNLL": finalMean,
            "trainNLLReductionFraction": reduction,
            "predeclaredLearnabilitySignalPassed": reduction >= 0.20,
            "nonfiniteEncountered": nonfinite,
            "history": history,
            "interpretationLimit": "Fitting four short masked answers cannot establish semantic generalization.",
        ]
        try writeJSON(result, "experiment027_micro_overfit.json")
        return result
    }
}
