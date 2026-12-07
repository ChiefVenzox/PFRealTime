import Foundation
import MLXRandom
import PFNeural
import PFTraining

extension Phase27AuditContext {
    func conditionalInformationAudit() throws -> [String: Any] {
        let trained = PFConditionalInformationEvaluator.evaluateModel(
            label: "phase26_completion", model: model
        )
        MLXRandom.seed(seed)
        let random = PFUnifiedNeuralArchitectureV2_10M()
        let untrained = PFConditionalInformationEvaluator.evaluateModel(
            label: "random_v2_10m", model: random
        )
        let encoder = JSONEncoder()
        let trainedObject = try JSONSerialization.jsonObject(with: encoder.encode(trained)) as? [String: Any] ?? [:]
        let randomObject = try JSONSerialization.jsonObject(with: encoder.encode(untrained)) as? [String: Any] ?? [:]
        let result: [String: Any] = ["seed": seed, "trained": trainedObject, "random": randomObject,
                                     "probeCount": PFConditionalInformationEvaluator.buildHeldOutCondProbes().count,
                                     "note": "Supplementary fixed probes; literal corpus overlap not independently certified."]
        try writeJSON(result, "experiment027_conditional_information.json")
        return result
    }
}
