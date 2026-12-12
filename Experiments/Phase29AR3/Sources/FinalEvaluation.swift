import Foundation
import PFNeural

private func mixed(_ partition: EpisodePartition, language: String, count: Int) -> [DynamicEpisodePair] {
    let perFamily = (count + EpisodeFamily.allCases.count - 1) / EpisodeFamily.allCases.count
    let groups = EpisodeFamily.allCases.map { family in
        PFDynamicRelationalEpisodeEngine.developmentPairs(partition: partition,
            language: language, family: family, count: perFamily)
    }
    var result: [DynamicEpisodePair] = []
    for index in 0..<perFamily {
        for group in groups where index < group.count { result.append(group[index]) }
    }
    return Array(result.prefix(count))
}

func runR3Evaluation(arm: String, seed: UInt64, steps: Int) throws {
    guard ["A", "B", "C"].contains(arm), [291301, 291302, 291303].contains(seed),
          [100, 400, 1000, 2000].contains(steps) else { throw ResearchError("Unfrozen evaluation") }
    let model = try loadR3Candidate(arm: arm, seed: seed, steps: steps)
    let started = Date()
    var categories: [String: Any] = [:]
    for language in ["en", "tr"] {
        let evaluations: [(String, [DynamicEpisodePair])] = [
            ("iid", mixed(.iidDevelopment, language: language, count: 100)),
            ("compositional", mixed(.compositionalDevelopment, language: language, count: 100)),
            ("unseenEntity", mixed(.unseenEntityDevelopment, language: language, count: 100)),
            ("templateTransfer", mixed(.templateTransfer, language: language, count: 100)),
            ("attributeReplacement", PFDynamicRelationalEpisodeEngine.developmentPairs(
                partition: .iidDevelopment, language: language, family: .replacement, count: 100)),
            ("selectiveCorrection", PFDynamicRelationalEpisodeEngine.developmentPairs(
                partition: .iidDevelopment, language: language, family: .selectiveUpdate, count: 100)),
            ("explicitCorrection", PFDynamicRelationalEpisodeEngine.developmentPairs(
                partition: .correctionTransfer, language: language, family: .correction, count: 100)),
            ("relationReversal", PFDynamicRelationalEpisodeEngine.developmentPairs(
                partition: .iidDevelopment, language: language, family: .relationReversal, count: 100)),
        ]
        for (name, pairs) in evaluations {
            categories["\(name)_\(language)"] = evaluateR3Pairs(model, pairs: pairs, detailed: true)
            try writeJSON(["arm": arm, "seed": seed, "steps": steps,
                           "complete": false, "categories": categories],
                          "evaluation_progress_\(arm)_seed\(seed)_steps\(steps).json")
            print("evaluation \(arm) seed \(seed) step \(steps) \(name) \(language) complete")
            fflush(stdout)
        }
    }
    try writeJSON(["arm": arm, "seed": seed, "steps": steps,
                   "complete": true, "categories": categories,
                   "elapsedSeconds": Date().timeIntervalSince(started),
                   "lockedTestEvaluated": false,
                   "selectionScope": "independent frozen development only"],
                  "evaluation_\(arm)_seed\(seed)_steps\(steps).json")
}

func runTrainingGeneration(arm: String, seed: UInt64, steps: Int) throws {
    guard ["A", "B", "C"].contains(arm), [291301, 291302, 291303].contains(seed),
          [100, 400, 1000, 2000].contains(steps) else { throw ResearchError("Unfrozen training evaluation") }
    let model = try loadR3Candidate(arm: arm, seed: seed, steps: steps)
    let pairs = (1...steps).map { PFDynamicRelationalEpisodeEngine.trainingPair(seed: seed, step: $0, arm: arm) }
    let result = evaluateR3Pairs(model, pairs: pairs, detailed: false)
    try writeJSON(["arm": arm, "seed": seed, "steps": steps,
                   "allScheduledTrainingPairs": result,
                   "scope": "Every scheduled training counterfactual pair, unrestricted greedy generation; includes repeats at the semantic-task level"],
                  "training_generation_\(arm)_seed\(seed)_steps\(steps).json")
}
