import Foundation
import CryptoKit
import MLXRandom
import PFNeural

private func digestText(_ value: String) -> String {
    SHA256.hash(data: Data(value.utf8)).map { String(format: "%02x", $0) }.joined()
}

private func pairText(_ pair: DynamicEpisodePair) -> [String] {
    [pair.left.context + "\n" + pair.left.question + "\n" + pair.left.answer,
     pair.right.context + "\n" + pair.right.question + "\n" + pair.right.answer]
}

private func corpusPairs() -> [DynamicEpisodePair] {
    [291301, 291302, 291303].flatMap { seed in
        (1...400).map { PFDynamicRelationalEpisodeEngine.trainingPair(seed: UInt64(seed), step: $0, arm: "B") }
    }
}

func runDatasetAudit() throws {
    let train = corpusPairs()
    let partitions: [EpisodePartition] = [.iidDevelopment, .compositionalDevelopment,
        .unseenEntityDevelopment, .templateTransfer, .correctionTransfer, .lockedTest]
    var sets: [String: [DynamicEpisodePair]] = ["train": train]
    for partition in partitions {
        sets[partition.rawValue] = ["en", "tr"].flatMap { language in
            EpisodeFamily.allCases.flatMap { family in
                PFDynamicRelationalEpisodeEngine.developmentPairs(
                    partition: partition, language: language, family: family, count: 100)
            }
        }
    }
    let trainText = Set(train.flatMap(pairText))
    let trainCombos = Set(train.flatMap(\.targetCombinationKeys))
    let trainTasks = Set(train.map(\.semanticTaskKey))
    let trainSeeds = Set(train.map(\.seed))
    let trainIDs = Set(train.map(\.pairID))
    var partitionRows: [[String: Any]] = []
    var leakageRows: [[String: Any]] = []
    for name in ["train"] + partitions.map(\.rawValue) {
        let pairs = sets[name]!
        let texts = pairs.flatMap(pairText)
        let colors = pairs.reduce(into: [String: Int]()) { result, pair in
            result[pair.left.answer, default: 0] += 1
            result[pair.right.answer, default: 0] += 1
        }
        let checksum = digestText(texts.joined(separator: "\u{1f}"))
        partitionRows.append(["partition": name, "pairCount": pairs.count,
                              "variantCount": texts.count, "languages": ["en": pairs.filter { $0.left.language == "en" }.count,
                                                                              "tr": pairs.filter { $0.left.language == "tr" }.count],
                              "families": Dictionary(uniqueKeysWithValues: EpisodeFamily.allCases.map { family in
                                  (family.rawValue, pairs.filter { $0.family == family }.count)
                              }),
                              "templateIndices": Array(Set(pairs.map(\.template))).sorted(),
                              "distinctExactTexts": Set(texts).count,
                              "distinctSemanticTasks": Set(pairs.map(\.semanticTaskKey)).count,
                              "answerFrequencies": colors,
                              "canonicalSHA256": checksum])
        if name != "train" {
            let overlaps = texts.filter { trainText.contains($0) }.count
            let targetOverlap = Set(pairs.flatMap(\.targetCombinationKeys)).intersection(trainCombos).count
            leakageRows.append(["partition": name,
                                "exactTextOverlapsWithTrain": overlaps,
                                "targetEntityAttributeOverlapsWithTrain": targetOverlap,
                                "semanticTaskIdentityOverlapsWithTrain": Set(pairs.map(\.semanticTaskKey)).intersection(trainTasks).count,
                                "templateFamilyOverlapsWithTrain": Set(pairs.map(\.template)).intersection([0, 1]).count,
                                "episodeSeedOverlapsWithTrain": Set(pairs.map(\.seed)).intersection(trainSeeds).count,
                                "counterfactualIDOverlapsWithTrain": Set(pairs.map(\.pairID)).intersection(trainIDs).count,
                                "lexicalMultisetMatchedPairs": pairs.filter(\.lexicalMatch).count,
                                "sameQuestionPairs": pairs.filter { $0.left.question == $0.right.question }.count,
                                "differentAnswerPairs": pairs.filter { $0.left.answer != $0.right.answer }.count])
        }
    }
    let comp = leakageRows.first { $0["partition"] as? String == EpisodePartition.compositionalDevelopment.rawValue }!
    let unseen = sets[EpisodePartition.unseenEntityDevelopment.rawValue]!
    let template = leakageRows.first { $0["partition"] as? String == EpisodePartition.templateTransfer.rawValue }!
    let noExact = leakageRows.allSatisfy { ($0["exactTextOverlapsWithTrain"] as? Int ?? 1) == 0 }
    let partitionRulesPass = noExact && (comp["targetEntityAttributeOverlapsWithTrain"] as? Int == 0) &&
        unseen.allSatisfy { PFDynamicRelationalEpisodeEngine.unseenEntities.contains($0.targetEntity) } &&
        (template["templateFamilyOverlapsWithTrain"] as? Int == 0)
    try writeJSON(["generator": "PFDynamicRelationalEpisodeEngine", "version": 1,
                   "trainSeeds": [291301, 291302, 291303],
                   "trainManifestHorizonStepsPerSeed": 400,
                   "developmentPairsPerFamilyAndLanguage": 100,
                   "partitions": partitionRows,
                   "counterfactualConstruction": "Same exact question and lexical multiset; label reverses within each pair; case tag shared",
                   "semanticUniqueDefinition": "family, target, other, color set, formulation; excludes irrelevant case tag",
                   "examples": train.prefix(3).map { ["family": $0.family.rawValue,
                                                       "leftContext": $0.left.context,
                                                       "rightContext": $0.right.context,
                                                       "question": $0.left.question,
                                                       "answerA": $0.left.answer,
                                                       "answerB": $0.right.answer] }],
                  "dataset_manifest.json")
    try writeJSON(["rows": leakageRows, "partitionRulesPass": partitionRulesPass,
                   "allPairsLexicallyMatched": sets.values.flatMap { $0 }.allSatisfy(\.lexicalMatch),
                   "lockedTestUsage": "Generated only for overlap/hash audit; no checkpoint or hyperparameter selection"],
                  "dataset_leakage_audit.json")
    guard partitionRulesPass else { throw ResearchError("Dataset partition/overlap rule failed") }
}

private func bagKey(_ record: SemanticRecord) -> String {
    let withoutTag = (record.context + " " + record.question)
        .replacingOccurrences(of: #"[0-9a-f]{16}"#, with: "", options: .regularExpression)
    return withoutTag.lowercased().split { !$0.isLetter && !$0.isNumber }
        .map(String.init).sorted().joined(separator: "|")
}

private func choice(_ counts: [String: Int]?, fallback: String) -> String {
    counts?.sorted { lhs, rhs in
        lhs.value == rhs.value ? lhs.key < rhs.key : lhs.value > rhs.value
    }.first?.key ?? fallback
}

private func queriedEntity(_ record: SemanticRecord) -> String {
    (PFDynamicRelationalEpisodeEngine.trainEntities + PFDynamicRelationalEpisodeEngine.unseenEntities)
        .first(where: { record.question.contains($0) }) ?? "<none>"
}

func runShortcuts() throws {
    let names = ["majority", "questionOnly", "entityOnly", "lastMentionedAttribute", "bagOfWords"]
    var rows: [[String: Any]] = []
    let training = corpusPairs()
    for language in ["en", "tr"] {
        let palette = language == "en" ? PFDynamicRelationalEpisodeEngine.englishColors : PFDynamicRelationalEpisodeEngine.turkishColors
        var totals: [String: Int] = [:]
        var byQuestion: [String: [String: Int]] = [:]
        var byEntity: [String: [String: Int]] = [:]
        var byBag: [String: [String: Int]] = [:]
        for pair in training where pair.left.language == language {
            for record in [pair.left, pair.right] {
                totals[record.answer, default: 0] += 1
                byQuestion[record.question, default: [:]][record.answer, default: 0] += 1
                byEntity[queriedEntity(record), default: [:]][record.answer, default: 0] += 1
                byBag[bagKey(record), default: [:]][record.answer, default: 0] += 1
            }
        }
        let majority = choice(totals, fallback: palette[0])
        let selected = EpisodeFamily.allCases.flatMap { family in
            PFDynamicRelationalEpisodeEngine.developmentPairs(partition: .iidDevelopment,
                language: language, family: family, count: 100)
        }
        for name in names {
            var both = 0, individual = 0, identical = 0
            var byFamily: [String: (both: Int, individual: Int, pairs: Int)] = [:]
            for pair in selected {
                func prediction(_ record: SemanticRecord) -> String {
                    switch name {
                    case "majority": return majority
                    case "questionOnly": return choice(byQuestion[record.question], fallback: majority)
                    case "entityOnly": return choice(byEntity[queriedEntity(record)], fallback: majority)
                    case "bagOfWords": return choice(byBag[bagKey(record)], fallback: majority)
                    case "lastMentionedAttribute":
                        let words = record.context.lowercased().split { !$0.isLetter }.map(String.init)
                        return words.last(where: { palette.contains($0) }) ?? majority
                    default: return majority
                    }
                }
                let a = prediction(pair.left)
                let b = prediction(pair.right)
                let hitA = normalized(a, language: language) == normalized(pair.left.answer, language: language)
                let hitB = normalized(b, language: language) == normalized(pair.right.answer, language: language)
                both += hitA && hitB ? 1 : 0
                individual += (hitA ? 1 : 0) + (hitB ? 1 : 0)
                identical += a == b ? 1 : 0
                var group = byFamily[pair.family.rawValue] ?? (both: 0, individual: 0, pairs: 0)
                group.both += hitA && hitB ? 1 : 0
                group.individual += (hitA ? 1 : 0) + (hitB ? 1 : 0)
                group.pairs += 1
                byFamily[pair.family.rawValue] = group
            }
            rows.append(["baseline": name, "language": language, "pairCount": selected.count,
                         "bothCorrectPairs": both, "individualCorrect": individual,
                         "identicalOutputPairs": identical, "bothCorrectWilson95": wilson(both, selected.count),
                         "familyBreakdown": Dictionary(uniqueKeysWithValues: byFamily.map { family, data in
                             (family, ["bothCorrectPairs": data.both, "individualCorrect": data.individual,
                                       "pairCount": data.pairs])
                         })])
        }
    }
    MLXRandom.seed(291301)
    let random = try loadV2(seed: 291301, pretrained: false)
    var randomRows: [[String: Any]] = []
    for language in ["en", "tr"] {
        let selected = EpisodeFamily.allCases.flatMap { family in
            PFDynamicRelationalEpisodeEngine.developmentPairs(partition: .iidDevelopment,
                language: language, family: family, count: 2)
        }
        var both = 0, individual = 0
        for pair in selected {
            let ga = greedy(random, boundary: probePrefix(random, tokens: pair.left.prefix), terminator: 10, maxBytes: 24)
            let gb = greedy(random, boundary: probePrefix(random, tokens: pair.right.prefix), terminator: 10, maxBytes: 24)
            let okA = normalized(ga, language: language) == normalized(pair.left.answer, language: language)
            let okB = normalized(gb, language: language) == normalized(pair.right.answer, language: language)
            individual += (okA ? 1 : 0) + (okB ? 1 : 0)
            both += okA && okB ? 1 : 0
        }
        randomRows.append(["baseline": "randomV2Unrestricted", "language": language,
                           "pairCount": selected.count, "bothCorrectPairs": both,
                           "individualCorrect": individual, "bothCorrectWilson95": wilson(both, selected.count)])
    }
    try writeJSON(["symbolicControls": rows, "randomNeuralControls": randomRows,
                   "fitOnTrainingPairs": training.count,
                   "questionEntityBagPredictors": "majority answer per feature value on train; deterministic lexical tie; fallback to language majority",
                   "symbolicControlScope": "Dataset labels are used to score deterministic shortcut predictors only; neural inference sees prompt bytes only",
                   "questionAndBagPairInvariant": true], "shortcut_baselines.json")
}
