import Foundation
import PFNeural

func r3ScreenPairs(_ partition: EpisodePartition, language: String) -> [DynamicEpisodePair] {
    Array(EpisodeFamily.allCases.flatMap { family in
        PFDynamicRelationalEpisodeEngine.developmentPairs(partition: partition,
            language: language, family: family, count: 3)
    }.prefix(16))
}

func evaluateR3Pairs(_ model: any PFUnifiedArchitectureModeling,
                     pairs: [DynamicEpisodePair], detailed: Bool) -> [String: Any] {
    let start = Date()
    var rows: [[String: Any]] = []
    var individual = 0, both = 0, identical = 0, firstBoth = 0, fullBoth = 0, valid = 0
    var promptTokens = 0, answerTokens = 0
    for pair in pairs {
        let a = pair.left, b = pair.right
        let pa = probePrefix(model, tokens: a.prefix)
        let pb = probePrefix(model, tokens: b.prefix)
        let ga = greedy(model, boundary: pa, terminator: 10, maxBytes: 24)
        let gb = greedy(model, boundary: pb, terminator: 10, maxBytes: 24)
        let hitA = normalized(ga, language: a.language) == normalized(a.answer, language: a.language)
        let hitB = normalized(gb, language: b.language) == normalized(b.answer, language: b.language)
        individual += (hitA ? 1 : 0) + (hitB ? 1 : 0)
        both += hitA && hitB ? 1 : 0
        identical += ga == gb ? 1 : 0
        valid += (!ga.isEmpty && ga.utf8.count <= 24 && ga.unicodeScalars.allSatisfy(CharacterSet.letters.contains) ? 1 : 0)
        valid += (!gb.isEmpty && gb.utf8.count <= 24 && gb.unicodeScalars.allSatisfy(CharacterSet.letters.contains) ? 1 : 0)
        promptTokens += a.prefix.count + b.prefix.count
        answerTokens += a.answerBytes.count + b.answerBytes.count
        var row: [String: Any] = ["pairID": pair.pairID, "family": pair.family.rawValue,
                                   "language": a.language, "expectedA": a.answer, "expectedB": b.answer,
                                   "generatedA": ga, "generatedB": gb, "correctA": hitA,
                                   "correctB": hitB, "bothCorrect": hitA && hitB,
                                   "identicalOutput": ga == gb]
        if detailed {
            let first = firstDifferentBytes(a.answer, b.answer)
            let da = first.common.isEmpty ? pa : probePrefix(model, tokens: first.common, start: pa.state)
            let db = first.common.isEmpty ? pb : probePrefix(model, tokens: first.common, start: pb.state)
            let ma = Double(da.logits[Int(first.a)] - da.logits[Int(first.b)])
            let mb = Double(db.logits[Int(first.b)] - db.logits[Int(first.a)])
            let fa = teacherScore(model, boundary: pa, answer: a.answer, terminator: 10) -
                teacherScore(model, boundary: pa, answer: b.answer, terminator: 10)
            let fb = teacherScore(model, boundary: pb, answer: b.answer, terminator: 10) -
                teacherScore(model, boundary: pb, answer: a.answer, terminator: 10)
            row["firstByteMarginA"] = ma; row["firstByteMarginB"] = mb
            row["completeAnswerMarginA"] = fa; row["completeAnswerMarginB"] = fb
            row["firstByteBothCorrect"] = ma > 0 && mb > 0
            row["completeAnswerBothCorrect"] = fa > 0 && fb > 0
            firstBoth += ma > 0 && mb > 0 ? 1 : 0
            fullBoth += fa > 0 && fb > 0 ? 1 : 0
        }
        rows.append(row)
    }
    return ["pairCount": pairs.count, "variantCount": pairs.count * 2,
            "bothCorrectPairs": both, "individualCorrect": individual,
            "exactMatchRate": Double(individual) / Double(max(1, pairs.count * 2)),
            "bothCorrectWilson95": wilson(both, pairs.count),
            "identicalOutputPairs": identical,
            "freeGenerationValidVariants": valid,
            "firstByteBothCorrectPairs": detailed ? firstBoth : NSNull(),
            "completeAnswerBothCorrectPairs": detailed ? fullBoth : NSNull(),
            "promptTokensProcessed": promptTokens, "answerTokensScored": detailed ? answerTokens : 0,
            "evaluationSeconds": Date().timeIntervalSince(start),
            "rows": rows,
            "generation": "independent unconstrained greedy; max 24 bytes; no expected-answer prefix"]
}
