import Foundation

func runCostAudit() throws {
    var rows: [[String: Any]] = []
    for budget in [100, 400] {
        for seed in [UInt64(291301), 291302, 291303] {
            for arm in ["A", "B", "C"] {
                var main = 0, auxiliary = 0, targets = 0
                for step in 1...budget {
                    let pair = PFDynamicRelationalEpisodeEngine.trainingPair(seed: seed, step: step, arm: arm)
                    main += pair.left.tokens.count + pair.right.tokens.count - 2
                    targets += pair.left.answerBytes.count + pair.right.answerBytes.count
                    if arm == "C" {
                        let first = firstDifferentBytes(pair.left.answer, pair.right.answer)
                        auxiliary += pair.left.prefix.count + pair.right.prefix.count + 2 * first.common.count
                    }
                }
                rows.append(["arm": arm, "seed": seed, "steps": budget,
                             "mainForwardTokenPositions": main,
                             "auxiliaryForwardTokenPositions": auxiliary,
                             "totalForwardTokenPositions": main + auxiliary,
                             "mainAnswerTargets": targets,
                             "forwardSequenceCalls": budget * (arm == "C" ? 4 : 2),
                             "backwardGraphs": budget])
            }
        }
    }
    try writeJSON(["rows": rows,
                   "method": "Regenerated frozen Swift step schedule; counts every input token position in both main and first-byte auxiliary forward graphs; no model execution"],
                  "forward_cost_audit.json")
}
