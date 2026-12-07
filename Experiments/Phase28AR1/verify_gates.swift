import Foundation

let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let out = root.appendingPathComponent("Experiments/Phase28AR1")
func read(_ name: String) throws -> [String: Any] {
    let data = try Data(contentsOf: out.appendingPathComponent(name))
    guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        throw NSError(domain: "R1Verification", code: 1)
    }
    return object
}
func number(_ object: [String: Any], _ key: String) -> Double { (object[key] as? NSNumber)?.doubleValue ?? .infinity }
func integer(_ object: [String: Any], _ key: String) -> Int { (object[key] as? NSNumber)?.intValue ?? -1 }
func yes(_ object: [String: Any], _ key: String) -> Bool { object[key] as? Bool == true }
func wilson(_ successes: Int, _ n: Int) -> [Double] {
    let z = 1.959963984540054, p = Double(successes) / Double(n)
    let denominator = 1 + z * z / Double(n)
    let center = (p + z * z / (2 * Double(n))) / denominator
    let half = z * sqrt(p * (1 - p) / Double(n) + z * z / (4 * Double(n * n))) / denominator
    return [max(0, center - half), min(1, center + half)]
}

do {
    let before = try read("integrity_before.json")
    let after = try read("integrity_after.json")
    let a1 = try read("gate_a1_fused.json")
    let a1Old = try read("gate_a1_fused_tf32_on.json")
    let sample = try read("sample_bpb_fused.json")
    let objective = try read("optimized_objective_audit.json")
    let canonical = try read("canonical_audit.json")
    let speed = try read("canonical_speed.json")
    let dataset = try read("semantic_manifest.json")
    let selection = try read("semantic_selection.json")
    let held = try read("locked_test_masked.json")
    let arms = try ["standard", "masked", "counterfactual", "hybrid"].map { try read("training_\($0).json") }
    let retention = try ["standard", "masked", "counterfactual", "hybrid"].map { try read("sample_bpb_\($0).json") }
    let integrityPass = yes(before, "passed") && yes(after, "passed") &&
        integer(after, "backupFileCount") == 2018 &&
        before["weightSHA256"] as? String == after["weightSHA256"] as? String &&
        before["optimizerSHA256"] as? String == after["optimizerSHA256"] as? String
    let a1Pass = yes(a1, "gateA1ProbePass") && number(a1, "maximumRawAbsLogit") <= 0.02 &&
        number(sample, "maximumAbsLogitDifference") <= 0.02 &&
        number(sample, "fullMetalBPB") <= 2.10 && yes(objective, "pass")
    let a2Pass = yes(canonical, "gateA2MathChecksPass") && yes(speed, "timeGatePass") &&
        yes(speed, "memoryGatePass") && number(sample, "correctedStepBPB") <= 2.10
    let dataPass = yes(dataset, "uniqueIDs") && yes(dataset, "validPairs") &&
        integer(dataset, "exactContextLeakageCount") == 0 &&
        integer(dataset, "normalizedTemplateOverlapAcrossSplits") == 0
    let armsPass = arms.allSatisfy { integer($0, "endStep") == 100 && !yes($0, "nonfinite") }
    let selected = selection["selectedArm"] as? String ?? ""
    let languages = held["languages"] as? [[String: Any]] ?? []
    let semanticPass = languages.count == 2 && languages.allSatisfy {
        number($0, "basicGenerationAccuracy") >= 0.75 &&
        number($0, "basicRankingAccuracy") >= 0.75 &&
        number($0, "bothCorrectAccuracy") >= 0.70 &&
        number($0, "meanContextAdvantageVsFree") > 0.02 &&
        number($0, "meanContextAdvantageVsReordered") > 0.02
    } && (retention[1]["fullMetalBPB"] as? Double ?? .infinity) <= 2.10
    var uncertainty: [[String: Any]] = []
    for lang in languages {
        let n = integer(lang, "basicN"), correct = integer(lang, "basicCorrect")
        let ranked = integer(lang, "basicRankCorrect"), pairs = integer(lang, "counterfactualPairs")
        let both = integer(lang, "bothCorrectPairs")
        uncertainty.append(["language": lang["language"] ?? "?",
                            "basicGenerationWilson95": wilson(correct, n),
                            "basicRankingWilson95": wilson(ranked, n),
                            "counterfactualBothCorrectWilson95": wilson(both, pairs)])
    }
    let summary: [String: Any] = [
        "phase": "28A-R1", "status": "complete", "verdict": semanticPass && a1Pass && integrityPass ? "PASS" : "PARTIAL",
        "integrityPass": integrityPass, "gateA1Pass": a1Pass, "gateA2ResearchPass": a2Pass,
        "semanticDatasetPass": dataPass, "fourArmBudgetPass": armsPass,
        "semanticAcceptancePass": semanticPass, "selectedDiagnosticArm": selected,
        "tf32OnMaximumRawLogit": number(a1Old, "maximumRawAbsLogit"),
        "tf32OffMaximumRawLogit": number(a1, "maximumRawAbsLogit"),
        "tf32OffIndependentSampleMaximumRawLogit": number(sample, "maximumAbsLogitDifference"),
        "preAdaptationBPB": number(sample, "fullMetalBPB"),
        "postAdaptationBPBByArm": Dictionary(uniqueKeysWithValues: zip(["standard", "masked", "counterfactual", "hybrid"],
                                              retention.map { number($0, "fullMetalBPB") })),
        "lockedTest": languages, "wilson95": uncertainty,
        "pilotPreserved": FileManager.default.fileExists(atPath: out.appendingPathComponent("pilot_shared_templates/locked_test_masked.json").path),
        "phase29Started": false
    ]
    let data = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: out.appendingPathComponent("final_gate_summary.json"), options: .atomic)
    guard integrityPass && a1Pass && a2Pass && dataPass && armsPass else {
        throw NSError(domain: "R1Verification", code: 2)
    }
    print("R1 verification: A1 PASS; A2 research PASS; semantic \(semanticPass ? "PASS" : "FAIL"); integrity PASS")
} catch {
    fputs("R1 verification failed: \(error)\n", stderr)
    exit(1)
}
