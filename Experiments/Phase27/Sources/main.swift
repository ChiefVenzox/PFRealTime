import Foundation

do {
    let context = try Phase27AuditContext()
    let integrity = try context.integrityAudit()
    let baseline = try context.baselineReproduction()
    let tokenizer = try context.tokenizerAudit()
    let objective = try context.objectiveAudit()
    let inference = try context.inferenceAudit()
    let localization = try context.inferenceLocalization()
    let semantics = try context.semanticAudit()
    let conditional = try context.conditionalInformationAudit()
    let contextCapacity = try context.contextCapacityAudit()
    let activations = try context.activationAudit()
    let parameters = try context.parameterEfficiencyAudit()
    let bpb = try context.bpbDecompositionAudit()
    let micro = try context.microOverfitAudit()
    let postIntegrity = try context.integrityAudit()
    let a = (postIntegrity["weightsMatchMetadata"] as? Bool) == true &&
        ((postIntegrity["backupHashFailures"] as? [String])?.isEmpty == true) &&
        ((postIntegrity["sourceCheckpointHashFailures"] as? [String])?.isEmpty == true) &&
        (postIntegrity["nonfiniteWeights"] as? Int) == 0 &&
        (postIntegrity["optimizerShapeFailures"] as? Int) == 0
    let b = (baseline["allTestBPBWithinTolerance"] as? Bool) == true &&
        (baseline["validationWithinTolerance"] as? Bool) == true
    let localEntries = localization["entries"] as? [[String: Any]] ?? []
    let trainedMax = localEntries.filter { ($0["label"] as? String)?.hasPrefix("trained_") == true }
        .compactMap { $0["metalVsStepMax"] as? Double }.max() ?? .infinity
    let c = ((objective["absoluteLossDifference"] as? Double) ?? .infinity) <= 1e-4 &&
        ((objective["relativeGradientError"] as? Double) ?? .infinity) <= 5e-2 &&
        trainedMax <= 2e-2
    let d = (semantics["developmentCount"] as? Int) == 30 &&
        (semantics["heldoutCount"] as? Int) == 30
    let e = FileManager.default.fileExists(atPath: context.out.appendingPathComponent("experiment027_root_cause_matrix.csv").path)
    let required = [
        "experiment027_summary.md", "experiment027_metrics.csv", "experiment027_hypotheses.csv",
        "experiment027_failures.md", "experiment027_reproducibility.md",
        "experiment027_root_cause_matrix.csv", "experiment027_tokenizer_audit.json",
        "experiment027_inference_audit.json", "experiment027_semantic_benchmark.json",
        "experiment027_context_capacity.csv", "experiment027_parameter_efficiency.csv",
        "experiment027_integrity_manifest.json",
    ]
    let f = required.allSatisfy { FileManager.default.fileExists(atPath: context.out.appendingPathComponent($0).path) } &&
        ["Docs/tr/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT.md",
         "Docs/en/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT.md",
         "output/pdf/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT_TR.pdf",
         "output/pdf/PHASE_27_SEMANTIC_GENERATIVE_CAPABILITY_AUDIT_EN.pdf"].allSatisfy {
            FileManager.default.fileExists(atPath: context.root.appendingPathComponent($0).path)
        }
    let verdict = a && b && c && d && e && f ? "PASS" : "PARTIAL"
    try context.writeJSON([
        "phase": 27,
        "status": "complete",
        "verdict": verdict,
        "gates": ["A_integrity": a, "B_baseline": b, "C_mathematics": c,
                  "D_semantic_measurement": d, "E_root_cause_evidence": e, "F_reproducibility": f],
        "integrityBefore": integrity,
        "integrityAfter": postIntegrity,
        "baseline": baseline,
        "objective": objective,
        "inference": inference,
        "inferenceLocalization": localization,
        "semantics": semantics,
        "conditionalInformation": conditional,
        "contextCapacity": contextCapacity,
        "activations": activations,
        "parameters": parameters,
        "bpbDecomposition": bpb,
        "microOverfit": micro,
        "tokenizerSummary": [
            "validRoundTripLossCount": tokenizer["validRoundTripLossCount"] ?? -1,
            "byteTokenCollisions": tokenizer["byteTokenCollisions"] ?? -1,
            "crossResetMergedUnicodeScalar": tokenizer["crossResetMergedUnicodeScalar"] ?? false,
        ],
    ], "experiment027_results.json")
    print("Phase 27 audit complete: \(verdict); gates A=\(a) B=\(b) C=\(c) D=\(d) E=\(e) F=\(f)")
} catch {
    fputs("Phase 27 audit failed: \(error)\n", stderr)
    exit(1)
}
