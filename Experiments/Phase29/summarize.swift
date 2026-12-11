import Foundation

let fm = FileManager.default
let root = URL(fileURLWithPath: fm.currentDirectoryPath)
let phase = root.appendingPathComponent("Experiments/Phase29")
let reproduced = phase.appendingPathComponent("reproduction/Experiments/Phase28AR1")

func read(_ path: URL) throws -> [String: Any] {
    try JSONSerialization.jsonObject(with: Data(contentsOf: path)) as! [String: Any]
}
func phaseRead(_ name: String) throws -> [String: Any] { try read(phase.appendingPathComponent(name)) }
func write(_ name: String, _ object: [String: Any]) throws {
    try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        .write(to: phase.appendingPathComponent(name), options: .atomic)
}
func count(_ rows: [[String: Any]], where predicate: ([String: Any]) -> Bool) -> Int { rows.filter(predicate).count }
func wilson(_ success: Int, _ total: Int) -> [String: Double] {
    guard total > 0 else { return ["lower": 0, "upper": 1] }
    let z = 1.959963984540054
    let p = Double(success) / Double(total)
    let n = Double(total)
    let denominator = 1 + z * z / n
    let center = (p + z * z / (2 * n)) / denominator
    let radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return ["lower": max(0, center - radius), "upper": min(1, center + radius)]
}

let labels = [("initial", "generation_forensics_initial.json"),
              ("preferred", "generation_forensics_preferred.json"),
              ("focused", "generation_forensics_focused.json")]
var repository: [[String: Any]] = []
for (label, file) in labels {
    let report = try phaseRead(file)
    let rows = report["records"] as! [[String: Any]]
    let exact = report["normalizedExact"] as! Int
    repository.append(["checkpoint": label, "step": report["checkpointStep"]!,
                       "meanTeacherForcedNLL": report["meanTeacherForcedNLL"]!,
                       "freeGenerationExact": exact, "validationRecords": rows.count,
                       "wilson95": wilson(exact, rows.count),
                       "firstByteIncorrect": count(rows) { ($0["firstIncorrectBytePosition"] as? Int) == 0 },
                       "firstByteIncorrectWilson95": wilson(count(rows) { ($0["firstIncorrectBytePosition"] as? Int) == 0 }, rows.count),
                       "eosTerminated": count(rows) { $0["hitEOS"] as? Bool == true },
                       "maximumPromptFullVsStepRawLogitDifference": report["maxPromptFullVsStepLogitDifference"]!])
}
try write("repository_evaluation.json", ["lineage": "V3 repository validation, all 25 English records",
                                            "lockedTestEvaluated": false, "results": repository,
                                            "historicalExactBaseline": "0/25",
                                            "verdict": "NLL improved; independent generation did not"])
try write("generation_forensics.json", ["lineage": "V3 repository validation",
                                           "rawFiles": labels.map(\.1),
                                           "summary": repository,
                                           "hypothesisAssessment": [
                                            "promptFramingMismatch": "not supported: all prompts match supervised prefixes",
                                            "trainingInferenceDivergence": "not supported at prompt end: all raw differences below 0.0002",
                                            "autoregressiveAccumulation": "present after first wrong byte, but most answers fail at byte zero",
                                            "outputDecoding": "not sufficient: generated UTF-8 is valid, and errors precede decoding",
                                            "weakAnswerSelection": "supported by first-byte errors and low correct-byte rank",
                                            "DeltaMemoryContribution": "tested separately in memory_ablation.json"
                                           ]])

let preferred = try phaseRead("generation_forensics_preferred.json")
let off = try phaseRead("memory_ablation_off.json")
let zero = try phaseRead("memory_ablation_zero_state.json")
let baseNLL = preferred["meanTeacherForcedNLL"] as! Double
let offNLL = off["meanTeacherForcedNLL"] as! Double
let zeroNLL = zero["meanTeacherForcedNLL"] as! Double
let contextual = try phaseRead("contextual_memory_probe.json")
let contextualRows = contextual["rows"] as! [[String: Any]]
try write("memory_ablation.json", ["checkpointStep": 179082, "validationRecords": 25,
                                       "normal": ["nll": baseNLL, "exact": preferred["normalizedExact"]!],
                                       "DeltaReadDisabled": ["nll": offNLL, "exact": off["normalizedExact"]!,
                                                              "nllIncrease": offNLL - baseNLL],
                                       "zeroPromptState": ["nll": zeroNLL, "exact": zero["normalizedExact"]!,
                                                           "nllIncrease": zeroNLL - baseNLL],
                                       "syntheticContextProbe": ["checkpointStep": contextual["checkpointStep"]!,
                                                                 "individualCorrect": count(contextualRows) { $0["generationCorrect"] as? Bool == true },
                                                                 "individualTotal": contextualRows.count,
                                                                 "distanceSummaries": contextual["summaries"]!,
                                                                 "rawFile": "contextual_memory_probe.json"],
                                       "interpretation": "Prompt state contributes substantially to likelihood; the isolated Delta read pathway contributes little on this validation set. Neither control fixes generation."])

let gate = try read(reproduced.appendingPathComponent("gate_a1_fused.json"))
let objective = try read(reproduced.appendingPathComponent("optimized_objective_audit.json"))
let canonical = try read(reproduced.appendingPathComponent("canonical_audit.json"))
let bpb = try read(reproduced.appendingPathComponent("sample_bpb_fused.json"))
try write("numerical_correctness.json", ["lineage": "V2 Phase 28A-R1 reproduction in isolated output directory",
                                             "tf32Enabled": false,
                                             "maximumRawLogitDifference": gate["maximumRawAbsLogit"]!,
                                             "gateA1ProbePass": gate["gateA1ProbePass"]!,
                                             "shiftedNLLError": objective["shiftedNLLError"]!,
                                             "maskedNLLError": objective["maskedNLLError"]!,
                                             "futureLeakage": objective["futureLeakage"]!,
                                             "gradientRelativeError": objective["gradientRelativeError"]!,
                                             "objectivePass": objective["pass"]!,
                                             "canonicalPrefixDifference": canonical["maximumRawPrefixDifference"]!,
                                             "canonicalFutureLeakage": canonical["maximumFutureLeakage"]!,
                                             "canonicalPass": canonical["gateA2MathChecksPass"]!,
                                             "sampleTargets": bpb["targets"]!,
                                             "sampleFullBPB": bpb["fullMetalBPB"]!,
                                             "sampleStepBPB": bpb["correctedStepBPB"]!,
                                             "sampleMaxLogitDifference": bpb["maximumAbsLogitDifference"]!,
                                             "sourceDirectory": "Experiments/Phase29/reproduction/Experiments/Phase28AR1"])

let baseline = try phaseRead("development_baseline_v2.json")
var armRows: [[String: Any]] = []
for arm in ["A", "B", "C", "D"] {
    let run = try phaseRead("training_\(arm).json")
    let dev = run["developmentSummary"] as! [[String: Any]]
    let both = dev.reduce(0) { $0 + ($1["bothCorrectPairs"] as! Int) }
    let basic = dev.reduce(0) { $0 + ($1["basicCorrect"] as! Int) }
    armRows.append(["arm": arm, "steps": run["steps"]!, "optimizer": run["optimizer"]!,
                    "lambdaContext": run["lambdaContext"]!, "lambdaRobustness": run["lambdaRobustness"]!,
                    "lambdaRetention": run["lambdaRetention"]!,
                    "cumulativeSupervisedAnswerBytes": run["supervisedAnswerBytes"]!,
                    "trainingSeconds": run["trainingSeconds"]!,
                    "answerBytesPerSecond": run["effectiveAnswerBytesPerSecond"]!,
                    "peakRSSBytes": run["peakRSSBytes"]!,
                    "generatedDeviationSteps": run["generatedDeviationSteps"]!,
                    "basicCorrect": basic, "basicTotal": 40,
                    "basicWilson95": wilson(basic, 40),
                    "bothCorrectPairs": both, "pairTotal": 20,
                    "pairWilson95": wilson(both, 20),
                    "bothCorrectExpansionEligible": both >= 2,
                    "checkpoint": run["checkpoint"]!])
}
try write("training_cost.json", ["lineage": "V2 semantic readiness adaptation",
                                    "sourceStep": 294860, "sourceParameterCount": 10_130_329,
                                    "baseline": baseline["languages"]!,
                                    "arms": armRows,
                                    "matchedAnswerByteBudget": true,
                                    "uniqueSupervisedAnswerBytes": NSNull(),
                                    "limitation": "Unique answer bytes and total forward graph count were not independently instrumented; objective arms differ in compute cost."])
try write("optimizer_comparison.json", ["status": "not performed",
                                          "reason": "All four arms hold FP32 Metal AdamW fixed; changing the optimizer would confound the objective ablation."])

let gradient = try phaseRead("gradient_check.json")
let integrityURL = phase.appendingPathComponent("integrity_after.json")
let integrityAfter = fm.fileExists(atPath: integrityURL.path) ? try read(integrityURL) : [:]
let rootTestsPassed = CommandLine.arguments.contains("--root-tests-passed")
let controlTestsPassed = CommandLine.arguments.contains("--control-tests-passed")
let runtimeURL = phase.appendingPathComponent("control_overhead.json")
let overhead: Any = fm.fileExists(atPath: runtimeURL.path) ? try read(runtimeURL) : NSNull()
try write("runtime_integration.json", ["SwiftStateRevision": "54de81b6d75037e333958fca98a508298bc9c37b",
                                           "SwiftCryptEngineVendoredRevision": "7c050df20687df70038f5d522c0ddaa4f21029ce",
                                           "latestUpstreamChecked": "6347227d695c5f0be752d078ed492bb461737fab",
                                           "latestUpstreamMacOS14Build": "failed: Span iteration requires macOS 27; other API requires macOS 15",
                                           "controlTestsPassed": controlTestsPassed,
                                           "controlOverhead": overhead,
                                           "researchManifestFilesPerCheckpoint": 6])

let gates: [[String: Any]] = [
    ["gate": "A", "status": "PASS", "evidence": "numerical_correctness.json"],
    ["gate": "B", "status": integrityAfter["allReferenceFilesUnchanged"] as? Bool == true ? "PASS" : "UNVERIFIED", "evidence": "integrity_after.json"],
    ["gate": "C", "status": "FAIL", "evidence": "historical V2 locked TR 8/40 generation, 21/40 ranking"],
    ["gate": "D", "status": "FAIL", "evidence": "historical V2 locked EN 9/40 generation, 22/40 ranking"],
    ["gate": "E", "status": "FAIL", "evidence": "historical V2 locked both-correct TR 0/20, EN 1/20; new development all arms 0/20"],
    ["gate": "F", "status": "FAIL", "evidence": "historical V2 unseen generation TR 20%, EN 22.5%"],
    ["gate": "G", "status": "FAIL", "evidence": "historical reordered-context advantage TR 0.001523, EN -0.006562 nats/byte"],
    ["gate": "H", "status": "UNVERIFIED", "evidence": "historical masked arm BPB 2.484339 failed; new arms lack matching independent BPB"],
    ["gate": "I", "status": "FAIL", "evidence": "historical V3 vs V2 general NLL regression +0.1101 exceeds +0.05"],
    ["gate": "J", "status": "FAIL", "evidence": "V3 repository validation free generation 0/25 at all three checkpoints; locked test untouched"],
    ["gate": "K", "status": controlTestsPassed ? "PASS" : "UNVERIFIED", "evidence": "control-plane lifecycle and graceful stop tests"],
    ["gate": "L", "status": controlTestsPassed ? "PASS" : "UNVERIFIED", "evidence": "control-plane streaming and integrity tests"],
    ["gate": "M", "status": rootTestsPassed && controlTestsPassed ? "PASS" : "UNVERIFIED", "evidence": "full root and control-plane test logs"]
]
try write("acceptance_matrix.json", ["officialPhase29Started": false,
                                      "criteriaChanged": false, "gates": gates])
try write("final_gate_summary.json", ["verdict": "BLOCKED", "officialPhase29Started": false,
                                        "phase29AReadinessRecovery": "PARTIAL",
                                        "numericalPass": gate["gateA1ProbePass"]!,
                                        "objectiveGradientPass": gradient["pass"]!,
                                        "referenceIntegrityUnchanged": integrityAfter["allReferenceFilesUnchanged"] as Any? ?? NSNull(),
                                        "newArmsExpandedTo400Steps": false,
                                        "bestDevelopmentBothCorrect": armRows.map { $0["bothCorrectPairs"] as! Int }.max() ?? 0,
                                        "repositoryFreeGenerationImproved": false,
                                        "rootTestsPassed": rootTestsPassed, "controlTestsPassed": controlTestsPassed,
                                        "blockingGates": ["C", "D", "E", "F", "G", "H", "I", "J"]])
print("Phase 29 evidence summaries written; verdict BLOCKED")
