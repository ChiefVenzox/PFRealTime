"""Assemble R2 evidence from native Swift outputs; performs no model training."""

import json
import statistics
from pathlib import Path


ROOT = Path("Experiments/Phase29AR2")


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def summarize_capacity(capacity):
    rows = []
    for run in capacity["runs"]:
        milestone = run["milestones"][-1] if run["milestones"] else None
        rows.append({
            "start": run["start"], "pairCount": run["pairCount"], "seed": run["seed"],
            "steps": run["completedSteps"], "bothCorrect": run["finalBothCorrect"],
            "firstByteBothCorrect": milestone["evaluation"]["firstByteBothCorrectPairs"] if milestone else None,
            "fullAnswerBothCorrect": milestone["evaluation"]["fullAnswerBothCorrectPairs"] if milestone else None,
            "loss": milestone["loss"] if milestone else None,
            "trainingSeconds": milestone["trainingSeconds"] if milestone else None,
            "inferenceSeconds": milestone["evaluation"]["evaluationSeconds"] if milestone else None,
            "peakRSSBytes": milestone["memory"]["peakRSSBytes"] if milestone else None,
            "metalAllocatedBytes": milestone["memory"].get("metalCurrentAllocatedBytes") if milestone else None,
            "uniqueSupervisedPositions": milestone["uniqueSupervisedPositions"] if milestone else None,
            "cumulativeSupervisedPositions": milestone["cumulativeSupervisedPositions"] if milestone else None,
            "forwardTokenPositions": milestone["forwardTokenPositions"] if milestone else None,
        })
    return rows


def test_pass(name):
    text = (ROOT / name).read_text()
    return ("Test Suite 'All tests' passed" in text and
            "Test Suite 'All tests' failed" not in text and "error:" not in text)


def main():
    capacity = read("minimal_binding_capacity.json")
    generalization = read("generalization_results.json")
    ablation = read("architecture_ablation.json")
    gradient = read("gradient_validation.json")
    numerical = read("numerical_validation.json")
    integrity = read("integrity_after.json")
    assert integrity["allHashedMatch"] and integrity["baselineComparison"]["allPreserved"]
    assert capacity["complete"] and len(capacity["runs"]) == 24
    assert generalization["complete"]

    screens = {}
    cost = []
    solved_pairs = {}
    for arm in "ABCD":
        screens[arm] = []
        solved_pairs[arm] = {}
        for seed in (291201, 291202, 291203):
            name = f"{arm}_seed{seed}_steps100"
            training = read(f"training_{name}.json")
            predictions = read(f"answer_discrimination_{name}.json")
            solved = [row["pairID"] for row in predictions["pairs"] if row["bothCorrect"]]
            solved_pairs[arm][str(seed)] = solved
            screens[arm].append({"seed": seed, "bothCorrect": training["developmentBothCorrect"],
                                 "solvedPairIDs": solved,
                                 "identicalOutputPairs": sum(row["identicalOutputPairs"] for row in predictions["summary"]),
                                 "firstByteBothCorrect": sum(row["firstDistinctBothCorrect"] for row in predictions["summary"]),
                                 "fullAnswerBothCorrect": sum(row["summedPairBothCorrect"] for row in predictions["summary"]),
                                 "generalLanguageSampleBPB": training["retentionSample"]["bpb"]})
            cost.append({key: training[key] for key in [
                "arm", "seed", "steps", "trainingSeconds", "peakRSSBytes", "mainAnswerTargets",
                "decisionTargets", "positivePairTargetsReused", "negativeContextTargets",
                "generalReplayTargets", "uniqueMainSupervisedPositions", "cumulativeMainSupervisedPositions",
                "forwardSequenceCallsPerStep", "totalForwardSequenceCalls", "backwardGraphCount",
                "curriculumOrder", "expansionEligible", "interrupted", "nonfinite"]})
    eligible = [(arm, row["seed"]) for arm, rows in screens.items() for row in rows if row["bothCorrect"] >= 2]
    extended = []
    for arm in "ABCD":
        for seed in (291201, 291202, 291203):
            path = ROOT / f"training_{arm}_seed{seed}_steps400.json"
            if path.exists():
                run = json.loads(path.read_text())
                extended.append({"arm": arm, "seed": seed, "steps": run["steps"],
                                 "bothCorrect": run["developmentBothCorrect"]})
    write("training_cost.json", {
        "capacity": summarize_capacity(capacity), "controlledArms": cost,
        "screenResults": screens, "screenEligibleFor400": eligible,
        "extendedResults": extended,
        "costMeaning": "All arms use the same main-example multiset and 100 optimizer steps. B/D add two decision forward graphs per step; C/D reorder the same examples within seed-matched curriculum blocks. Replay is zero in all arms.",
    })

    retention_files = sorted(ROOT.glob("retention_*.json"))
    retention = {path.stem.removeprefix("retention_"): json.loads(path.read_text()) for path in retention_files}
    assert "baseline" in retention
    for arm, seed in eligible:
        assert f"{arm}_seed{seed}_steps100" in retention, "Eligible candidate retention missing"
    write("general_language_retention.json", {
        "evaluations": retention,
        "eligibleCandidates": [f"{arm}_seed{seed}_steps100" for arm, seed in eligible],
        "matchedPartitions": True,
        "historicalGateHAndI": "Original historical gates retained; no short or cross-lineage measurement substitutes for them.",
    })

    r1_state = json.loads(Path("Experiments/Phase29AR1/state_separability.json").read_text())
    r1_interventions = json.loads(Path("Experiments/Phase29AR1/causal_state_interventions.json").read_text())
    r1_readout = json.loads(Path("Experiments/Phase29AR1/readout_gain_sweep.json").read_text())
    trained_state = read("trained_state_retention.json")
    state_summary = []
    for lineage in ("V2", "V3"):
        for distance in (0, 16, 64, 128, 256, 512, 1024):
            selected = [row for row in trained_state["rows"] if row["lineage"] == lineage and
                        row["distance"] == distance and row["boundary"] == "answerBoundary"]
            matrix = "matrixMem" if lineage == "V2" else "deltaMem"
            state_summary.append({"lineage": lineage, "distance": distance,
                "pairCount": len(selected),
                "meanMatrixRelativeDistance": statistics.mean(row["relativeDistances"][matrix] for row in selected),
                "meanFastRelativeDistance": statistics.mean(row["relativeDistances"]["sFast"] for row in selected),
                "meanLogitRelativeDistance": statistics.mean(row["relativeDistances"]["logits"] for row in selected),
                "firstByteBothCorrect": sum(row["firstByteMarginA"] > 0 and row["firstByteMarginB"] > 0 for row in selected)})
    binding_success = any(row["start"] == "randomV2" and row["pairCount"] == 2 and
                          row["bothCorrect"] == 2 for row in summarize_capacity(capacity))
    write("causal_bottleneck.json", {
        "minimalBindingLearnable": binding_success,
        "primaryCase": "E" if binding_success else "undetermined",
        "secondaryCase": "B: delayed context dependence disappears at longer distractor distances in the isolated overfit probes",
        "caseMeaning": "Small train-only sets learned; independent contexts require separate generalization and retention evidence",
        "r1StateRows": len(r1_state["rows"]),
        "r1InterventionRows": len(r1_interventions["rows"]),
        "r1V3ReadoutGainResults": [{"alpha": a,
            "bothCorrect": sum(row["bothCorrect"] for row in r1_readout["rows"] if row["alpha"] == a)}
            for a in (0, 0.5, 1)],
        "generalizationV2": [{"category": row["category"],
            "bothCorrect": row["evaluation"]["bothCorrectPairs"],
            "pairCount": row["evaluation"]["pairCount"]} for row in generalization["results"]],
        "generalizationV3": [{"category": row["category"],
            "bothCorrect": row["evaluation"]["bothCorrectPairs"],
            "pairCount": row["evaluation"]["pairCount"]} for row in generalization["v3Random400"]["results"]],
        "v2StateAblation": ablation["v2Random400"],
        "v3StateAblation": ablation["v3Random400"],
        "trainedAnswerBoundaryStateByDelay": state_summary,
        "ablationReading": "The two-pair overfit remains 2/2 when relational matrix state is zeroed at every inference token in both V2 and V3, but falls to 0/2 when temporal bands are zeroed. This localizes this tiny solution to temporal state; it does not prove relational memory is globally useless.",
        "interpretationLimit": "Overfit capacity and state ablations do not isolate a unique production bottleneck or establish generalization.",
    })
    write("research_decision.json", {
        "schemaVersion": 2,
        "r1SolvedPairOverlap": False,
        "minimalBindingCapacityDemonstrated": binding_success,
        "primaryCase": "E" if binding_success else "undetermined",
        "secondaryCase": "B for delayed recall, pending larger-sample causal replication",
        "architectureInterventionSelected": False,
        "reason": "Both V2 and V3 can overfit contradictory train-only pairs; V3 already implements the proposed normalized delta rule and a learned memory readout path. Test curriculum and objective separately before introducing a redundant mechanism.",
        "controlledComparison": "A original; B + first-byte decision; C same examples sorted within easy-to-hard blocks; D C + decision",
        "developmentScreen": screens,
        "eligibleFor400": eligible,
        "officialPhase29Status": "BLOCKED",
    })

    historical = json.loads(Path("Experiments/Phase29AR1/acceptance_matrix.json").read_text())
    gates = historical["gates"]
    root_pass = test_pass("root_test.log")
    control_pass = test_pass("control_test.log")
    for row in gates:
        if row["gate"] == "B": row["evidence"] = "R2 integrity_before/after: all 294 prior digests and five reference bundles preserved"
        if row["gate"] == "E": row["evidence"] += "; R2 controlled development 100-step screen in training_cost.json"
        if row["gate"] == "M":
            row["status"] = "PASS" if root_pass and control_pass else "FAIL"
            row["evidence"] = f"R2 complete root test pass={root_pass}; PFControlPlane pass={control_pass}"
    write("acceptance_matrix.json", {
        "criteriaChanged": False, "officialPhase29Started": False,
        "gates": gates,
        "diagnostics": {
            "capacityComplete": capacity["complete"], "gradientPass": gradient["allChecksPass"],
            "metalReferenceDifference": numerical["metalVsSwiftReferenceMaxRawLogitDifference"],
            "fullStepDifference": numerical["fullVsIncrementalMaxRawLogitDifference"],
            "futureLeakage": numerical["futurePrefixMaxRawLogitDifference"],
            "resetIsolationMaxRawLogitDifference": numerical["resetIsolationMaxRawLogitDifference"],
            "resetMeetsRawLogitTolerance": numerical["resetMeetsRawLogitTolerance"],
            "resetMeetsStrictFutureLeakageTolerance": numerical["resetMeetsStrictFutureLeakageTolerance"],
            "newArchitectureMechanism": False,
        },
    })
    blockers = [row["gate"] for row in gates if row["status"] != "PASS"]
    write("final_gate_summary.json", {
        "verdict": "BLOCKED" if blockers else "PASS",
        "officialPhase29Started": False,
        "blockingGates": blockers,
        "minimalContradictoryBindingLearnable": binding_success,
        "bestTrainOnlyCapacity": [row for row in summarize_capacity(capacity) if row["pairCount"] == 128],
        "bestDevelopmentBothCorrect": max(row["bothCorrect"] for rows in screens.values() for row in rows),
        "eligibleFor400": eligible,
        "historicalDigestPreserved": integrity["baselineComparison"]["allPreserved"],
        "rootTestsPassed": root_pass, "controlTestsPassed": control_pass,
        "strictResetProbePassed": numerical["resetMeetsStrictFutureLeakageTolerance"],
        "scope": "Diagnostic train-only memorization does not open the historical Phase 29 semantic gate",
    })


if __name__ == "__main__":
    main()
