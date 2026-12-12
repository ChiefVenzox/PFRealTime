"""Assemble R3 evidence from completed native Swift runs. This script does not train models."""

import json
import random
import statistics
from pathlib import Path

ROOT = Path("Experiments/Phase29AR3")
SEEDS = (291301, 291302, 291303)


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def screen(run, partition):
    parts = [run["developmentScreen"][f"{partition}_{language}"] for language in ("en", "tr")]
    return {"bothCorrect": sum(part["bothCorrectPairs"] for part in parts),
            "pairCount": sum(part["pairCount"] for part in parts),
            "individualCorrect": sum(part["individualCorrect"] for part in parts),
            "identicalOutputs": sum(part["identicalOutputPairs"] for part in parts)}


def test_pass(name):
    content = (ROOT / name).read_text()
    return "Test Suite 'All tests' passed" in content and "Test Suite 'All tests' failed" not in content and "error:" not in content


def summarize_eval(evaluation):
    summary = {}
    for name, result in evaluation["categories"].items():
        row = {key: value for key, value in result.items() if key != "rows"}
        row["pairsPerSecond"] = result["pairCount"] / max(result["evaluationSeconds"], 1e-9)
        row["promptTokensPerSecond"] = result["promptTokensProcessed"] / max(result["evaluationSeconds"], 1e-9)
        groups = {}
        for pair in result["rows"]:
            family = pair["family"]
            groups.setdefault(family, [0, 0])
            groups[family][0] += int(pair["bothCorrect"])
            groups[family][1] += 1
        row["familyGroups"] = {key: {"bothCorrect": hits, "pairs": count}
                               for key, (hits, count) in groups.items()}
        if len(groups) > 1:
            values = list(groups.values())
            rng = random.Random(291301)
            boot = []
            for _ in range(5000):
                sample = [values[rng.randrange(len(values))] for _ in values]
                boot.append(sum(x[0] for x in sample) / sum(x[1] for x in sample))
            boot.sort()
            row["familyClusterBootstrap95"] = {"lower": boot[125], "upper": boot[4874],
                                                "groups": len(groups)}
        else:
            row["familyClusterBootstrap95"] = None
        summary[name] = row
    return summary


def main():
    reset = read("reset_numerical_audit.json")
    dataset = read("dataset_leakage_audit.json")
    shortcut = read("shortcut_baselines.json")
    forward_audit = read("forward_cost_audit.json")
    forward_by_key = {(row["arm"], row["seed"], row["steps"]): row for row in forward_audit["rows"]}
    integrity = read("integrity_after.json")
    assert dataset["partitionRulesPass"] and reset["safeForV2Training"]
    assert integrity["allHashedMatch"] and integrity["baselineComparison"]["allPreserved"]
    runs = {}
    for budget in (100, 400):
        for seed in SEEDS:
            for arm in "ABC":
                run = read(f"training_{arm}_seed{seed}_steps{budget}.json")
                assert run["completedSteps"] == budget and not run["nonfinite"]
                runs[(arm, seed, budget)] = run
            trio = [runs[(arm, seed, budget)] for arm in "ABC"]
            assert len({r["mainAnswerTargets"] for r in trio}) == 1
            assert len({r["sequenceTokenCountSHA256"] for r in trio}) == 1
    cost = []
    comparisons = []
    for budget in (100, 400):
        for seed in SEEDS:
            a = runs[("A", seed, budget)]
            for arm in "ABC":
                run = runs[(arm, seed, budget)]
                audited = forward_by_key[(arm, seed, budget)]
                assert audited["mainAnswerTargets"] == run["mainAnswerTargets"]
                assert audited["mainForwardTokenPositions"] == run["cumulativeForwardTokenPositions"]
                row_cost = {key: run[key] for key in ["arm", "seed", "requestedSteps", "completedSteps",
                    "trainingSeconds", "wallSecondsIncludingEvaluation", "mainAnswerTargets",
                    "decisionAuxiliaryTargets", "uniqueExactPromptVariants", "uniqueSemanticTasks",
                    "cumulativeForwardTokenPositions", "forwardSequenceCallsPerStep",
                    "totalForwardSequenceCalls", "backwardGraphCount", "generalLanguageReplayTargets",
                    "optimizerStateBytes", "sequenceTokenCountSHA256", "memory", "relativeParameterUpdates"]}
                row_cost["auxiliaryForwardTokenPositions"] = audited["auxiliaryForwardTokenPositions"]
                row_cost["totalForwardTokenPositions"] = audited["totalForwardTokenPositions"]
                cost.append(row_cost)
                iid = screen(run, "iidDevelopment")
                comp = screen(run, "compositionalDevelopment")
                base_iid = screen(a, "iidDevelopment")
                comparisons.append({"arm": arm, "seed": seed, "steps": budget,
                                    "trainBothCorrect": run["trainingFreeGeneration"]["bothCorrectPairs"],
                                    "trainPairs": run["trainingFreeGeneration"]["pairCount"],
                                    "iid": iid, "compositional": comp,
                                    "iidAdvantageOverMatchedStaticPairs": iid["bothCorrect"] - base_iid["bothCorrect"],
                                    "uniqueSemanticTasks": run["uniqueSemanticTasks"]})
    write("training_cost.json", {"runs": cost, "mainTargetsAndLengthDistributionsMatchedWithinSeed": True,
                                 "computeDifference": "C adds two first-byte forward graphs per step. A/B use two main forward graphs. All use one backward graph, and no general-language replay."})
    eligible_by_arm = {}
    for arm in "BC":
        qualifying = [row for row in comparisons if row["arm"] == arm and row["steps"] == 400 and
                      row["iid"]["bothCorrect"] >= 16 and
                      row["iidAdvantageOverMatchedStaticPairs"] >= 4]
        eligible_by_arm[arm] = [row["seed"] for row in qualifying]
    eligible = [arm for arm in "BC" if len(eligible_by_arm[arm]) >= 2]
    dynamic_rank = []
    for arm in "BC":
        rows = [row for row in comparisons if row["arm"] == arm and row["steps"] == 400]
        dynamic_rank.append((statistics.mean(row["iid"]["bothCorrect"] + row["compositional"]["bothCorrect"] for row in rows), arm))
    selected_arm = sorted(dynamic_rank, key=lambda item: (-item[0], item[1]))[0][1]
    selected_rows = [row for row in comparisons if row["arm"] == selected_arm and row["steps"] == 400]
    selected_seed = sorted(selected_rows, key=lambda row: (-(row["iid"]["bothCorrect"] + row["compositional"]["bothCorrect"]), row["seed"]))[0]["seed"]
    write("static_dynamic_comparison.json", {
        "screenRows": comparisons, "selectedDiagnosticArm": selected_arm,
        "selectedDiagnosticSeed": selected_seed, "selectedSteps": 400,
        "eligibleFor1000ByFrozenRule": eligible, "perArmQualifyingSeeds": eligible_by_arm,
        "groupedSeedVariation": {arm: {category: [row[category]["bothCorrect"] for row in comparisons if row["arm"] == arm and row["steps"] == 400]
                                      for category in ("iid", "compositional")} for arm in "ABC"},
        "matchedInitialWeights": "All arms load immutable V2 step 294860 afresh",
        "lockedTestUsedForSelection": False,
    })
    assert not eligible, "1000-step extension required; do not summarize before running it"
    candidate = read(f"evaluation_{selected_arm}_seed{selected_seed}_steps400.json")
    control = read(f"evaluation_A_seed{selected_seed}_steps400.json")
    objective = read(f"evaluation_C_seed{selected_seed}_steps400.json")
    assert candidate["complete"] and control["complete"] and objective["complete"]
    cand_metrics = summarize_eval(candidate)
    ctrl_metrics = summarize_eval(control)
    objective_metrics = summarize_eval(objective)
    full_training = {arm: read(f"training_generation_{arm}_seed{selected_seed}_steps400.json")["allScheduledTrainingPairs"]
                     for arm in "ABC"}
    write("dynamic_episode_results.json", {
        "selectedArm": selected_arm, "selectedSeed": selected_seed, "steps": 400,
        "selectedDevelopment": cand_metrics, "matchedStaticControl": ctrl_metrics,
        "decisionObjectiveArmC": objective_metrics,
        "fullScheduledTrainingGeneration": {arm: {key: value for key, value in result.items() if key != "rows"}
                                             for arm, result in full_training.items()},
        "fullRawEvidence": [f"evaluation_{selected_arm}_seed{selected_seed}_steps400.json",
                            f"evaluation_A_seed{selected_seed}_steps400.json",
                            f"evaluation_C_seed{selected_seed}_steps400.json"],
        "lockedTestEvaluated": False,
    })
    for filename, categories in [
        ("compositional_generalization.json", ("compositional", "unseenEntity", "templateTransfer")),
        ("attribute_replacement.json", ("attributeReplacement",)),
        ("selective_correction.json", ("selectiveCorrection", "explicitCorrection")),
    ]:
        keys = [f"{category}_{language}" for category in categories for language in ("en", "tr")]
        write(filename, {"selectedArm": selected_arm, "selectedSeed": selected_seed,
                         "candidate": {key: cand_metrics[key] for key in keys},
                         "matchedStatic": {key: ctrl_metrics[key] for key in keys},
                         "decisionObjectiveArmC": {key: objective_metrics[key] for key in keys},
                         "interval": "Wilson 95% paired; seed-group variation is in static_dynamic_comparison.json"})
    state = read(f"state_audit_{selected_arm}_seed{selected_seed}_steps400.json")
    static_state = read(f"state_audit_A_seed{selected_seed}_steps400.json")
    objective_state = read(f"state_audit_C_seed{selected_seed}_steps400.json")
    write("state_interventions.json", {"candidate": state,
                                        "matchedStatic": static_state,
                                        "decisionObjectiveArmC": objective_state,
                                        "interpretationLimit": "Small development subset and state distances alone cannot prove semantic operations"})
    iid = [cand_metrics[f"iid_{language}"] for language in ("en", "tr")]
    short_hits = sum(x["bothCorrectPairs"] for x in iid)
    short_total = sum(x["pairCount"] for x in iid)
    write("distance_retention.json", {
        "distance0IIDBothCorrect": short_hits, "distance0IIDPairs": short_total,
        "distance0PairedAccuracy": short_hits / short_total,
        "longerDistances": {str(n): {"status": "not_run", "reason": "Frozen protocol requires short-context IID paired accuracy >=80% before increasing distance"}
                            for n in (16, 64, 128, 256, 512, 1024)},
        "familiesMeasuredAtDistance0":
            ["basic", "replacement", "multiEntity", "selectiveUpdate", "relationReversal", "correction"],
    })
    retention_files = sorted(ROOT.glob("retention_*.json"))
    retention = {path.stem.removeprefix("retention_"): json.loads(path.read_text()) for path in retention_files}
    write("general_language_retention.json", {
        "evaluations": retention,
        "eligibleCandidates": [],
        "diagnosticCandidate": f"{selected_arm}_seed{selected_seed}_steps400" if retention else None,
        "historicalGateStatus": "No synthetic candidate met the frozen transfer rule. Matching R3 language measurements are diagnostic and do not replace historical Gate H/I.",
    })
    gates = json.loads(Path("Experiments/Phase29AR2/acceptance_matrix.json").read_text())["gates"]
    root_pass = test_pass("root_test.log")
    control_pass = test_pass("control_test.log")
    for row in gates:
        if row["gate"] == "B": row["evidence"] = "R3 integrity before/after: all 306 prior entries (including 294 verified before R2) and five references preserved"
        if row["gate"] == "E": row["evidence"] += "; R3 dynamic episode comparison in static_dynamic_comparison.json did not qualify a real-data candidate"
        if row["gate"] == "M":
            row["status"] = "PASS" if root_pass and control_pass else "FAIL"
            row["evidence"] = f"R3 root tests pass={root_pass}; PFControlPlane pass={control_pass}"
    write("acceptance_matrix.json", {"criteriaChanged": False, "officialPhase29Started": False,
                                     "gates": gates,
                                     "r3Diagnostics": {"independentResetStrictPassV2": reset["safeForV2Training"],
                                                       "independentResetStrictPassV3": reset["safeForV3Training"],
                                                       "crossLengthFusedStrictPass": reset["strictCrossLengthFusedComparisonPass"],
                                                       "datasetPartitionRulesPass": dataset["partitionRulesPass"]}})
    blockers = [row["gate"] for row in gates if row["status"] != "PASS"]
    write("final_gate_summary.json", {
        "verdict": "BLOCKED" if blockers else "PASS", "officialPhase29Started": False,
        "blockingGates": blockers, "historicalDigestPreserved": integrity["baselineComparison"]["allPreserved"],
        "r3CheckpointCount": integrity["hashedCheckpointCount"] - integrity["baselineComparison"]["baselineEntryCount"],
        "selectedDiagnosticArm": selected_arm, "selectedDiagnosticSeed": selected_seed,
        "iidBothCorrect": short_hits, "iidPairs": short_total,
        "selectedFullTrainingBothCorrect": full_training[selected_arm]["bothCorrectPairs"],
        "selectedFullTrainingPairCount": full_training[selected_arm]["pairCount"],
        "eligibleFor1000": eligible, "realDataReadinessScreenRun": False,
        "resetIndependentStrictPass": reset["safeForV2Training"] and reset["safeForV3Training"],
        "resetCrossLengthFusedStrictPass": reset["strictCrossLengthFusedComparisonPass"],
        "rootTestsPassed": root_pass, "controlTestsPassed": control_pass,
        "lockedTestEvaluated": False,
        "scope": "R3 synthetic development cannot open historical Phase 29 gates",
    })


if __name__ == "__main__":
    main()
