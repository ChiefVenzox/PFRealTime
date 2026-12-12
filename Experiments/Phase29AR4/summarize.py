"""Assemble completed R4 native Swift measurements. No neural training or locked-test evaluation."""

import json
import random
from pathlib import Path

ROOT = Path("Experiments/Phase29AR4")
MODES = ("memory", "recurrent")
BUDGETS = (100, 400, 1000, 2000)


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")


def compact(result):
    return {key: value for key, value in result.items() if key != "rows"}


def cluster_interval(result, seed, count):
    rows = result["rows"]
    groups = {}
    for row in rows:
        index = int(row["pairID"].rsplit("-", 1)[-1])
        slot = (index // 2 + (index % 2) * (count // 2) + seed % count) % count
        groups.setdefault(slot, [0, 0])
        groups[slot][0] += int(row["bothCorrect"])
        groups[slot][1] += 1
    values = list(groups.values())
    rng = random.Random(291401)
    boot = []
    for _ in range(5000):
        sample = [values[rng.randrange(len(values))] for _ in values]
        boot.append(sum(item[0] for item in sample) / sum(item[1] for item in sample))
    boot.sort()
    return {"groups": len(values), "lower": boot[125], "upper": boot[4874],
            "groupDefinition": "target entity, both counterfactual variants kept together"}


def pass_log(name):
    text = (ROOT / name).read_text()
    return "Test Suite 'All tests' passed" in text and "Test Suite 'All tests' failed" not in text and "error:" not in text


def main():
    prior = read("integrity_before.json")
    integrity = read("integrity_after.json")
    assert prior["hashedCheckpointCount"] == 324
    assert integrity["allHashedMatch"] and integrity["baselineComparison"]["allPreserved"]
    assert integrity["baselineComparison"]["baselineEntryCount"] == 324
    artifacts = read("artifact_integrity_after.json")
    assert artifacts["comparison"]["allPreserved"]
    assert read("dataset_audit.json")["allPairAndReferenceChecksPass"]
    assert read("operator_correctness.json")["pass"]
    assert read("gradient_validation.json")["pass"]
    assert read("reset_numerical_audit.json")["passForStandalone"]
    assert read("architecture_initial_equivalence.json")["pass"]
    accounting = read("parameter_accounting.json")
    wrapper = read("architecture_initial_equivalence.json")
    accounting.update({
        "standaloneTrainableParameters": accounting["newTrainableParameters"],
        "residualScaleParameters": 264,
        "integratedNewTrainableParameters": wrapper["bindingNewParameters"],
        "integratedV2TotalParameters": 10_130_329 + wrapper["bindingNewParameters"],
        "integratedV3TheoreticalTotalParameters": 10_130_713 + wrapper["bindingNewParameters"],
        "v3OnePercentLimit": 101_307,
        "integratedAdamMomentBytesFP32": wrapper["bindingNewParameters"] * 8,
        "integratedComputeCost": "not measured: frozen-backbone integration not eligible",
        "parameterMatchedRecurrentResidual": wrapper["conventionalRecurrentAdapterNewParameters"],
    })
    write("parameter_accounting.json", accounting)

    training = {(mode, budget): read(f"training_{mode}_seed291401_steps{budget}.json")
                for mode in MODES for budget in BUDGETS}
    costs = []
    for budget in BUDGETS:
        a, b = training[("memory", budget)], training[("recurrent", budget)]
        assert a["mainAnswerTargets"] == b["mainAnswerTargets"]
        assert a["forwardTokenPositions"] == b["forwardTokenPositions"]
        for mode in MODES:
            run = training[(mode, budget)]
            assert run["completedSteps"] == budget and not run["nonfinite"]
            costs.append({key: run.get(key) for key in [
                "mode", "seed", "requestedSteps", "completedSteps", "parameterCount",
                "mainAnswerTargets", "forwardTokenPositions", "uniqueSemanticTasks",
                "trainingSeconds", "wallSecondsIncludingEvaluation", "optimizerStateBytes",
                "generalLanguageReplayTargets", "memory", "recoveredAfterManifestFailure"]} | {
                "trainingPeakRSSBytes": (run.get("memory") or {}).get("peakRSSBytes"),
                "uniqueExactPromptVariants": 2 * budget,
                "exactVariantProof": "16-bit pair tag uses odd 9973 multiplier; unique for the first 2000 indices",
                "updatesPerSecond": budget / run["trainingSeconds"],
                "forwardTokenPositionsPerSecond": run["forwardTokenPositions"] / run["trainingSeconds"]})
    evaluations = {mode: read(f"evaluation_{mode}_seed291401_steps2000.json")["categories"] for mode in MODES}
    write("training_cost.json", {"runs": costs, "matchedByBudget": True,
                                 "memoryModeExtraCompute": "Delta Metal forward and custom VJP; recurrent control has the same 39626 trainable tensors but no matrix recurrence",
                                 "resourceSnapshot": read("resource_snapshot.json"),
                                 "inferencePairsPerSecondAt2000ByCategory": {
                                     mode: {category: result["pairCount"] / result["evaluationSeconds"]
                                            for category, result in evaluations[mode].items()
                                            if isinstance(result, dict) and "pairCount" in result
                                            and "evaluationSeconds" in result}
                                     for mode in MODES},
                                 "original100StepMemoryPeak": "unavailable after manifest recovery; not imputed"})
    categories = ("train", "iid", "composition", "unseen", "template", "selective")
    summary = {}
    for mode in MODES:
        summary[mode] = {}
        for category in categories:
            result = evaluations[mode][category]
            source_seed = 291401 if category == "train" else {
                "iid": 291501, "composition": 291502, "unseen": 291503,
                "template": 291504, "selective": 291505}[category]
            row = compact(result)
            row["entityClusterBootstrap95"] = cluster_interval(result, source_seed, 4 if category == "unseen" else 8)
            row["pairsPerSecond"] = result["pairCount"] / result["evaluationSeconds"]
            row["english"] = evaluations[mode][f"{category}_en"]
            row["turkish"] = evaluations[mode][f"{category}_tr"]
            summary[mode][category] = row
    natural_files = {mode: ROOT / f"natural_transfer_{mode}_seed291401_steps2000.json" for mode in MODES}
    natural = None
    if all(path.exists() for path in natural_files.values()):
        audit = read("natural_template_audit.json")
        assert audit["pass"]
        natural = {mode: compact(read(path.name)["evaluation"]) for mode, path in natural_files.items()}
        write("natural_language_transfer.json", {
            "status": "supplemental_post_training_no_selection", "datasetAudit": audit,
            "results": natural, "notPartOfFrozenSelection": True,
            "rawEvidence": [path.name for path in natural_files.values()]})
    write("standalone_binding_results.json", {
        "seed": 291401, "steps": 2000, "selectedLevel": 1,
        "results": summary,
        "screenTrajectory": {mode: {str(budget): {
            key: compact(training[(mode, budget)]["evaluations"][key])
            for key in ("train", "iid", "composition")}
            for budget in BUDGETS} for mode in MODES},
        "matchedRecurrentControl": True, "replicationSeedsNotRun": [291402, 291403],
        "replicationReason": "At 400 steps, composition was 0/32, below frozen 30% replication threshold",
        "levelAdvance": False, "integrationEligible": False,
        "supplementalNaturalFormulations": natural,
        "lockedTestEvaluated": False,
        "rawEvidence": [f"evaluation_{mode}_seed291401_steps2000.json" for mode in MODES]})

    memory, recurrent = evaluations["memory"], evaluations["recurrent"]
    discordance = {}
    for category in categories:
        left, right = memory[category]["rows"], recurrent[category]["rows"]
        assert [r["pairID"] for r in left] == [r["pairID"] for r in right]
        discordance[category] = {
            "memoryOnlyCorrect": sum(a["bothCorrect"] and not b["bothCorrect"] for a,b in zip(left,right)),
            "recurrentOnlyCorrect": sum(b["bothCorrect"] and not a["bothCorrect"] for a,b in zip(left,right))}
    write("architecture_comparison.json", {
        "stage": "standalone matched control completed; integrated architecture comparison not eligible",
        "structuralIntegratedWrapper": read("architecture_initial_equivalence.json"),
        "standalonePairwiseDiscordance": discordance,
        "armA": {"status": "frozen_source_reference", "testBPB": 2.06127},
        "armB": {"status": "not_run_integrated", "control": "39626-parameter recurrent pathway; 39890 including zero-initialized residual scale"},
        "armC": {"status": "not_run_integrated", "reason": "Separate V3 checkpoint lineage; standalone transfer gate failed"},
        "armD": {"status": "not_run_integrated", "reason": "Standalone held-out combination and selective-update criteria failed"},
        "claimOfSuperiorityOverMatchedAdapter": False,
        "lockedTestEvaluated": False})

    address = {mode: read(f"address_audit_{mode}_seed291401_steps2000.json") for mode in MODES}
    write("learned_addressing.json", {
        "results": address,
        "memoryCollisionObservation": "Same-address dot minus unrelated-entity dot is small; high absolute unrelated alignment indicates interference risk",
        "learnedEventObservation": "Write gate remains active on ordinary bytes and at questions; sparse event boundaries were not learned",
        "oracleKeysUsedByNeuralInference": False,
        "interpretationLimit": "Geometry is a diagnostic; transfer and causal generation decide capability"})
    write("selective_overwrite.json", {
        "oracleMathematicalControl": read("operator_correctness.json"),
        "learnedMemory": summary["memory"]["selective"],
        "matchedRecurrent": summary["recurrent"]["selective"],
        "unrelatedFactPreservationDemonstratedByLearnedModel": False})
    write("causal_ablation.json", read("causal_ablation_memory_seed291401_steps2000.json") | {
        "iidNormalBothCorrect": 200,
        "memoryNecessaryForLearnedIIDSolution": True,
        "memorySufficientForCompositionalTransfer": False,
        "integratedAblationStatus": "not_run; standalone transfer gate failed"})

    prior_language = json.loads(Path("Experiments/Phase29AR3/retention_baseline.json").read_text())
    write("language_retention.json", {
        "reference": {key: compact(value) for key,value in prior_language["metrics"].items()},
        "matchingV2SourceTestBPB": prior_language["metrics"]["test_all"]["bpb"],
        "targetCombinedTestBPB": 2.10,
        "frozenBackboneInitialEquality": read("architecture_initial_equivalence.json")["initialCombinedMinusBaseLogitL2"] == 0,
        "trainedCombinedOutputStatus": "not_run; standalone transfer gate failed",
        "englishTurkishCombinedNLL": None,
        "generalLanguagePreservationEstablishedAfterBindingTraining": False,
        "caveat": "A frozen source and zero initial residual do not establish retention after a trainable residual is fitted"})

    controls = read("positive_negative_controls.json")
    controls["oracleMathematicalControlPass"] = read("operator_correctness.json")["pass"]
    controls["neuralRecurrentControlResults"] = {category: compact(recurrent[category]) for category in categories}
    write("positive_negative_controls.json", controls)

    gates = json.loads(Path("Experiments/Phase29AR3/acceptance_matrix.json").read_text())["gates"]
    root_first_ok = pass_log("root_test.log")
    root_final_ok = pass_log("root_test_final.log")
    root_ok = root_first_ok and root_final_ok
    control_ok = pass_log("control_test.log")
    retest_text = (ROOT / "depth_equivalence_retest_1.log").read_text()
    retest_ok = ("testFunctionPreservingDepthExpansionEquivalence]' passed" in retest_text
                 and "error:" not in retest_text)
    write("test_variability.json", {
        "initialFullRootSwiftTestPassed": root_first_ok,
        "finalFullRootSwiftTestPassed": root_final_ok,
        "targetedExistingDepthTestRetestPassed": retest_ok,
        "failedFullRunObservedMaxLogitDifference": 0.00020861626,
        "unchangedTestStrictTolerance": 0.0001,
        "assessment": "Existing unseeded depth-expansion test is nonrepeatable across these runs; root test gate is conservatively failed. No historical threshold or test was changed.",
        "logs": ["root_test.log", "root_test_final.log", "depth_equivalence_retest_1.log"]})
    for gate in gates:
        if gate["gate"] == "B":
            gate["evidence"] = "R4 before/after: all 324 prior weight digests and five historical references preserved; 8 isolated R4 checkpoints verified"
        if gate["gate"] == "E":
            gate["evidence"] += "; R4 synthetic standalone transfer failed, so no historical real-data screen was started"
        if gate["gate"] == "M":
            gate["status"] = "PASS" if root_ok and control_ok else "FAIL"
            gate["evidence"] = (f"R4 root swift test initial pass={root_first_ok}, final pass={root_final_ok}; "
                                f"existing unseeded depth-equivalence targeted retest pass={retest_ok}; "
                                f"PFControlPlane swift test pass={control_ok}")
    write("acceptance_matrix.json", {"officialPhase29Started": False,
                                     "historicalCriteriaChanged": False,
                                     "gates": gates,
                                     "r4Research": {"standaloneIID": 200,
                                                    "standaloneComposition": 0,
                                                    "standaloneSelective": 0,
                                                    "integratedArchitectureEligible": False,
                                                    "strictOriginalV3CrossLengthResolved": False}})
    blockers = [row["gate"] for row in gates if row["status"] != "PASS"]
    write("final_gate_summary.json", {
        "verdict": "BLOCKED" if blockers else "PASS",
        "officialPhase29Started": False, "blockingHistoricalGates": blockers,
        "priorCheckpointDigestsPreserved": integrity["baselineComparison"]["allPreserved"],
        "priorCheckpointCount": 324,
        "newIsolatedCheckpointCount": integrity["hashedCheckpointCount"] - 324,
        "standaloneMemoryIIDBothCorrect": 200, "standaloneMemoryIIDPairs": 200,
        "standaloneMemoryCompositionBothCorrect": 0,
        "standaloneMemorySelectiveBothCorrect": 0,
        "parameterMatchedRecurrentIIDBothCorrect": 200,
        "integratedComparisonRun": False, "trainedCombinedLanguageBPBMeasured": False,
        "swiftStateLiveTrainingLifecycleUsed": False,
        "originalV3StrictCrossLengthResetResolved": False,
        "newModuleIndependentResetPass": read("reset_numerical_audit.json")["passForStandalone"],
        "rootTestsPassed": root_ok, "rootInitialTestsPassed": root_first_ok,
        "rootFinalTestsPassed": root_final_ok, "targetedDepthRetestPassed": retest_ok,
        "controlTestsPassed": control_ok,
        "lockedTestEvaluated": False,
        "reason": "Held-out composition and selective update 0/200; no standalone transfer, so integration was not eligible"})


if __name__ == "__main__":
    main()
