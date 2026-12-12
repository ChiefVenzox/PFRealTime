"""Deterministic report assembly from completed Swift experiment outputs.

This script only reads JSON and logs. All model execution and training is Swift/MLX.
"""

import json
from pathlib import Path


ROOT = Path("Experiments/Phase29AR1")


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def counts(report):
    summaries = report["summary"]
    return {
        "pairs": sum(row["pairCount"] for row in summaries),
        "bothCorrect": sum(row["bothCorrectPairs"] for row in summaries),
        "identicalOutput": sum(row["identicalOutputPairs"] for row in summaries),
        "firstDistinctBothCorrect": sum(row["firstDistinctBothCorrect"] for row in summaries),
        "summedPairBothCorrect": sum(row["summedPairBothCorrect"] for row in summaries),
        "meanPairBothCorrect": sum(row["meanPairBothCorrect"] for row in summaries),
        "basicCorrect": sum(row["basicCorrect"] for row in summaries),
        "basicTotal": sum(row["basicTotal"] for row in summaries),
        "language": summaries,
    }


def main():
    baseline = read("answer_discrimination_baseline.json")
    arms = {arm: read(f"answer_discrimination_{arm}.json") for arm in "ABCD"}
    training = {arm: read(f"training_{arm}.json") for arm in "ABCD"}
    retention = read("general_language_retention_baseline.json")
    integrity = read("integrity_after.json")
    historical = json.loads(Path("Experiments/Phase29/acceptance_matrix.json").read_text())
    root_log = (ROOT / "root_test.log").read_text()
    control_log = (ROOT / "control_test.log").read_text()
    root_pass = ("Test Suite 'All tests' passed" in root_log and
                 "Test Suite 'All tests' failed" not in root_log and "error:" not in root_log)
    control_pass = ("Test Suite 'All tests' passed" in control_log and
                    "Test Suite 'All tests' failed" not in control_log and "error:" not in control_log)
    comparison = integrity["baselineComparison"]
    assert integrity["allHashedMatch"] and comparison["allPreserved"]
    assert all(training[a]["steps"] == 100 for a in "ABCD")

    discrimination = {
        "definition": "Case-folded, punctuation-trimmed exact free answer; no oracle prefix. Pair score sums log probabilities through newline termination.",
        "baseline": counts(baseline),
        "arms": {arm: counts(arms[arm]) for arm in "ABCD"},
        "developmentExpansionThreshold": {"absoluteBothCorrectPairs": 2, "denominator": 20},
        "eligibleFor400Steps": [arm for arm in "ABCD" if training[arm]["expansionEligible"]],
        "rawFiles": ["answer_discrimination_baseline.json"] + [f"answer_discrimination_{a}.json" for a in "ABCD"],
    }
    write("answer_discrimination.json", discrimination)

    cost_fields = ["steps", "seed", "trainingSeconds", "peakRSSBytes", "mainAnswerTargets",
                   "decisionTargets", "positivePairTargetsReused", "negativeContextTargets",
                   "generalReplayTargets", "uniqueMainSupervisedPositions", "cumulativeMainSupervisedPositions",
                   "forwardSequenceCallsPerStep", "totalForwardSequenceCalls", "backwardGraphCount",
                   "interrupted", "nonfinite"]
    write("training_cost.json", {
        "arms": {a: {key: training[a][key] for key in cost_fields} for a in "ABCD"},
        "costInterpretation": "Equal optimizer steps and main answer schedule; auxiliary/negative forward graphs differ. Wall time excludes post-training evaluation and checkpoint serialization.",
        "replayPolicy": "Zero in every arm; no unmatched general-language training.",
    })
    retention["arms"] = {a: training[a]["retentionSample"] for a in "ABCD"}
    retention["deltaBPBFromV2Baseline"] = {
        a: retention["arms"][a]["bpb"] - retention["baseline"]["bpb"] for a in "ABCD"
    }
    retention["historicalGateH"] = "Unverified by this 4096-byte diagnostic; original historical criterion retained."
    retention["historicalGateI"] = "FAIL: prior matched evaluation found V3 NLL regression +0.1101 > +0.05. Current V2/V3 cross-lineage sample does not replace it."
    write("general_language_retention.json", retention)

    gates = historical["gates"]
    for row in gates:
        if row["gate"] == "B":
            row["evidence"] = "baseline_integrity.json and integrity_after.json: all baseline checkpoint hashes and five reference bundles unchanged"
        elif row["gate"] == "E":
            row["evidence"] += "; R1 development both-correct A/B/C/D = " + "/".join(str(discrimination["arms"][a]["bothCorrect"]) for a in "ABCD") + " out of 20"
        elif row["gate"] == "J":
            row["evidence"] += "; R1 seen recall/paraphrase/source-prompt exact = 0/8, 0/8, 0/2"
        elif row["gate"] == "M":
            row["status"] = "PASS" if root_pass and control_pass else "FAIL"
            row["evidence"] = f"R1 root complete test suite pass={root_pass}; PFControlPlane complete test suite pass={control_pass}"
    write("acceptance_matrix.json", {
        "criteriaChanged": False, "officialPhase29Started": False, "gates": gates,
        "additionalR1Diagnostics": {
            "capacityComplete": read("minimal_capacity.json")["complete"],
            "gradientFiniteDifferencePass": read("gradient_flow.json")["allFiniteDifferencesPass"],
            "sourceLeakageAuditedBeforeNewEvaluation": True,
            "researchArmExpansionEligible": discrimination["eligibleFor400Steps"],
        },
    })
    blocking = [row["gate"] for row in gates if row["status"] != "PASS"]
    write("final_gate_summary.json", {
        "verdict": "BLOCKED" if blocking else "PASS",
        "officialPhase29Started": False,
        "blockingGates": blocking,
        "bestDevelopmentBothCorrect": max(discrimination["arms"][a]["bothCorrect"] for a in "ABCD"),
        "newArmsExpandedTo400Steps": False,
        "allHistoricalCheckpointWeightsMatch": integrity["allHashedMatch"],
        "baselineAndReferenceFilesPreserved": comparison["allPreserved"],
        "rootTestsPassed": root_pass, "controlTestsPassed": control_pass,
        "interpretation": "Context state can survive in V3, but causal readout and autonomous answer selection remain unproven; no 10-point development improvement.",
    })


if __name__ == "__main__":
    main()
