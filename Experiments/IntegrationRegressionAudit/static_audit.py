"""Compare downloaded source archives without invoking Git."""

import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SNAP = Path("/tmp/pfr_integration_snapshots")
PHASES = ("pre", "qa", "integration", "p29a", "current")
SOURCES = {key: SNAP / key for key in PHASES[:-1]} | {"current": ROOT}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def files(base, prefix):
    path = base / prefix
    return {str(f.relative_to(base)): sha(f) for f in path.rglob("*.swift") if f.is_file()} if path.exists() else {}


def changed(left, right, prefix):
    a, b = files(SOURCES[left], prefix), files(SOURCES[right], prefix)
    return [{"path": path, "leftSHA256": a.get(path), "rightSHA256": b.get(path)}
            for path in sorted(a.keys() | b.keys()) if a.get(path) != b.get(path)]


def excerpt(left, right, relative, maximum=100):
    a = SOURCES[left] / relative
    b = SOURCES[right] / relative
    if not a.is_file() or not b.is_file():
        return ["file added or removed"]
    return list(difflib.unified_diff(a.read_text().splitlines(), b.read_text().splitlines(),
                                     fromfile=left, tofile=right, lineterm=""))[:maximum]


def main():
    stages = {}
    for a, b in zip(PHASES, PHASES[1:]):
        stages[f"{a}_to_{b}"] = {
            "rootSources": changed(a, b, "Sources"),
            "controlPlane": changed(a, b, "Integrations/PFControlPlane/Sources"),
            "vendor": changed(a, b, "Integrations/PFControlPlane/Vendor"),
            "rootPackageChanged": sha(SOURCES[a] / "Package.swift") != sha(SOURCES[b] / "Package.swift"),
            "controlPackageChanged": sha(SOURCES[a] / "Integrations/PFControlPlane/Package.swift") !=
                                     sha(SOURCES[b] / "Integrations/PFControlPlane/Package.swift"),
        }
    (HERE / "source_changes.json").write_text(json.dumps(stages, indent=2, sort_keys=True) + "\n")
    graph = {
        "rootPackage": {"neuralTargets": ["PFByteEngine", "PFNeural", "PFTraining", "PFRuntime", "PFGrowth"],
                        "external": {"mlx-swift": "0.31.6"},
                        "directSwiftStateOrCryptDependency": False},
        "controlPackage": {"path": "Integrations/PFControlPlane",
                           "external": {"SwiftState": "54de81b6d75037e333958fca98a508298bc9c37b",
                                        "SwiftCryptEngine": "vendored source snapshot"},
                           "targets": {"PFControlPlane": ["SwiftState", "SwiftCryptEngine"],
                                       "PFControlCLI": ["PFControlPlane"]}},
        "processEdges": ["pfcontrol run -> pfcli subprocess", "pfcontrol verify-checkpoint -> CheckpointVerifier",
                         "pfcontrol write-manifest -> CheckpointVerifier"],
        "researchTargetAdditionExcludedFromOriginalGraph": True,
    }
    (HERE / "dependency_graph.json").write_text(json.dumps(graph, indent=2, sort_keys=True) + "\n")
    roles = {name: {"forward": False, "backward": False, "gradients": False,
                    "optimizerUpdate": False, "parameterMutation": False,
                    "recurrentMutation": False, "rng": False, "sampling": False,
                    "datasetSelection": False}
             for name in ("SwiftState", "SwiftCryptEngine", "PFControlPlane")}
    roles["PFControlPlane"].update({"processLifecycle": True, "checkpointVerification": True,
                                     "canAffectTimingAndInterruption": True})
    roles["SwiftState"].update({"processLifecycle": True, "canAffectTimingAndInterruption": True})
    roles["SwiftCryptEngine"].update({"checkpointVerification": True, "canAffectTimingAndInterruption": True})
    audit = {"dependencies": roles,
             "rootNeuralImportScan": {name: [] for name in roles},
             "integrationCommitDirectNeuralSourceEdit":
                 "V3 loadCheckpointBundle now checks metadata architecture and weight SHA-256 before assigning parameters; forward and gradient paths are byte-identical to repository-QA commit",
             "repoQAChangesTrainingDataSelection": True,
             "possibleIndirectPaths": ["wrapper process timing", "signal forwarding", "checkpoint rejection/selection",
                                       "dataset mixture when repository QA is enabled"],
             "sourceDiffEvidence": "source_changes.json"}
    for name in roles:
        for path in (ROOT / "Sources").rglob("*.swift"):
            if f"import {name}" in path.read_text():
                audit["rootNeuralImportScan"][name].append(str(path.relative_to(ROOT)))
    (HERE / "neural_execution_dependency_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    report = ["# Source-change audit (read-only archive comparison)", "",
              "The four source archives were downloaded from the specified commit URLs and compared with `difflib`; no Git command or branch operation was used. Archive hashes are in `historical_snapshots/` and `reproducibility.md`. These archives contain source, not matching binary checkpoints for every historical commit.", ""]
    for pair, row in stages.items():
        report += [f"## {pair}", "", f"Root Swift source files changed: {len(row['rootSources'])}; control-plane Swift files changed: {len(row['controlPlane'])}; vendored Swift files changed: {len(row['vendor'])}.", ""]
        for item in row["rootSources"] + row["controlPlane"] + row["vendor"]:
            report.append(f"- `{item['path']}`")
        report.append("")
    report += ["## Causal inspection", "",
               "Pre → repository QA added only CLI/data-selection and QA evaluation paths in three root source files. It did not modify V3 forward, backward, optimizer or checkpoint loading.", "",
               "Repository QA → integration changed V3 `loadCheckpointBundle` to require metadata architecture and a matching weights SHA-256 *before* parameter assignment. The forward/backward code is unchanged. The integration commit added PFControlPlane as a separate package with process/lifecycle and checkpoint verification.", "",
               "Integration → current root `Sources` are byte-identical (apart from a non-source `.DS_Store`). Later local PFControlPlane changes added streaming verification and versioned manifests. No root neural source depends on SwiftState or SwiftCryptEngine. This static result does not rule out indirect effects through load rejection, process timing, signal handling or changed repository-QA training distribution.", "",
               "The pre-integration V3 loader accepted valid weight plists without checking metadata SHA or architecture; the integration guard narrowed acceptance. Both versions still iterate the plist and silently skip absent or shape-mismatched tensors after an otherwise valid aggregate digest. The separate `CheckpointManager` generic loader also skips missing tensor files. These paths need copy-only behavioral tests; source reading alone does not establish an observed regression.", ""]
    (HERE / "source_change_audit.md").write_text("\n".join(report) + "\n")
    print({key: (len(value["rootSources"]), len(value["controlPlane"])) for key,value in stages.items()})


if __name__ == "__main__":
    main()
