"""Read-only inventory of the 332 pre-audit checkpoints and R1–R4 evidence files."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
REFERENCE = ROOT / "Experiments/Phase29AR4/integrity_after.json"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "before"
    assert phase in ("before", "after")
    prior = json.loads(REFERENCE.read_text())
    assert prior["hashedCheckpointCount"] == 332 and prior["allHashedMatch"]
    entries = []
    for row in prior["entries"]:
        target = ROOT / row["path"] / "weights.bin"
        actual = digest(target) if target.is_file() else None
        entries.append({"path": row["path"], "expectedSHA256": row["actualSHA256"],
                        "actualSHA256": actual, "matches": actual == row["actualSHA256"]})
    if phase == "before":
        evidence = {}
        for sub in ("Phase29AR1", "Phase29AR2", "Phase29AR3", "Phase29AR4"):
            for path in sorted((ROOT / "Experiments" / sub).rglob("*")):
                if path.is_file():
                    evidence[str(path.relative_to(ROOT))] = digest(path)
        for lang in ("en", "tr"):
            for path in sorted((ROOT / "Docs" / lang).glob("PHASE_29A_R*.md")):
                evidence[str(path.relative_to(ROOT))] = digest(path)
        comparison = {"performed": False, "changed": []}
    else:
        baseline = json.loads((OUT / "integrity_before.json").read_text())
        evidence = baseline["evidenceSHA256"]
        changed = [name for name, expected in evidence.items()
                   if not (ROOT / name).is_file() or digest(ROOT / name) != expected]
        comparison = {"performed": True, "changed": changed,
                      "allPreserved": not changed, "baselineCount": len(evidence)}
    result = {"checkpointCount": len(entries), "allCheckpointDigestsMatch": all(e["matches"] for e in entries),
              "checkpointEntries": entries, "evidenceSHA256": evidence,
              "evidenceComparison": comparison,
              "reference": str(REFERENCE.relative_to(ROOT))}
    (OUT / f"integrity_{phase}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"{phase}: {len(entries)} checkpoints; mismatches {sum(not e['matches'] for e in entries)}; "
          f"prior evidence changed {len(comparison['changed'])}")
    if not result["allCheckpointDigestsMatch"] or comparison["changed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
