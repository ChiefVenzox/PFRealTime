"""Streaming audit of immutable R1/R2 research evidence and reports; no model execution."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("Experiments/Phase29AR4")
SOURCES = [Path("Experiments/Phase29AR1"), Path("Experiments/Phase29AR2"), Path("Experiments/Phase29AR3")]
SOURCES += [Path("Docs") / lang for lang in ("en", "tr")]


def files():
    for directory in SOURCES:
        for path in sorted(directory.rglob("*")):
            if not path.is_file():
                continue
            if directory.name in ("en", "tr") and not any(f"PHASE_29A_R{i}" in path.name for i in (1, 2, 3)):
                continue
            yield path


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    after = "--after" in sys.argv
    inventory = {str(path): {"bytes": path.stat().st_size, "sha256": digest(path)} for path in files()}
    comparison = {"performed": after, "allPreserved": True, "changed": []}
    if after:
        before = json.loads((ROOT / "artifact_integrity_before.json").read_text())["entries"]
        changed = [path for path, entry in before.items() if inventory.get(path) != entry]
        comparison = {"performed": True, "allPreserved": not changed,
                      "beforeCount": len(before), "changed": changed}
    output = ROOT / ("artifact_integrity_after.json" if after else "artifact_integrity_before.json")
    output.write_text(json.dumps({"entries": inventory, "entryCount": len(inventory),
                                  "comparison": comparison}, indent=2, sort_keys=True) + "\n")
    print("research artifacts", len(inventory), "changed", len(comparison["changed"]))
    if comparison["changed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
