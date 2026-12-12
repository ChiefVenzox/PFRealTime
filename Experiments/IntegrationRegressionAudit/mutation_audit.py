"""Copy-only verifier mutation and rejection probes; never touches source checkpoints."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PFCONTROL = ROOT / "Integrations/PFControlPlane/.build/release/pfcontrol"
SOURCES = {
    "v3": HERE / "checkpoint_copies/source_v3",
    "r4": ROOT / "Checkpoints/phase29ar4_research/standalone_memory_seed291401_steps2000/latest",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inventory(folder):
    return {p.name: sha(p) for p in folder.iterdir() if p.is_file()}


def run_case(label, source, file_name=None, mutation=None):
    target = HERE / "checkpoint_copies/mutation" / label
    if not target.exists():
        shutil.copytree(SOURCES[source], target)
        for path in target.iterdir():
            if path.is_file(): path.chmod(0o644)
        if file_name:
            path = target / file_name
            if mutation == "flip":
                with path.open("r+b") as stream:
                    current = stream.read(1)
                    stream.seek(0)
                    stream.write(bytes([current[0] ^ 1]))
            elif mutation == "truncate":
                with path.open("r+b") as stream: stream.truncate(path.stat().st_size - 1)
            elif mutation == "remove":
                path.unlink()
    before = inventory(target)
    result = subprocess.run([str(PFCONTROL), "verify-checkpoint", str(target)],
                            cwd=ROOT, capture_output=True, text=True)
    after = inventory(target)
    return {"case": label, "sourceClass": source, "mutatedFile": file_name,
            "mutation": mutation, "verifierExit": result.returncode,
            "verifierAccepted": result.returncode == 0,
            "verifierOutput": (result.stdout + result.stderr).strip()[-800:],
            "fileDigestsBeforeVerification": before,
            "fileDigestsAfterVerification": after,
            "verificationMutatedAnyFile": before != after}


def main():
    specs = [("v3_valid", "v3", None, None),
             ("v3_weight_flip", "v3", "weights.bin", "flip"),
             ("v3_weight_truncate", "v3", "weights.bin", "truncate"),
             ("v3_optimizer_flip", "v3", "optimizer_state.bin", "flip"),
             ("v3_recurrent_flip", "v3", "recurrent_state.bin", "flip"),
             ("v3_optimizer_missing", "v3", "optimizer_state.bin", "remove"),
             ("r4_optimizer_flip", "r4", "optimizer_state.bin", "flip")]
    cases = [run_case(*spec) for spec in specs]
    valid_ok = cases[0]["verifierAccepted"]
    for row in cases[1:]:
        print(row["case"], "accepted" if row["verifierAccepted"] else "rejected")
    result = {"validAccepted": valid_ok,
              "noVerificationMutation": all(not row["verificationMutatedAnyFile"] for row in cases),
              "allWeightCorruptionsRejected": all(not row["verifierAccepted"] for row in cases
                                                  if row["case"] in ("v3_weight_flip", "v3_weight_truncate")),
              "cases": cases,
              "interpretation": "Legacy V3 schema-28 checkpoints lack a versioned manifest, so optional optimizer/recurrent bytes are existence-checked but not hashed; R4 schema-29 manifests cover these files."}
    (HERE / "checkpoint_mutation_audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not valid_ok or not result["noVerificationMutation"] or not result["allWeightCorruptionsRejected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
