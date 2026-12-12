"""Freeze byte-level training tapes; this script performs no neural training."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SEEDS = (290501, 290502, 290503)
# 256 is ByteEncoder.padTokenId; isDocumentStart=true resets neural state.
# Preserve the already frozen tape bytes and do not relabel this as DOC_RESET (258).
START_PAD = 256
LENGTH = 64
STEPS = 100


def sample_bytes(rng, corpus):
    start = rng.randrange(len(corpus) - 63)
    return list(corpus[start:start + 63]), f"corpus:{start}"


def qa_bytes(record):
    # Both QA arms use the same 32/31-byte question/answer format and 63 masked targets.
    q = record["question"].encode("utf-8")[:29]
    a = record["answer"].encode("utf-8")[:29]
    raw = (b"Q:" + q.ljust(29, b" ") + b" A:" + a.ljust(29, b" "))[:63]
    assert len(raw) == 63
    return list(raw)


def main():
    corpus_paths = sorted((ROOT / "Datasets/corpus_phase26/train").glob("*.utf8"))
    corpus = b"".join(path.read_bytes() for path in corpus_paths[:2])
    repo = [r for r in json.loads((ROOT / "Datasets/repository_qa/qa_records_phase28.json").read_text())
            if r["partition"] == "train" and r["language"] == "en"]
    nonrepo = [r for r in json.loads((ROOT / "Datasets/knowledge_phase28/qa_records_phase28.json").read_text())
               if r["partition"] == "train" and r["language"] == "en"]
    source = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in corpus_paths[:2] + [ROOT / "Datasets/repository_qa/qa_records_phase28.json",
                                               ROOT / "Datasets/knowledge_phase28/qa_records_phase28.json"]}
    manifest = {"seeds": SEEDS, "steps": STEPS, "tokenLength": LENGTH, "batchSize": 1,
                "mask": "token 0 excluded, 63 following bytes supervised",
                "sourceSHA256": source, "tapes": {}}
    folder = HERE / "tapes"
    folder.mkdir(exist_ok=True)
    for seed in SEEDS:
        rng = random.Random(seed)
        general = []
        for step in range(STEPS):
            values, identifier = sample_bytes(rng, corpus)
            general.append({"id": f"{seed}:general:{step}:{identifier}",
                            "tokens": [START_PAD] + values, "mask": [0] + [1] * 63})
        for condition in ("general", "repositoryQA", "nonRepositoryQA"):
            rows = []
            for step in range(STEPS):
                if condition == "general" or step % 2 == 0:
                    rows.append(general[step])
                else:
                    pool = repo if condition == "repositoryQA" else nonrepo
                    record = pool[(seed + step * 13) % len(pool)]
                    rows.append({"id": f"{seed}:{condition}:{step}:{record['id']}",
                                 "tokens": [START_PAD] + qa_bytes(record),
                                 "mask": [0] + [1] * 63})
            blob = json.dumps({"seed": seed, "condition": condition, "rows": rows},
                              separators=(",", ":")).encode() + b"\n"
            path = folder / f"{condition}_{seed}.json"
            path.write_bytes(blob)
            manifest["tapes"][path.name] = {"sha256": hashlib.sha256(blob).hexdigest(),
                                             "rows": len(rows), "supervisedBytes": 63 * len(rows),
                                             "exampleIDs": [r["id"] for r in rows]}
    (HERE / "tape_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("frozen", len(manifest["tapes"]), "tapes", "source bytes", len(corpus))


if __name__ == "__main__":
    main()
