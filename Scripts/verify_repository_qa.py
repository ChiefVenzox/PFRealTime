#!/usr/bin/env python3
"""Check the published repository-QA artifact without downloading upstream repos."""

import hashlib
import json
from collections import Counter
from pathlib import Path


root = Path(__file__).resolve().parent.parent / "Datasets" / "repository_qa"
index_bytes = (root / "qa_records_phase28.json").read_bytes()
manifest = json.loads((root / "manifest.json").read_text())
records = json.loads(index_bytes)
sources = {source["repository"].split("/")[-1]: source for source in manifest["sources"]}
evidence = json.loads((root.parent.parent / "Evidence" / "public" / "REPOSITORY_QA_LEARNING_PILOT.json").read_text())

assert hashlib.sha256(index_bytes).hexdigest() == manifest["indexSHA256"]
assert len(records) == manifest["totalQARecords"]
assert dict(Counter(record["partition"] for record in records)) == manifest["partitionCounts"]
assert dict(Counter(record["sourceID"] for record in records)) == {
    name: source["qaRecords"] for name, source in sources.items()
}
assert len({record["id"] for record in records}) == len(records)

train_entities = set()
held_out_entities = set()
for record in records:
    source = sources[record["sourceID"]]
    assert record["license"] == source["license"] == "MIT"
    assert record["sourceURL"].startswith(
        f"https://github.com/{source['repository']}/blob/{source['commit']}/Sources/"
    )
    question = record["question"]
    answer = record["answer"]
    assert record["questionUTF8Bytes"] == len(question.encode())
    assert record["answerUTF8Bytes"] == len(answer.encode())
    canonical = f"en|{question}|{answer}"
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    assert record["sha256"] == digest and record["id"] == digest[:20]
    entity = (record["sourceID"], record["entityKey"])
    (train_entities if record["partition"] == "train" else held_out_entities).add(entity)

assert train_entities.isdisjoint(held_out_entities)
assert evidence["dataset"]["sha256"] == manifest["indexSHA256"]
assert evidence["dataset"]["records"] == len(records)
print(f"Repository QA verified: {len(records)} records; split {manifest['partitionCounts']}")
