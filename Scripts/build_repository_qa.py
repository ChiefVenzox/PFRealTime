#!/usr/bin/env python3
"""Build source-linked Phase 28 QA records from clean, MIT-licensed Swift repos."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


DECLARATION = re.compile(r"^public\s+(?:(?:final|indirect)\s+)?(?:struct|enum|class|actor|protocol)\s+([A-Za-z_]\w*)")
METHOD = re.compile(r"^    public\s+(?:(?:static|class)\s+)?func\s+([A-Za-z_]\w*)")


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def first_sentence(lines: list[str]) -> str:
    for line in lines:
        text = line.removeprefix("///").strip()
        if not text or text.startswith(("-", "#", "```", "###")):
            continue
        text = re.sub(r"[`*]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            continue
        # Keep a complete first sentence, within a single 256-byte training row.
        sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
        if 12 <= len(sentence.encode()) <= 145 and not sentence.endswith(":"):
            return sentence
    return ""


def records_for_repo(name: str, repo: Path) -> tuple[list[dict], dict]:
    repo = repo.resolve()
    if not (repo / ".git").exists() or git(repo, "status", "--porcelain"):
        raise ValueError(f"{name}: expected a clean Git checkout")
    origin = git(repo, "remote", "get-url", "origin")
    if not origin.rstrip("/").removesuffix(".git").endswith(f"github.com/ChiefVenzox/{name}"):
        raise ValueError(f"{name}: unexpected origin {origin}")
    license_text = (repo / "LICENSE").read_text()
    if "Permission is hereby granted" not in license_text:
        raise ValueError(f"{name}: MIT license text not found")

    commit = git(repo, "rev-parse", "HEAD")
    paths = [p for p in git(repo, "ls-files", "Sources").splitlines() if p.endswith(".swift")]
    records = []
    seen_entities = set()
    for path in sorted(paths):
        lines = (repo / path).read_text(encoding="utf-8").splitlines()
        docs = []
        current_type = ""
        for line_no, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("///"):
                docs.append(stripped)
                continue
            type_match = DECLARATION.match(line)
            method_match = METHOD.match(line) if current_type else None
            if type_match:
                current_type = type_match.group(1)
            if (type_match or method_match) and docs:
                symbol = type_match.group(1) if type_match else f"{current_type}.{method_match.group(1)}"
                if symbol in seen_entities:
                    docs = []
                    continue
                answer = first_sentence(docs)
                if answer:
                    question = f"According to {name} source, what does {symbol} do?"
                    canonical = f"en|{question}|{answer}"
                    digest = hashlib.sha256(canonical.encode()).digest()
                    sha = digest.hex()
                    bucket = int.from_bytes(hashlib.sha256(f"{name}:{symbol}".encode()).digest()[:8], "big") % 10
                    partition = "train" if bucket < 7 else "validation" if bucket < 9 else "test"
                    source_url = f"https://github.com/ChiefVenzox/{name}/blob/{commit}/{path}#L{line_no}"
                    payload = f"{question}\t{answer}\n".encode()
                    records.append({
                        "id": sha[:20], "sourceID": name, "sourceURL": source_url,
                        "entityKey": symbol, "relationKey": "source_documentation",
                        "domain": "programming", "language": "en",
                        "dataCategory": "3_deterministically_derived_factual_qa",
                        "isDerivedData": True, "license": "MIT",
                        "attribution": f"{name} contributors; MIT License; {source_url}",
                        "partition": partition, "question": question, "answer": answer,
                        "questionUTF8Bytes": len(question.encode()),
                        "answerUTF8Bytes": len(answer.encode()),
                        "totalUTF8Bytes": len(payload), "sha256": sha,
                        "minHash64": int.from_bytes(digest[:8], "big"),
                        "shardFile": "", "byteOffset": 0, "byteLength": 0,
                    })
                    seen_entities.add(symbol)
            docs = []
    if not records:
        raise ValueError(f"{name}: no documented public Swift types found")
    return records, {"repository": f"ChiefVenzox/{name}", "commit": commit, "license": "MIT", "sourceFiles": len(paths), "qaRecords": len(records)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--output", type=Path, default=Path("Datasets/repository_qa"))
    args = parser.parse_args()
    all_records = []
    sources = []
    for spec in args.repo:
        name, separator, path = spec.partition("=")
        if not separator or not name or not path:
            parser.error("--repo must be NAME=PATH")
        records, source = records_for_repo(name, Path(path))
        all_records.extend(records)
        sources.append(source)
    if len({r["id"] for r in all_records}) != len(all_records):
        raise ValueError("duplicate QA records")
    counts = {part: sum(r["partition"] == part for r in all_records) for part in ("train", "validation", "test")}
    if not counts["train"] or not counts["validation"]:
        raise ValueError("both train and validation partitions are required")
    args.output.mkdir(parents=True, exist_ok=True)
    index_path = args.output / "qa_records_phase28.json"
    index_path.write_text(json.dumps(all_records, ensure_ascii=False, indent=2) + "\n")
    manifest = {"datasetVersion": "repository_qa_v1", "sources": sources, "partitionCounts": counts,
                "totalQARecords": len(all_records), "indexSHA256": hashlib.sha256(index_path.read_bytes()).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(all_records)} source-linked QA records: {counts}")


if __name__ == "__main__":
    main()
