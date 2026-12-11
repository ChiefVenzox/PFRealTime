import Foundation
import CryptoKit

let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let afterMode = CommandLine.arguments.contains("--after")
let output = root.appendingPathComponent("Experiments/Phase29")
let fm = FileManager.default

func sha256(_ url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hash = CryptoKit.SHA256()
    while true {
        let data = try handle.read(upToCount: 1_048_576) ?? Data()
        if data.isEmpty { break }
        hash.update(data: data)
    }
    return hash.finalize().map { String(format: "%02x", $0) }.joined()
}

func write(_ value: [String: Any], _ name: String) throws {
    let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: output.appendingPathComponent(name), options: .atomic)
}

let roots = ["Checkpoints", "Storage/Checkpoints", "backups"]
var directoryCounts: [[String: Any]] = []
var checkpointRecords: [[String: Any]] = []
for path in roots {
    let base = root.appendingPathComponent(path)
    guard let enumerator = fm.enumerator(at: base, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey], options: [.skipsHiddenFiles]) else { continue }
    var files = 0, metadataFiles = 0, weightsFiles = 0, bytes: Int64 = 0
    for case let url as URL in enumerator {
        guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
        files += 1
        bytes += Int64((try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        if url.lastPathComponent == "weights.bin" { weightsFiles += 1 }
        if url.lastPathComponent == "metadata.json" || url.lastPathComponent == "research_metadata.json" {
            metadataFiles += 1
            let data = try? Data(contentsOf: url)
            let meta = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
            let relative = String(url.path.dropFirst(root.path.count + 1))
            checkpointRecords.append([
                "path": relative, "architecture": meta["architecture"] ?? NSNull(),
                "step": meta["globalStep"] ?? meta["sourceGlobalStep"] ?? NSNull(),
                "researchArm": meta["arm"] ?? NSNull(),
                "expectedWeightsSHA256": meta["weightsSHA256"] ?? NSNull(),
                "weightsPresent": fm.fileExists(atPath: url.deletingLastPathComponent().appendingPathComponent("weights.bin").path)
            ])
        }
    }
    directoryCounts.append(["root": path, "regularFiles": files, "bytes": bytes,
                            "metadataFiles": metadataFiles, "weightsFiles": weightsFiles])
}
let references = [
    "Checkpoints/phase26_fp32_completion_20261207/latest",
    "Checkpoints/phase28_production_delta_10m/latest",
    "Checkpoints/repository_qa_experiment/best_combined_validation",
    "Checkpoints/repository_qa_experiment/latest",
    "Checkpoints/phase28ar1_semantic_research/masked/latest"
]
var integrity: [[String: Any]] = []
for path in references {
    let dir = root.appendingPathComponent(path)
    let metaURL = dir.appendingPathComponent(fm.fileExists(atPath: dir.appendingPathComponent("metadata.json").path) ? "metadata.json" : "research_metadata.json")
    let meta = (try JSONSerialization.jsonObject(with: Data(contentsOf: metaURL)) as? [String: Any]) ?? [:]
    let actual = try sha256(dir.appendingPathComponent("weights.bin"))
    let expected = meta["weightsSHA256"] as? String ?? ""
    let optimizerName = fm.fileExists(atPath: dir.appendingPathComponent("optimizer_state.bin").path) ? "optimizer_state.bin" : "optimizer_fp32.bin"
    var row: [String: Any] = ["path": path, "expectedWeightsSHA256": expected,
                              "actualWeightsSHA256": actual, "weightsMatch": actual == expected,
                              "metadataSHA256": try sha256(metaURL),
                              "shapesSHA256": try sha256(dir.appendingPathComponent("shapes.json"))]
    if fm.fileExists(atPath: dir.appendingPathComponent(optimizerName).path) {
        row["optimizerSHA256"] = try sha256(dir.appendingPathComponent(optimizerName))
    }
    if fm.fileExists(atPath: dir.appendingPathComponent("recurrent_state.bin").path) {
        row["recurrentSHA256"] = try sha256(dir.appendingPathComponent("recurrent_state.bin"))
    }
    integrity.append(row)
}

let qaURL = root.appendingPathComponent("Datasets/repository_qa/qa_records_phase28.json")
let records = try JSONSerialization.jsonObject(with: Data(contentsOf: qaURL)) as? [[String: Any]] ?? []
var eligible: [String: [String: Int]] = [:]
for record in records {
    guard let language = record["language"] as? String,
          let question = record["question"] as? String,
          let answer = record["answer"] as? String,
          let partition = record["partition"] as? String else { continue }
    // DOC_RESET + SYSTEM_CONTEXT + "LANG=EN|TR\n" + USER_TURN + question + newline + ASSISTANT_TURN + answer + EOS.
    let frameLength = 1 + 1 + 8 + 1 + question.trimmingCharacters(in: .whitespacesAndNewlines).utf8.count + 1 + 1 +
        answer.trimmingCharacters(in: .whitespacesAndNewlines).utf8.count + 1
    let key = "\(partition):\(language)"
    var bucket = eligible[key] ?? ["total": 0, "fits257": 0, "tooLong": 0]
    bucket["total", default: 0] += 1
    bucket[frameLength <= 257 ? "fits257" : "tooLong", default: 0] += 1
    eligible[key] = bucket
}

if !afterMode {
    try write(["referenceCommit": "f92271593cc48ac6697dea2ded6254d9a15d11be",
               "checkpointRoots": directoryCounts, "checkpoints": checkpointRecords.sorted { ($0["path"] as? String ?? "") < ($1["path"] as? String ?? "") },
               "repositoryQA": ["records": records.count, "frameLengthAtChunk256": eligible]], "baseline_inventory.json")
    try write(["schemaVersion": 1, "hashAlgorithm": "SHA-256", "references": integrity,
               "allReferenceWeightsMatch": integrity.allSatisfy { ($0["weightsMatch"] as? Bool) == true }], "integrity_before.json")
} else {
    let before = try JSONSerialization.jsonObject(with: Data(contentsOf: output.appendingPathComponent("integrity_before.json"))) as! [String: Any]
    let oldRows = before["references"] as! [[String: Any]]
    let digestKeys = ["actualWeightsSHA256", "metadataSHA256", "shapesSHA256", "optimizerSHA256", "recurrentSHA256"]
    let unchanged = integrity.count == oldRows.count && zip(integrity, oldRows).allSatisfy { new, old in
        new["path"] as? String == old["path"] as? String && digestKeys.allSatisfy {
            new[$0] as? String == old[$0] as? String
        }
    }
    try write(["schemaVersion": 1, "hashAlgorithm": "SHA-256", "references": integrity,
               "allReferenceWeightsMatch": integrity.allSatisfy { ($0["weightsMatch"] as? Bool) == true },
               "allReferenceFilesUnchanged": unchanged], "integrity_after.json")
}
print("Inventory: \(checkpointRecords.count) metadata files; \(records.count) QA records; \(integrity.count) reference hashes checked")
print("QA eligibility at 256-byte chunk: \(eligible)")
