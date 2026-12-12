import Foundation
import CryptoKit

struct Entry: Codable {
    let path: String
    let historical: Bool
    let bytes: Int64
    let expectedSHA256: String
    let actualSHA256: String
    let matches: Bool
}

func baselineComparison(base: URL, entries: [Entry], priorPath: String) -> [String: Any] {
    let baselineURL = base.appendingPathComponent(priorPath)
    guard let data = try? Data(contentsOf: baselineURL),
          let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let prior = root["entries"] as? [[String: Any]] else {
        return ["performed": false, "reason": "baseline integrity report unreadable"]
    }
    let current = Dictionary(uniqueKeysWithValues: entries.map { ($0.path, $0) })
    let changed = prior.compactMap { row -> String? in
        guard let path = row["path"] as? String,
              let digest = row["actualSHA256"] as? String,
              let entry = current[path], entry.actualSHA256 == digest else {
            return row["path"] as? String ?? "unknown"
        }
        return nil
    }
    let referencesURL = base.appendingPathComponent("Experiments/Phase29/integrity_after.json")
    var referenceChanges: [String] = []
    if let data = try? Data(contentsOf: referencesURL),
       let report = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
       let refs = report["references"] as? [[String: Any]] {
        for ref in refs {
            guard let path = ref["path"] as? String else { continue }
            let optimizerFile = FileManager.default.fileExists(atPath:
                base.appendingPathComponent(path).appendingPathComponent("optimizer_fp32.bin").path)
                ? "optimizer_fp32.bin" : "optimizer_state.bin"
            let metadataFile = FileManager.default.fileExists(atPath:
                base.appendingPathComponent(path).appendingPathComponent("research_metadata.json").path)
                ? "research_metadata.json" : "metadata.json"
            for (file, field) in [("weights.bin", "actualWeightsSHA256"),
                                  (metadataFile, "metadataSHA256"),
                                  ("shapes.json", "shapesSHA256"),
                                  (optimizerFile, "optimizerSHA256"),
                                  ("recurrent_state.bin", "recurrentSHA256")] {
                guard let expected = ref[field] as? String else { continue }
                let url = base.appendingPathComponent(path).appendingPathComponent(file)
                let actual = try? digest(url).1
                if actual != expected { referenceChanges.append("\(path)/\(file)") }
            }
        }
    } else { referenceChanges.append("Experiments/Phase29/integrity_after.json unreadable") }
    return ["performed": true, "baselineEntryCount": prior.count,
            "changedBaselineEntries": changed, "changedReferenceFiles": referenceChanges,
            "allPreserved": changed.isEmpty && referenceChanges.isEmpty]
}

func digest(_ url: URL) throws -> (Int64, String) {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = CryptoKit.SHA256()
    var size: Int64 = 0
    while let data = try handle.read(upToCount: 1_048_576), !data.isEmpty {
        size += Int64(data.count)
        hasher.update(data: data)
    }
    return (size, hasher.finalize().map { String(format: "%02x", $0) }.joined())
}

let fm = FileManager.default
let base = URL(fileURLWithPath: fm.currentDirectoryPath)
let after = CommandLine.arguments.dropFirst().contains("--after")
let output = base.appendingPathComponent(after
    ? "Experiments/Phase29AR4/integrity_after.json"
    : "Experiments/Phase29AR4/integrity_before.json")
var entries: [Entry] = []
var incomplete: [String] = []
for rootName in ["Checkpoints", "Storage/Checkpoints", "backups"] {
    let root = base.appendingPathComponent(rootName)
    guard let enumerator = fm.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey],
                                        options: []) else { continue }
    var scannedDirectories = Set<String>()
    for case let url as URL in enumerator where
        url.lastPathComponent == "metadata.json" || url.lastPathComponent == "research_metadata.json" {
        let relative = String(url.deletingLastPathComponent().path.dropFirst(base.path.count + 1))
        if !scannedDirectories.insert(relative).inserted { continue }
        guard let data = try? Data(contentsOf: url),
              let meta = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let expected = meta["weightsSHA256"] as? String,
              expected.count == 64,
              fm.fileExists(atPath: url.deletingLastPathComponent().appendingPathComponent("weights.bin").path) else {
            incomplete.append(relative)
            continue
        }
        let weights = url.deletingLastPathComponent().appendingPathComponent("weights.bin")
        let (bytes, actual) = try digest(weights)
        let historical = !relative.hasPrefix("Checkpoints/phase29_research/") &&
            !relative.hasPrefix("Checkpoints/phase29ar1_research/") &&
            !relative.hasPrefix("Checkpoints/phase29ar2_research/") &&
            !relative.hasPrefix("Checkpoints/phase29ar3_research/") &&
            !relative.hasPrefix("Checkpoints/phase29ar4_research/")
        entries.append(Entry(path: relative, historical: historical, bytes: bytes,
                             expectedSHA256: expected, actualSHA256: actual,
                             matches: expected.lowercased() == actual.lowercased()))
        if entries.count % 25 == 0 { fputs("hashed \(entries.count) checkpoints\n", stderr) }
    }
}
entries.sort { $0.path < $1.path }
incomplete.sort()
let priorPath = after ? "Experiments/Phase29AR4/integrity_before.json" :
    "Experiments/Phase29AR3/integrity_after.json"
let comparison = baselineComparison(base: base, entries: entries, priorPath: priorPath)
let entryRows: [[String: Any]] = entries.map { e in
    ["path": e.path, "historical": e.historical, "bytes": e.bytes,
     "expectedSHA256": e.expectedSHA256, "actualSHA256": e.actualSHA256,
     "matches": e.matches]
}
let report: [String: Any] = [
    "schemaVersion": 1, "referenceCommit": "e7ea2769bc723fffb0905fda3026a1aac3c51ba8",
    "algorithm": "streaming SHA-256, 1 MiB chunks", "entries": entryRows,
    "priorInventory": priorPath,
    "hashedCheckpointCount": entries.count,
    "historicalHashedCount": entries.filter(\.historical).count,
    "allHashedMatch": entries.allSatisfy(\.matches),
    "incompleteMetadataCount": incomplete.count,
    "incompleteMetadataDirectories": incomplete,
    "historicalReferenceFiles": "Compare Experiments/Phase29/integrity_after.json before/after diagnostics",
    "baselineComparison": comparison
]
let encoded = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
try encoded.write(to: output, options: .atomic)
print("hashed \(entries.count), historical \(entries.filter(\.historical).count), mismatches \(entries.filter { !$0.matches }.count), incomplete \(incomplete.count)")
