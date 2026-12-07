import Foundation
import CryptoKit

let fm = FileManager.default
let root = URL(fileURLWithPath: fm.currentDirectoryPath)
let output = root.appendingPathComponent("Experiments/Phase28AR1/integrity_\(CommandLine.arguments.dropFirst().first ?? "before").json")
let completed = root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207/latest")
let source = root.appendingPathComponent("Checkpoints/phase26_production_10m/latest")
let backup = root.deletingLastPathComponent().appendingPathComponent("PFRealTime_Backups/2026-12-07_pre_fp32_adamw")

func digest(_ url: URL) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var hasher = SHA256()
    while true {
        let chunk = try handle.read(upToCount: 4 * 1024 * 1024) ?? Data()
        if chunk.isEmpty { break }
        hasher.update(data: chunk)
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}
func json(_ url: URL) throws -> [String: Any] {
    guard let object = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] else {
        throw NSError(domain: "Phase28Integrity", code: 1)
    }
    return object
}
let metadata = try json(completed.appendingPathComponent("metadata.json"))
let manifest = try json(root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207/run_manifest.json"))
let backupManifest = try json(backup.appendingPathComponent("snapshot_manifest.json"))
let expectedWeight = metadata["weightsSHA256"] as? String ?? ""
let weightHash = try digest(completed.appendingPathComponent("weights.bin"))
let optimizerHash = try digest(completed.appendingPathComponent("optimizer_fp32.bin"))
let expectedOptimizer = "3e8f010b112955ca2f907e5070fba3fe1590aa33d1ec27344142ebb753da4518"
var sourceFailures: [String] = []
for (name, expected) in (manifest["sourceHashes"] as? [String: String] ?? [:]) {
    if try digest(source.appendingPathComponent(name)) != expected { sourceFailures.append(name) }
}
var backupFailures: [String] = []
let files = backupManifest["files"] as? [String: [String: Any]] ?? [:]
for (name, info) in files {
    let url = backup.appendingPathComponent(name)
    guard fm.fileExists(atPath: url.path),
          let expectedSize = info["size"] as? Int,
          let actualSize = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
          actualSize == expectedSize,
          let expectedHash = info["sha256"] as? String,
          (try? digest(url)) == expectedHash else { backupFailures.append(name); continue }
}
let passed = weightHash == expectedWeight && optimizerHash == expectedOptimizer &&
    sourceFailures.isEmpty && backupFailures.isEmpty && files.count == 2018
let result: [String: Any] = [
    "passed": passed,
    "architecture": metadata["architecture"] ?? "unknown",
    "parameterCount": metadata["parameterCount"] ?? -1,
    "globalStep": metadata["globalStep"] ?? -1,
    "weightSHA256": weightHash,
    "expectedWeightSHA256": expectedWeight,
    "optimizerSHA256": optimizerHash,
    "expectedOptimizerSHA256": expectedOptimizer,
    "sourceHashFailures": sourceFailures.sorted(),
    "backupFileCount": files.count,
    "backupHashFailures": backupFailures.sorted(),
]
let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
try data.write(to: output, options: .atomic)
print("Phase 28A-R1 integrity \(passed ? "PASS" : "FAIL"); backup files \(files.count), failures \(backupFailures.count)")
if !passed { exit(1) }
