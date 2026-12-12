import Foundation
import CryptoKit

let output = URL(fileURLWithPath: "Experiments/IntegrationRegressionAudit/sha256_equivalence.json")
let fileNames = [
    "Checkpoints/phase28_production_delta_10m/latest/weights.bin",
    "Checkpoints/phase28_production_delta_10m/latest/optimizer_state.bin",
    "Checkpoints/phase28_production_delta_10m/latest/recurrent_state.bin",
    "Checkpoints/phase29ar4_research/standalone_memory_seed291401_steps2000/latest/dataset_manifest.json",
    "Checkpoints/phase29ar4_research/standalone_memory_seed291401_steps2000/latest/experiment_config.json",
]

func hex(_ bytes: some Sequence<UInt8>) -> String {
    bytes.map { String(format: "%02x", $0) }.joined()
}

func streamed(_ url: URL, chunkSize: Int) throws -> String {
    let handle = try FileHandle(forReadingFrom: url)
    defer { try? handle.close() }
    var digest = SHA256.Incremental()
    while true {
        let chunk = try handle.read(upToCount: chunkSize) ?? Data()
        if chunk.isEmpty { break }
        digest.update(chunk)
    }
    return digest.finalizeHex()
}

func systemSHA(_ url: URL) throws -> String {
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/shasum")
    task.arguments = ["-a", "256", url.path]
    let pipe = Pipe()
    task.standardOutput = pipe
    try task.run()
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    task.waitUntilExit()
    guard task.terminationStatus == 0,
          let value = String(data: data, encoding: .utf8)?.split(separator: " ").first else {
        throw NSError(domain: "SHA audit", code: 1)
    }
    return String(value)
}

var cases: [[String: Any]] = []
var pass = true
let boundarySizes = [0, 1, 2, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, 1_048_577]
for size in boundarySizes {
    let bytes = Data((0..<size).map { UInt8(truncatingIfNeeded: ($0 &* 131) ^ ($0 >> 3)) })
    let crypto = hex(CryptoKit.SHA256.hash(data: bytes))
    let oneShot = SHA256.hashHex(data: bytes)
    var chunks: [String: String] = [:]
    for chunkSize in [1, 7, 55, 56, 63, 64, 65, 127, 4_096] {
        var hasher = SHA256.Incremental()
        var start = 0
        while start < bytes.count {
            let end = min(bytes.count, start + chunkSize)
            hasher.update(bytes.subdata(in: start..<end))
            start = end
        }
        chunks[String(chunkSize)] = hasher.finalizeHex()
    }
    let match = oneShot == crypto && chunks.values.allSatisfy { $0 == crypto }
    pass = pass && match
    cases.append(["kind": "boundary", "bytes": size, "cryptoKit": crypto,
                  "swiftCryptOneShot": oneShot, "streaming": chunks, "pass": match])
}
for name in fileNames {
    let url = URL(fileURLWithPath: name)
    let data = try Data(contentsOf: url)
    let start = Date()
    let crypto = hex(CryptoKit.SHA256.hash(data: data))
    let oneShot = SHA256.hashHex(data: data)
    var chunks: [String: String] = [:]
    for chunkSize in [4_096, 1_048_576, 1_048_583] {
        chunks[String(chunkSize)] = try streamed(url, chunkSize: chunkSize)
    }
    let system = try systemSHA(url)
    let match = oneShot == crypto && system == crypto && chunks.values.allSatisfy { $0 == crypto }
    pass = pass && match
    cases.append(["kind": "checkpointFile", "path": name, "bytes": data.count,
                  "cryptoKit": crypto, "swiftCryptOneShot": oneShot,
                  "shasum": system, "streaming": chunks, "seconds": Date().timeIntervalSince(start),
                  "pass": match])
    print("SHA \(name) \(match ? "PASS" : "FAIL")")
    fflush(stdout)
}
let result: [String: Any] = ["pass": pass, "cases": cases,
                              "implementations": ["Apple CryptoKit", "vendored SwiftCryptEngine one-shot",
                                                  "vendored SwiftCryptEngine Incremental", "macOS shasum"]]
try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
    .write(to: output, options: .atomic)
guard pass else { exit(1) }
