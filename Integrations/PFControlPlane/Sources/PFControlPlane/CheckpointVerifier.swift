import Foundation
import SwiftCryptEngine

public struct CheckpointReport: Codable, Sendable {
    public let architecture: String
    public let step: Int
    public let weightsBytes: Int
    public let weightsSHA256: String
    public let hasOptimizerState: Bool
    public let hasRecurrentState: Bool
    public let manifestVersion: Int?
    public let verifiedFiles: [String]
}

public struct CheckpointIntegrityManifest: Codable, Sendable {
    public struct FileRecord: Codable, Sendable {
        public let name: String
        public let bytes: Int64
        public let sha256: String
    }
    public let schemaVersion: Int
    public let architecture: String
    public let step: Int
    public let files: [FileRecord]
}

public enum CheckpointVerificationError: Error, CustomStringConvertible {
    case invalidMetadata
    case missingFile(String)
    case checksumMismatch
    case invalidManifest
    case sizeMismatch(String)
    case fileChecksumMismatch(String)
    case architectureMismatch(String)

    public var description: String {
        switch self {
        case .invalidMetadata: "invalid or incomplete checkpoint metadata"
        case .missingFile(let name): "missing checkpoint file: \(name)"
        case .checksumMismatch: "weights SHA-256 does not match checkpoint metadata"
        case .invalidManifest: "invalid checkpoint integrity manifest"
        case .sizeMismatch(let name): "checkpoint file size mismatch: \(name)"
        case .fileChecksumMismatch(let name): "checkpoint SHA-256 mismatch: \(name)"
        case .architectureMismatch(let architecture): "unexpected checkpoint architecture: \(architecture)"
        }
    }
}

/// Independent post-write check at the checkpoint boundary. A digest detects corruption, not authorship.
public enum CheckpointVerifier {
    public static let manifestName = "integrity_manifest_v1.json"
    private static let optionalFiles = ["optimizer_state.bin", "optimizer_8bit.bin", "optimizer_fp32.bin",
                                        "recurrent_state.bin", "scheduler_state.json", "dataset_manifest.json",
                                        "experiment_config.json"]

    public static func hashFile(_ url: URL) throws -> (bytes: Int64, sha256: String) {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256.Incremental()
        var count: Int64 = 0
        while true {
            let chunk = try handle.read(upToCount: 1_048_576) ?? Data()
            if chunk.isEmpty { break }
            count += Int64(chunk.count)
            hasher.update(chunk)
        }
        return (count, hasher.finalizeHex())
    }

    public static func verify(at directory: URL, expectedArchitecture: String? = nil) throws -> CheckpointReport {
        try verifyImpl(at: directory, expectedArchitecture: expectedArchitecture, allowMissingManifest: false)
    }

    private static func verifyImpl(at directory: URL, expectedArchitecture: String?,
                                   allowMissingManifest: Bool) throws -> CheckpointReport {
        let metadataURL = directory.appendingPathComponent("metadata.json")
        let weightsURL = directory.appendingPathComponent("weights.bin")
        let shapesURL = directory.appendingPathComponent("shapes.json")
        let fm = FileManager.default
        for url in [metadataURL, weightsURL, shapesURL] where !fm.fileExists(atPath: url.path) {
            throw CheckpointVerificationError.missingFile(url.lastPathComponent)
        }
        let metadataData = try Data(contentsOf: metadataURL)
        guard let metadata = try JSONSerialization.jsonObject(with: metadataData) as? [String: Any],
              let architecture = metadata["architecture"] as? String,
              let expected = metadata["weightsSHA256"] as? String,
              expected.count == 64,
              expected.allSatisfy({ $0.isHexDigit }),
              let step = (metadata["globalStep"] ?? metadata["step"]) as? Int, step >= 0,
              let shapes = try JSONSerialization.jsonObject(with: Data(contentsOf: shapesURL)) as? [String: [Int]],
              shapes.values.allSatisfy({ !$0.isEmpty && $0.allSatisfy { $0 > 0 } }) else {
            throw CheckpointVerificationError.invalidMetadata
        }
        if let expectedArchitecture, architecture != expectedArchitecture {
            throw CheckpointVerificationError.architectureMismatch(architecture)
        }
        let weightHash = try hashFile(weightsURL)
        let byteCount = Int(weightHash.bytes)
        guard byteCount > 0 else { throw CheckpointVerificationError.invalidMetadata }
        let hasOptimizer = (metadata["hasOptimizerState"] as? Bool ?? false) ||
            (metadata["hasCompleteOptimizerState"] as? Bool ?? false)
        let hasRecurrent = (metadata["hasRecurrentState"] as? Bool ?? false) ||
            (metadata["hasCompleteRecurrentState"] as? Bool ?? false)
        let hasScheduler = (metadata["hasSchedulerState"] as? Bool ?? false) ||
            (metadata["hasCompleteSchedulerState"] as? Bool ?? false)
        let requiresResearchInputs = (metadata["schemaVersion"] as? Int ?? 0) >= 29
        if requiresResearchInputs {
            for name in ["dataset_manifest.json", "experiment_config.json"] where
                !fm.fileExists(atPath: directory.appendingPathComponent(name).path) {
                throw CheckpointVerificationError.missingFile(name)
            }
        }
        let optimizerFormat = (metadata["optimizerFormat"] as? String) ?? (metadata["optimizerType"] as? String) ?? ""
        let optimizerName = optimizerFormat == "metal-8bit" ? "optimizer_8bit.bin" :
            optimizerFormat == "fp32-capped20" ? "optimizer_fp32.bin" : "optimizer_state.bin"
        if hasOptimizer && !fm.fileExists(atPath: directory.appendingPathComponent(optimizerName).path) {
            throw CheckpointVerificationError.missingFile(optimizerName)
        }
        if hasRecurrent && !fm.fileExists(atPath: directory.appendingPathComponent("recurrent_state.bin").path) {
            throw CheckpointVerificationError.missingFile("recurrent_state.bin")
        }
        if hasScheduler &&
            !fm.fileExists(atPath: directory.appendingPathComponent("scheduler_state.json").path) {
            throw CheckpointVerificationError.missingFile("scheduler_state.json")
        }
        let digest = weightHash.sha256
        guard digest.lowercased() == expected.lowercased() else {
            throw CheckpointVerificationError.checksumMismatch
        }
        var verifiedFiles = ["weights.bin"]
        var manifestVersion: Int? = nil
        let manifestURL = directory.appendingPathComponent(manifestName)
        if fm.fileExists(atPath: manifestURL.path) {
            let manifest = try JSONDecoder().decode(CheckpointIntegrityManifest.self, from: Data(contentsOf: manifestURL))
            let names = manifest.files.map(\.name)
            let claimedFiles = [hasOptimizer ? optimizerName : nil,
                                hasRecurrent ? "recurrent_state.bin" : nil,
                                hasScheduler ? "scheduler_state.json" : nil,
                                requiresResearchInputs ? "dataset_manifest.json" : nil,
                                requiresResearchInputs ? "experiment_config.json" : nil].compactMap { $0 }
            guard manifest.schemaVersion == 1, manifest.architecture == architecture, manifest.step == step,
                  Set(names).count == names.count,
                  Set(["metadata.json", "shapes.json", "weights.bin"] + claimedFiles).isSubset(of: Set(names)) else {
                throw CheckpointVerificationError.invalidManifest
            }
            for record in manifest.files {
                guard !record.name.contains("/"), record.name != manifestName,
                      record.sha256.count == 64, record.sha256.allSatisfy({ $0.isHexDigit }), record.bytes >= 0 else {
                    throw CheckpointVerificationError.invalidManifest
                }
                let url = directory.appendingPathComponent(record.name)
                guard fm.fileExists(atPath: url.path) else { throw CheckpointVerificationError.missingFile(record.name) }
                let actual = try hashFile(url)
                guard actual.bytes == record.bytes else { throw CheckpointVerificationError.sizeMismatch(record.name) }
                guard actual.sha256 == record.sha256 else { throw CheckpointVerificationError.fileChecksumMismatch(record.name) }
                verifiedFiles.append(record.name)
            }
            manifestVersion = manifest.schemaVersion
        } else if !allowMissingManifest && ((metadata["requiresIntegrityManifest"] as? Bool == true) ||
                   (metadata["schemaVersion"] as? Int ?? 0) >= 29) {
            throw CheckpointVerificationError.missingFile(manifestName)
        }
        return CheckpointReport(
            architecture: architecture, step: step, weightsBytes: byteCount,
            weightsSHA256: digest, hasOptimizerState: hasOptimizer, hasRecurrentState: hasRecurrent,
            manifestVersion: manifestVersion, verifiedFiles: Array(Set(verifiedFiles)).sorted()
        )
    }

    /// Creates a versioned sidecar after checking the historical weight digest.
    @discardableResult
    public static func createManifest(at directory: URL) throws -> CheckpointIntegrityManifest {
        let report = try verifyImpl(at: directory, expectedArchitecture: nil, allowMissingManifest: true)
        let fm = FileManager.default
        let names = ["metadata.json", "shapes.json", "weights.bin"] + optionalFiles.filter {
            fm.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
        let files = try names.map { name -> CheckpointIntegrityManifest.FileRecord in
            let hash = try hashFile(directory.appendingPathComponent(name))
            return .init(name: name, bytes: hash.bytes, sha256: hash.sha256)
        }
        let manifest = CheckpointIntegrityManifest(schemaVersion: 1, architecture: report.architecture,
                                                    step: report.step, files: files)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: directory.appendingPathComponent(manifestName), options: .atomic)
        return manifest
    }
}
