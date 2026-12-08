import Foundation
import SwiftCryptEngine

public struct CheckpointReport: Codable, Sendable {
    public let architecture: String
    public let step: Int
    public let weightsBytes: Int
    public let weightsSHA256: String
    public let hasOptimizerState: Bool
    public let hasRecurrentState: Bool
}

public enum CheckpointVerificationError: Error, CustomStringConvertible {
    case invalidMetadata
    case missingFile(String)
    case oversizedWeights(Int)
    case checksumMismatch

    public var description: String {
        switch self {
        case .invalidMetadata: "invalid or incomplete checkpoint metadata"
        case .missingFile(let name): "missing checkpoint file: \(name)"
        case .oversizedWeights(let size): "weights file exceeds 512 MiB verifier limit (\(size) bytes)"
        case .checksumMismatch: "weights SHA-256 does not match checkpoint metadata"
        }
    }
}

/// Independent post-write check at the checkpoint boundary. A digest detects corruption, not authorship.
public enum CheckpointVerifier {
    public static func verify(at directory: URL) throws -> CheckpointReport {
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
              let step = (metadata["globalStep"] ?? metadata["step"]) as? Int else {
            throw CheckpointVerificationError.invalidMetadata
        }
        let attributes = try fm.attributesOfItem(atPath: weightsURL.path)
        let byteCount = (attributes[.size] as? NSNumber)?.intValue ?? 0
        guard byteCount > 0 else { throw CheckpointVerificationError.invalidMetadata }
        guard byteCount <= 512 * 1_048_576 else { throw CheckpointVerificationError.oversizedWeights(byteCount) }
        let hasOptimizer = metadata["hasOptimizerState"] as? Bool ?? false
        let hasRecurrent = metadata["hasRecurrentState"] as? Bool ?? false
        if hasOptimizer && !fm.fileExists(atPath: directory.appendingPathComponent("optimizer_state.bin").path) {
            throw CheckpointVerificationError.missingFile("optimizer_state.bin")
        }
        if hasRecurrent && !fm.fileExists(atPath: directory.appendingPathComponent("recurrent_state.bin").path) {
            throw CheckpointVerificationError.missingFile("recurrent_state.bin")
        }
        let weights = try Data(contentsOf: weightsURL, options: .mappedIfSafe)
        let digest = SHA256.hashHex(data: weights)
        guard digest.lowercased() == expected.lowercased() else {
            throw CheckpointVerificationError.checksumMismatch
        }
        return CheckpointReport(
            architecture: architecture, step: step, weightsBytes: byteCount,
            weightsSHA256: digest, hasOptimizerState: hasOptimizer, hasRecurrentState: hasRecurrent
        )
    }
}
