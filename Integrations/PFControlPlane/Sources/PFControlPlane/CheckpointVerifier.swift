import Foundation
import SwiftCryptEngine
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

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
    case unsafeFile(String)
    case fileTooLarge(String)

    public var description: String {
        switch self {
        case .invalidMetadata: "invalid or incomplete checkpoint metadata"
        case .missingFile(let name): "missing checkpoint file: \(name)"
        case .checksumMismatch: "weights SHA-256 does not match checkpoint metadata"
        case .invalidManifest: "invalid checkpoint integrity manifest"
        case .sizeMismatch(let name): "checkpoint file size mismatch: \(name)"
        case .fileChecksumMismatch(let name): "checkpoint SHA-256 mismatch: \(name)"
        case .architectureMismatch(let architecture): "unexpected checkpoint architecture: \(architecture)"
        case .unsafeFile(let name): "unsafe or non-regular checkpoint file: \(name)"
        case .fileTooLarge(let name): "checkpoint file exceeds size limit: \(name)"
        }
    }
}

/// Independent post-write check at the checkpoint boundary. A digest detects corruption, not authorship.
public enum CheckpointVerifier {
    public static let manifestName = "integrity_manifest_v1.json"
    private static let requiredFiles = ["metadata.json", "shapes.json", "weights.bin"]
    private static let optionalFiles = ["optimizer_state.bin", "optimizer_8bit.bin", "optimizer_fp32.bin",
                                        "recurrent_state.bin", "scheduler_state.json", "dataset_manifest.json",
                                        "experiment_config.json"]
    private static let allowedFiles: Set<String> = Set(requiredFiles + optionalFiles)
    private static let maxBinaryFileBytes: Int64 = 512 * 1024 * 1024
    private static let maxJSONFileBytes: Int64 = 16 * 1024 * 1024

    private static func maxBytes(for fileName: String) -> Int64 {
        fileName.hasSuffix(".json") ? maxJSONFileBytes : maxBinaryFileBytes
    }

    private static func openRegularFile(_ url: URL) throws -> (fd: Int32, size: Int64) {
        let (fd, openErrno): (Int32, Int32) = url.withUnsafeFileSystemRepresentation { path in
            guard let path else { return (-1, EINVAL) }
            let descriptor = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
            return (descriptor, descriptor < 0 ? errno : 0)
        }
        if fd < 0 {
            if openErrno == ENOENT {
                throw CheckpointVerificationError.missingFile(url.lastPathComponent)
            }
            if openErrno == ELOOP || openErrno == EISDIR {
                throw CheckpointVerificationError.unsafeFile(url.lastPathComponent)
            }
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(openErrno))
        }
        var statBuf = stat()
        if fstat(fd, &statBuf) != 0 {
            let statErrno = errno
            _ = close(fd)
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(statErrno))
        }
        guard (statBuf.st_mode & S_IFMT) == S_IFREG else {
            _ = close(fd)
            throw CheckpointVerificationError.unsafeFile(url.lastPathComponent)
        }
        return (fd, Int64(statBuf.st_size))
    }

    private static func regularFileExists(at url: URL) throws -> Bool {
        var statBuf = stat()
        let (result, statErrno): (Int32, Int32) = url.withUnsafeFileSystemRepresentation { path in
            guard let path else { return (-1, EINVAL) }
            let rc = lstat(path, &statBuf)
            return (rc, rc != 0 ? errno : 0)
        }
        if result != 0 {
            if statErrno == ENOENT {
                return false
            }
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(statErrno))
        }
        guard (statBuf.st_mode & S_IFMT) == S_IFREG else {
            throw CheckpointVerificationError.unsafeFile(url.lastPathComponent)
        }
        return true
    }

    private static func ensureRegularFile(at url: URL) throws {
        guard try regularFileExists(at: url) else {
            throw CheckpointVerificationError.missingFile(url.lastPathComponent)
        }
    }

    private static func readRegularFile(_ url: URL, maxBytes: Int64) throws -> Data {
        let (fd, expectedSize) = try openRegularFile(url)
        defer { _ = close(fd) }
        if expectedSize > maxBytes {
            throw CheckpointVerificationError.fileTooLarge(url.lastPathComponent)
        }
        var data = Data()
        if expectedSize > 0 {
            data.reserveCapacity(Int(expectedSize))
        }
        var buffer = [UInt8](repeating: 0, count: 65_536)
        var totalBytes: Int64 = 0
        while true {
            let (bytesRead, readErrno): (Int, Int32) = buffer.withUnsafeMutableBytes { rawBuffer in
                guard let base = rawBuffer.baseAddress else { return (0, 0) }
                let count = read(fd, base, rawBuffer.count)
                return (count, count < 0 ? errno : 0)
            }
            if bytesRead < 0 {
                if readErrno == EINTR { continue }
                throw NSError(domain: NSPOSIXErrorDomain, code: Int(readErrno))
            }
            if bytesRead == 0 { break }
            totalBytes += Int64(bytesRead)
            if totalBytes > maxBytes {
                throw CheckpointVerificationError.fileTooLarge(url.lastPathComponent)
            }
            data.append(contentsOf: buffer[..<bytesRead])
        }
        return data
    }

    private static func readRegularFileIfPresent(_ url: URL, maxBytes: Int64) throws -> Data? {
        do {
            return try readRegularFile(url, maxBytes: maxBytes)
        } catch CheckpointVerificationError.missingFile(_) {
            return nil
        }
    }

    public static func hashFile(_ url: URL) throws -> (bytes: Int64, sha256: String) {
        try hashFile(url, maxBytes: maxBinaryFileBytes)
    }

    private static func hashFile(_ url: URL, maxBytes: Int64) throws -> (bytes: Int64, sha256: String) {
        let (fd, expectedSize) = try openRegularFile(url)
        defer { _ = close(fd) }
        if expectedSize > maxBytes {
            throw CheckpointVerificationError.fileTooLarge(url.lastPathComponent)
        }
        var hasher = SHA256.Incremental()
        var buffer = [UInt8](repeating: 0, count: 1_048_576)
        var count: Int64 = 0
        while true {
            let (bytesRead, readErrno): (Int, Int32) = buffer.withUnsafeMutableBytes { rawBuffer in
                guard let base = rawBuffer.baseAddress else { return (0, 0) }
                let n = read(fd, base, rawBuffer.count)
                return (n, n < 0 ? errno : 0)
            }
            if bytesRead < 0 {
                if readErrno == EINTR { continue }
                throw NSError(domain: NSPOSIXErrorDomain, code: Int(readErrno))
            }
            if bytesRead == 0 { break }
            count += Int64(bytesRead)
            if count > maxBytes {
                throw CheckpointVerificationError.fileTooLarge(url.lastPathComponent)
            }
            buffer.withUnsafeBytes { rawBuffer in
                if let base = rawBuffer.baseAddress {
                    hasher.update(Data(bytes: base, count: bytesRead))
                }
            }
        }
        return (count, hasher.finalizeHex())
    }

    public static func verify(at directory: URL, expectedArchitecture: String? = nil) throws -> CheckpointReport {
        try verifyImpl(at: directory, expectedArchitecture: expectedArchitecture, allowMissingManifest: false)
    }

    private static func verifyImpl(at directory: URL, expectedArchitecture: String?,
                                   allowMissingManifest: Bool) throws -> CheckpointReport {
        let resolvedDirectory = directory.resolvingSymlinksInPath()
        let metadataURL = resolvedDirectory.appendingPathComponent("metadata.json")
        let weightsURL = resolvedDirectory.appendingPathComponent("weights.bin")
        let shapesURL = resolvedDirectory.appendingPathComponent("shapes.json")
        for url in [metadataURL, weightsURL, shapesURL] {
            try ensureRegularFile(at: url)
        }
        let metadataData = try readRegularFile(metadataURL, maxBytes: maxJSONFileBytes)
        let shapesData = try readRegularFile(shapesURL, maxBytes: maxJSONFileBytes)
        guard let metadata = try JSONSerialization.jsonObject(with: metadataData) as? [String: Any],
              let architecture = metadata["architecture"] as? String,
              let expected = metadata["weightsSHA256"] as? String,
              expected.count == 64,
              expected.allSatisfy({ $0.isHexDigit }),
              let step = (metadata["globalStep"] ?? metadata["step"]) as? Int, step >= 0,
              let shapes = try JSONSerialization.jsonObject(with: shapesData) as? [String: [Int]],
              shapes.values.allSatisfy({ !$0.isEmpty && $0.allSatisfy { $0 > 0 } }) else {
            throw CheckpointVerificationError.invalidMetadata
        }
        if let expectedArchitecture, architecture != expectedArchitecture {
            throw CheckpointVerificationError.architectureMismatch(architecture)
        }
        let weightHash = try hashFile(weightsURL, maxBytes: maxBinaryFileBytes)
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
            for name in ["dataset_manifest.json", "experiment_config.json"] {
                try ensureRegularFile(at: resolvedDirectory.appendingPathComponent(name))
            }
        }
        let optimizerFormat = (metadata["optimizerFormat"] as? String) ?? (metadata["optimizerType"] as? String) ?? ""
        let optimizerName = optimizerFormat == "metal-8bit" ? "optimizer_8bit.bin" :
            optimizerFormat == "fp32-capped20" ? "optimizer_fp32.bin" : "optimizer_state.bin"
        if hasOptimizer {
            try ensureRegularFile(at: resolvedDirectory.appendingPathComponent(optimizerName))
        }
        if hasRecurrent {
            try ensureRegularFile(at: resolvedDirectory.appendingPathComponent("recurrent_state.bin"))
        }
        if hasScheduler {
            try ensureRegularFile(at: resolvedDirectory.appendingPathComponent("scheduler_state.json"))
        }
        let digest = weightHash.sha256
        guard digest.lowercased() == expected.lowercased() else {
            throw CheckpointVerificationError.checksumMismatch
        }
        var verifiedFiles = ["weights.bin"]
        var manifestVersion: Int? = nil
        let manifestURL = resolvedDirectory.appendingPathComponent(manifestName)
        if let manifestData = try readRegularFileIfPresent(manifestURL, maxBytes: maxJSONFileBytes) {
            let manifest = try JSONDecoder().decode(CheckpointIntegrityManifest.self, from: manifestData)
            let names = manifest.files.map(\.name)
            let claimedFiles = [hasOptimizer ? optimizerName : nil,
                                hasRecurrent ? "recurrent_state.bin" : nil,
                                hasScheduler ? "scheduler_state.json" : nil,
                                requiresResearchInputs ? "dataset_manifest.json" : nil,
                                requiresResearchInputs ? "experiment_config.json" : nil].compactMap { $0 }
            guard manifest.schemaVersion == 1, manifest.architecture == architecture, manifest.step == step,
                  Set(names).count == names.count,
                  Set(requiredFiles + claimedFiles).isSubset(of: Set(names)) else {
                throw CheckpointVerificationError.invalidManifest
            }
            for record in manifest.files {
                guard allowedFiles.contains(record.name),
                      record.sha256.count == 64, record.sha256.allSatisfy({ $0.isHexDigit }), record.bytes >= 0 else {
                    throw CheckpointVerificationError.invalidManifest
                }
                let url = resolvedDirectory.appendingPathComponent(record.name)
                let actual = try hashFile(url, maxBytes: maxBytes(for: record.name))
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
        let resolvedDirectory = directory.resolvingSymlinksInPath()
        let report = try verifyImpl(at: resolvedDirectory, expectedArchitecture: nil, allowMissingManifest: true)
        let names = requiredFiles + (try optionalFiles.filter {
            try regularFileExists(at: resolvedDirectory.appendingPathComponent($0))
        })
        let files = try names.map { name -> CheckpointIntegrityManifest.FileRecord in
            let hash = try hashFile(resolvedDirectory.appendingPathComponent(name), maxBytes: maxBytes(for: name))
            return .init(name: name, bytes: hash.bytes, sha256: hash.sha256)
        }
        let manifest = CheckpointIntegrityManifest(schemaVersion: 1, architecture: report.architecture,
                                                    step: report.step, files: files)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestURL = resolvedDirectory.appendingPathComponent(manifestName)
        _ = try regularFileExists(at: manifestURL)
        try encoder.encode(manifest).write(to: manifestURL, options: .atomic)
        return manifest
    }
}
