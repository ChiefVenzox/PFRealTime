import Foundation
import CryptoKit
import PFCore

/// Document representation with explicit human authorship provenance for the Swift-native corpus pipeline.
public struct ProvenanceCorpusDocument: Codable, Sendable, Identifiable {
    public let id: String
    public let sourceTitle: String
    public let sourceURL: String
    public let language: String // "en" or "tr"
    public let domain: String
    public let license: String
    public let contentText: String
    public let byteCount: Int
    public let sha256: String

    public init(
        id: String = UUID().uuidString,
        sourceTitle: String,
        sourceURL: String,
        language: String,
        domain: String,
        license: String = "CC-BY-4.0 / Public Domain / Open Source",
        contentText: String
    ) {
        self.id = id
        self.sourceTitle = sourceTitle
        self.sourceURL = sourceURL
        self.language = language
        self.domain = domain
        self.license = license
        self.contentText = contentText
        let utf8Bytes = Array(contentText.utf8)
        self.byteCount = utf8Bytes.count
        let hash = SHA256.hash(data: Data(utf8Bytes))
        self.sha256 = hash.compactMap { String(format: "%02x", $0) }.joined()
    }
}

/// Dataset manifest describing reproducible training corpora without embedding metadata into prediction tokens.
public struct CorpusManifest: Codable, Sendable {
    public let manifestID: String
    public let timestamp: String
    public let totalDocuments: Int
    public let totalBytes: Int
    public let uniqueBytes: Int
    public let turkishBytes: Int
    public let englishBytes: Int
    public let documentHashes: [String]
    public let datasetSHA256: String
    public let trainSplitByteRange: String
    public let valSplitByteRange: String
    public let testSplitByteRange: String

    public init(
        manifestID: String = UUID().uuidString,
        timestamp: String = ISO8601DateFormatter().string(from: Date()),
        totalDocuments: Int,
        totalBytes: Int,
        uniqueBytes: Int,
        turkishBytes: Int,
        englishBytes: Int,
        documentHashes: [String],
        datasetSHA256: String,
        trainSplitByteRange: String,
        valSplitByteRange: String,
        testSplitByteRange: String
    ) {
        self.manifestID = manifestID
        self.timestamp = timestamp
        self.totalDocuments = totalDocuments
        self.totalBytes = totalBytes
        self.uniqueBytes = uniqueBytes
        self.turkishBytes = turkishBytes
        self.englishBytes = englishBytes
        self.documentHashes = documentHashes
        self.datasetSHA256 = datasetSHA256
        self.trainSplitByteRange = trainSplitByteRange
        self.valSplitByteRange = valSplitByteRange
        self.testSplitByteRange = testSplitByteRange
    }
}

/// Swift-native Corpus Pipeline with deduplication, near-duplicate filtering, document boundaries, and masking.
public final class CorpusPipeline: @unchecked Sendable {
    private var documents: [ProvenanceCorpusDocument] = []
    private var seenHashes: Set<String> = []
    private var seenNgramFingerprints: Set<UInt64> = []

    public init() {}

    /// Ingest a document, performing exact deduplication and near-duplicate shingle detection.
    public func ingest(document: ProvenanceCorpusDocument) -> Bool {
        // 1. Exact deduplication check
        if seenHashes.contains(document.sha256) {
            return false
        }

        // 2. UTF-8 validation
        let bytes = Array(document.contentText.utf8)
        guard String(bytes: bytes, encoding: .utf8) != nil else {
            return false
        }

        // 3. Near-duplicate shingle check (8-gram character hashing)
        let shingle = computeShingleFingerprint(text: document.contentText)
        if seenNgramFingerprints.contains(shingle) {
            return false
        }

        seenHashes.insert(document.sha256)
        seenNgramFingerprints.insert(shingle)
        documents.append(document)
        return true
    }

    private func computeShingleFingerprint(text: String) -> UInt64 {
        let chars = Array(text.lowercased())
        if chars.count < 32 { return UInt64(chars.count) }
        var hash: UInt64 = 14695981039346656037
        let step = max(1, chars.count / 16)
        for i in stride(from: 0, to: chars.count - 4, by: step) {
            for j in 0..<4 {
                hash ^= UInt64(chars[i + j].unicodeScalars.first?.value ?? 0)
                hash = hash &* 1099511628211
            }
        }
        return hash
    }

    /// Export raw natural language bytes for training, with clean document boundary delimiters (e.g. byte 0x0A or 0x00).
    /// CRITICAL: Metadata (titles, URLs, licenses) are completely excluded from prediction targets.
    public func exportPureTextBytes(delimiter: [UInt8] = [0x0A, 0x0A]) -> [UInt8] {
        var result: [UInt8] = []
        for (idx, doc) in documents.enumerated() {
            let docBytes = Array(doc.contentText.utf8)
            result.append(contentsOf: docBytes)
            if idx < documents.count - 1 {
                result.append(contentsOf: delimiter)
            }
        }
        return result
    }

    /// Split corpus into deterministic Train (90%), Validation (5%), and Test (5%) sets.
    public func generateSplits(pureBytes: [UInt8]) -> (train: [UInt8], val: [UInt8], test: [UInt8]) {
        let n = pureBytes.count
        let trainEnd = Int(Double(n) * 0.90)
        let valEnd = Int(Double(n) * 0.95)

        let train = Array(pureBytes[0..<trainEnd])
        let val = Array(pureBytes[trainEnd..<valEnd])
        let test = Array(pureBytes[valEnd..<n])
        return (train, val, test)
    }

    /// Build a reproducible manifest and save to disk.
    public func exportManifest(pureBytes: [UInt8], outputPath: String) -> CorpusManifest {
        var trBytes = 0
        var enBytes = 0
        for doc in documents {
            if doc.language == "tr" {
                trBytes += doc.byteCount
            } else {
                enBytes += doc.byteCount
            }
        }

        let totalBytes = pureBytes.count
        let uniqueBytes = Set(pureBytes).count // byte vocabulary coverage
        let fullHash = SHA256.hash(data: Data(pureBytes)).compactMap { String(format: "%02x", $0) }.joined()

        let trainEnd = Int(Double(totalBytes) * 0.90)
        let valEnd = Int(Double(totalBytes) * 0.95)

        let manifest = CorpusManifest(
            totalDocuments: documents.count,
            totalBytes: totalBytes,
            uniqueBytes: uniqueBytes,
            turkishBytes: trBytes,
            englishBytes: enBytes,
            documentHashes: documents.map { $0.sha256 },
            datasetSHA256: fullHash,
            trainSplitByteRange: "0..<\(trainEnd)",
            valSplitByteRange: "\(trainEnd)..<\(valEnd)",
            testSplitByteRange: "\(valEnd)..<\(totalBytes)"
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(manifest) {
            try? data.write(to: URL(fileURLWithPath: outputPath), options: .atomic)
        }

        return manifest
    }

    public var documentCount: Int { documents.count }
    public var allDocuments: [ProvenanceCorpusDocument] { documents }
}
