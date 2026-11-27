import Foundation
import MLX
import PFCore
import PFByteEngine

/// Supported corpus domains for multi-domain language learning.
public enum CorpusDomain: String, Sendable, Codable, CaseIterable {
    case turkish      = "turkish"
    case english      = "english"
    case math         = "math"
    case code         = "code"
    case conversation = "conversation"
}

/// A validated document with metadata, integrity hash, and provenance.
public struct CorpusDocument: Sendable, Codable, Identifiable {
    public let id: String
    public let text: String
    public let domain: CorpusDomain
    public let license: String
    public let hash: UInt64

    public init(
        id: String = UUID().uuidString,
        text: String,
        domain: CorpusDomain = .english,
        license: String = "MIT/Public-Domain"
    ) {
        self.id = id
        self.text = text
        self.domain = domain
        self.license = license
        self.hash = Self.computeHash(for: text)
    }

    /// Computes deterministic 64-bit FNV-1a hash over UTF-8 bytes.
    public static func computeHash(for string: String) -> UInt64 {
        var hash: UInt64 = 14695981039346656037 // FNV offset basis
        let prime: UInt64 = 1099511628211       // FNV prime
        for byte in string.utf8 {
            hash ^= UInt64(byte)
            hash = hash &* prime
        }
        return hash
    }

    /// Character 4-grams set for near-duplicate Jaccard similarity detection.
    public func character4Grams() -> Set<String> {
        let chars = Array(text)
        guard chars.count >= 4 else {
            return Set([text])
        }
        var grams = Set<String>()
        for i in 0...(chars.count - 4) {
            grams.insert(String(chars[i..<(i + 4)]))
        }
        return grams
    }
}

/// Dataset split indicator.
public enum DatasetSplit: String, Sendable, Codable {
    case train
    case validation
    case test
}

/// Statistics describing corpus volume, diversity, and split distributions.
public struct DatasetStatistics: Sendable, Codable {
    public let totalDocuments: Int
    public let totalBytes: Int
    public let uniqueBytesCount: Int
    public let trainBytes: Int
    public let valBytes: Int
    public let testBytes: Int
    public let nearDuplicatesFiltered: Int
    public let domainCounts: [String: Int]
    public let datasetHash: String
}

/// Native dataset engine for streaming byte-level text, code, and structured training sequences.
/// Supports document-level deduplication, UTF-8 verification, train/val/test splitting,
/// document boundary preservation (<EOS>), and near-duplicate leakage detection.
public final class DatasetEngine: @unchecked Sendable {
    public let chunkLength: Int
    public let batchSize: Int
    private let encoder = ByteEncoder()

    public private(set) var documents: [CorpusDocument] = []
    private var registeredHashes = Set<UInt64>()

    public private(set) var trainTokens: [Int] = []
    public private(set) var valTokens: [Int] = []
    public private(set) var testTokens: [Int] = []

    public private(set) var nearDuplicatesFilteredCount: Int = 0
    public var nearDuplicateThreshold: Float = 0.80

    public init(chunkLength: Int = 64, batchSize: Int = 1) {
        self.chunkLength = chunkLength
        self.batchSize = batchSize
    }

    /// Adds a document with UTF-8 validation and exact-duplicate rejection.
    /// Returns true if document was accepted, false if rejected (duplicate or invalid UTF-8).
    @discardableResult
    public func addDocument(
        text: String,
        domain: CorpusDomain = .english,
        license: String = "MIT/Public-Domain",
        id: String? = nil
    ) -> Bool {
        // UTF-8 validity verification: ensure data roundtrips through valid UTF-8
        guard let utf8Data = text.data(using: .utf8),
              String(data: utf8Data, encoding: .utf8) != nil else {
            return false
        }

        let doc = CorpusDocument(
            id: id ?? UUID().uuidString,
            text: text,
            domain: domain,
            license: license
        )

        // Exact deduplication check
        if registeredHashes.contains(doc.hash) {
            return false
        }

        registeredHashes.insert(doc.hash)
        documents.append(doc)
        return true
    }

    /// Computes Jaccard similarity between two sets of n-grams.
    public static func jaccardSimilarity<T: Hashable>(_ a: Set<T>, _ b: Set<T>) -> Float {
        guard !a.isEmpty && !b.isEmpty else { return 0.0 }
        let intersectionCount = a.intersection(b).count
        let unionCount = a.union(b).count
        return Float(intersectionCount) / Float(unionCount)
    }

    /// Finalizes the corpus: separates into Train, Validation, and Test splits,
    /// performs near-duplicate filtering against the training split to prevent data leakage,
    /// and inserts explicit <EOS> tokens between documents to preserve boundaries.
    public func finalizeSplits(
        trainRatio: Float = 0.80,
        valRatio: Float = 0.10,
        testRatio: Float = 0.10,
        enforceNearDuplicateFilter: Bool = true
    ) {
        guard !documents.isEmpty else { return }

        trainTokens.removeAll()
        valTokens.removeAll()
        testTokens.removeAll()
        nearDuplicatesFilteredCount = 0

        let totalDocs = documents.count
        let trainCount = max(1, Int(Float(totalDocs) * trainRatio))
        let valCount = max(1, Int(Float(totalDocs) * valRatio))

        var trainDocs: [CorpusDocument] = []
        var valCandidates: [CorpusDocument] = []
        var testCandidates: [CorpusDocument] = []

        for (index, doc) in documents.enumerated() {
            if index < trainCount {
                trainDocs.append(doc)
            } else if index < (trainCount + valCount) {
                valCandidates.append(doc)
            } else {
                testCandidates.append(doc)
            }
        }

        // Cache 4-grams for train docs for near-duplicate screening
        let trainGrams = trainDocs.map { $0.character4Grams() }

        // Encode training documents (each ending with explicit <EOS> token)
        for doc in trainDocs {
            let tokens = encoder.encode(text: doc.text, appendEOS: true)
            trainTokens.append(contentsOf: tokens)
        }

        // Filter and encode validation documents
        for doc in valCandidates {
            if enforceNearDuplicateFilter {
                let candidateGrams = doc.character4Grams()
                var isNearDuplicate = false
                for tGrams in trainGrams {
                    let sim = Self.jaccardSimilarity(candidateGrams, tGrams)
                    if sim >= nearDuplicateThreshold {
                        isNearDuplicate = true
                        break
                    }
                }
                if isNearDuplicate {
                    nearDuplicatesFilteredCount += 1
                    continue
                }
            }
            let tokens = encoder.encode(text: doc.text, appendEOS: true)
            valTokens.append(contentsOf: tokens)
        }

        // Filter and encode test documents
        for doc in testCandidates {
            if enforceNearDuplicateFilter {
                let candidateGrams = doc.character4Grams()
                var isNearDuplicate = false
                for tGrams in trainGrams {
                    let sim = Self.jaccardSimilarity(candidateGrams, tGrams)
                    if sim >= nearDuplicateThreshold {
                        isNearDuplicate = true
                        break
                    }
                }
                if isNearDuplicate {
                    nearDuplicatesFilteredCount += 1
                    continue
                }
            }
            let tokens = encoder.encode(text: doc.text, appendEOS: true)
            testTokens.append(contentsOf: tokens)
        }
    }

    /// Computes overall dataset hash for provenance and reproducibility.
    public func computeDatasetHash() -> String {
        var hash: UInt64 = 14695981039346656037
        let prime: UInt64 = 1099511628211
        for doc in documents {
            for byte in doc.text.utf8 {
                hash ^= UInt64(byte)
                hash = hash &* prime
            }
            hash ^= UInt64(ByteEncoder.eosTokenId)
            hash = hash &* prime
        }
        return String(format: "%016llx", hash)
    }

    /// Computes comprehensive corpus statistics.
    public func statistics() -> DatasetStatistics {
        var uniqueBytes = Set<Int>()
        for t in trainTokens { uniqueBytes.insert(t) }
        for t in valTokens { uniqueBytes.insert(t) }
        for t in testTokens { uniqueBytes.insert(t) }

        var domainCounts = [String: Int]()
        for doc in documents {
            domainCounts[doc.domain.rawValue, default: 0] += 1
        }

        let totalBytes = trainTokens.count + valTokens.count + testTokens.count

        return DatasetStatistics(
            totalDocuments: documents.count,
            totalBytes: totalBytes,
            uniqueBytesCount: uniqueBytes.count,
            trainBytes: trainTokens.count,
            valBytes: valTokens.count,
            testBytes: testTokens.count,
            nearDuplicatesFiltered: nearDuplicatesFilteredCount,
            domainCounts: domainCounts,
            datasetHash: computeDatasetHash()
        )
    }

    /// Creates and returns a provenance record for the current dataset state.
    public func createProvenance(
        datasetId: String = "PFRT-Corpus-Phase4",
        name: String = "PFRealTime Controlled Multi-Domain Dataset",
        license: String = "MIT/Public-Domain",
        author: String = "PFRealTime Research Team"
    ) -> DatasetProvenance {
        let stats = statistics()
        return DatasetProvenance(
            datasetId: datasetId,
            name: name,
            domain: "multi-domain",
            license: license,
            author: author,
            datasetHash: stats.datasetHash,
            documentCount: stats.totalDocuments,
            totalByteCount: stats.totalBytes
        )
    }

    /// Legacy convenience loader: loads in-memory text and splits into train/val.
    public func loadText(_ text: String, valSplit: Float = 0.1) {
        documents.removeAll()
        registeredHashes.removeAll()
        addDocument(text: text, domain: .english)
        finalizeSplits(trainRatio: (1.0 - valSplit), valRatio: valSplit, testRatio: 0.0, enforceNearDuplicateFilter: false)
    }

    /// Loads text from a file on disk.
    public func loadFile(atPath path: String, valSplit: Float = 0.1) throws {
        let url = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: url)
        if let text = String(data: data, encoding: .utf8) {
            // Split by double newline to form documents
            let rawDocs = text.components(separatedBy: "\n\n")
            documents.removeAll()
            registeredHashes.removeAll()
            for (idx, raw) in rawDocs.enumerated() {
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !trimmed.isEmpty else { continue }
                addDocument(text: trimmed, id: "doc-\(idx)")
            }
            finalizeSplits(trainRatio: (1.0 - valSplit), valRatio: valSplit, testRatio: 0.0, enforceNearDuplicateFilter: false)
        }
    }

    /// Total training bytes available.
    public var totalTrainBytes: Int {
        trainTokens.count
    }

    /// Generates the next sequence batch (inputs, targets) for TBPTT next-byte prediction from a given split.
    /// Shape: inputs [Batch, chunkLength], targets [Batch, chunkLength]
    public func generateBatch(
        fromSplit split: DatasetSplit = .train,
        stepIndex: Int
    ) -> (inputs: MLXArray, targets: MLXArray)? {
        let tokens: [Int]
        switch split {
        case .train: tokens = trainTokens
        case .validation: tokens = valTokens
        case .test: tokens = testTokens
        }

        let neededTokens = chunkLength + 1
        guard tokens.count >= neededTokens else { return nil }

        let maxStart = tokens.count - neededTokens
        let start = maxStart > 0 ? (stepIndex * chunkLength) % maxStart : 0
        let slice = Array(tokens[start..<(start + neededTokens)])

        let inputTokens = slice[0..<chunkLength].map { Int32($0) }
        let targetTokens = slice[1..<neededTokens].map { Int32($0) }

        let inputs = MLXArray(inputTokens).reshaped([batchSize, chunkLength])
        let targets = MLXArray(targetTokens).reshaped([batchSize, chunkLength])
        return (inputs, targets)
    }

    /// Compatibility generator matching original signature.
    public func generateBatch(fromTrain: Bool = true, stepIndex: Int) -> (inputs: MLXArray, targets: MLXArray)? {
        generateBatch(fromSplit: fromTrain ? .train : .validation, stepIndex: stepIndex)
    }
}
