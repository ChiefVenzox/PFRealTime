import Foundation

/// Provenance metadata tracking the origin, license, author, and integrity of training data.
public struct DatasetProvenance: Sendable, Codable {
    public let datasetId: String
    public let name: String
    public let domain: String
    public let license: String
    public let author: String
    public let datasetHash: String
    public let timestamp: Date
    public let documentCount: Int
    public let totalByteCount: Int

    public init(
        datasetId: String,
        name: String,
        domain: String,
        license: String,
        author: String,
        datasetHash: String,
        timestamp: Date = Date(),
        documentCount: Int,
        totalByteCount: Int
    ) {
        self.datasetId = datasetId
        self.name = name
        self.domain = domain
        self.license = license
        self.author = author
        self.datasetHash = datasetHash
        self.timestamp = timestamp
        self.documentCount = documentCount
        self.totalByteCount = totalByteCount
    }
}
