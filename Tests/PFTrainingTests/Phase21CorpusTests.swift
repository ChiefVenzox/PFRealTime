import XCTest
import PFCore
import PFByteEngine
@testable import PFTraining

final class Phase21CorpusTests: XCTestCase {

    func testPhase21CorpusStreamerAndManifest() {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("pf_phase21_corpus_test_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let streamer = PFRealCorpusStreamer(baseDirectory: tempDir)

        // Ingest sample documents into streamer
        let ingested1 = streamer.ingestDocument(
            title: "Test Architecture Doc",
            language: "en",
            domain: .technical,
            text: "The unified neural architecture integrates adaptive memory and hierarchical routing into a single differentiable model.",
            targetPartition: .train
        )
        XCTAssertTrue(ingested1)

        // Duplicate ingestion must be rejected
        let ingestedDup = streamer.ingestDocument(
            title: "Test Architecture Doc Duplicate",
            language: "en",
            domain: .technical,
            text: "The unified neural architecture integrates adaptive memory and hierarchical routing into a single differentiable model."
        )
        XCTAssertFalse(ingestedDup)

        // Stream next tokens
        let (tokens, _, docID) = streamer.nextTrainTokens(chunkSize: 64)
        XCTAssertEqual(tokens.count, 64)
        XCTAssertFalse(docID.isEmpty)

        // Test checkpoint save and restore
        let cp = streamer.saveCheckpoint()
        XCTAssertGreaterThanOrEqual(cp.totalBytesStreamed, 0)

        streamer.restore(from: cp)
        XCTAssertEqual(streamer.currentEpoch, cp.epoch)
        XCTAssertEqual(streamer.totalBytesStreamed, cp.totalBytesStreamed)

        // Generate manifest
        let manifest = streamer.generateManifest()
        XCTAssertGreaterThan(manifest.totalDocuments, 0)
        XCTAssertEqual(manifest.utf8ValidityPercent, 100.0)
    }

    func testResetTokenIsInternalSymbolNotRawByte() {
        // Token ID 258 is the DOC_RESET symbol, strictly outside the [0...255] raw byte range
        XCTAssertEqual(ByteEncoder.resetTokenId, 258)
        XCTAssertGreaterThan(ByteEncoder.resetTokenId, 255)
        XCTAssertLessThan(ByteEncoder.resetTokenId, 264)
    }
}
