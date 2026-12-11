import CryptoKit
import Foundation
import XCTest
@testable import PFControlPlane

final class ControlPlaneTests: XCTestCase {
    func testParsesActualTrainingProgressFormats() {
        XCTAssertEqual(RunLogParser.step(in: " Step      1 | Train NLL: 5.5760"), 1)
        XCTAssertEqual(RunLogParser.step(in: "[Step 52 (+8)] TrainLoss 1.23"), 52)
        XCTAssertEqual(RunLogParser.step(in: "Session Finished (COMPLETED): Steps 0->2 | Val NLL 5.56"), 2)
        XCTAssertEqual(RunLogParser.stopSignal(in: "Session Finished (SIGINT): Steps 0->47"), "SIGINT")
        XCTAssertNil(RunLogParser.step(in: "Unrelated Step 42"))
    }

    func testGracefulStopRetainsVerifiedCheckpoint() async {
        await MainActor.run {
            let coordinator = RunCoordinator()
            coordinator.dispatch(.started)
            coordinator.dispatch(.advanced(47))
            coordinator.dispatch(.gracefulStop("SIGINT"))
            coordinator.dispatch(.processExited(0))
            coordinator.dispatch(.checkpointVerified("abc"))
            XCTAssertEqual(coordinator.snapshot.phase, .stopped)
            XCTAssertEqual(coordinator.snapshot.step, 47)
            XCTAssertEqual(coordinator.snapshot.stopSignal, "SIGINT")
        }
    }

    func testLifecycleRejectsOutOfOrderProgress() async {
        await MainActor.run {
            let coordinator = RunCoordinator()
            coordinator.dispatch(.advanced(10))
            XCTAssertEqual(coordinator.snapshot.phase, .idle)
            coordinator.dispatch(.started)
            coordinator.dispatch(.advanced(12))
            coordinator.dispatch(.advanced(9))
            XCTAssertEqual(coordinator.snapshot.step, 12)
            coordinator.dispatch(.processExited(0))
            XCTAssertEqual(coordinator.snapshot.phase, .verifyingCheckpoint)
            coordinator.dispatch(.checkpointVerified("abc"))
            XCTAssertEqual(coordinator.snapshot.phase, .completed)
        }
    }

    func testCheckpointIntegrityAndTamperDetection() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = Data([1, 2, 3, 4, 5])
        let digest = CryptoKit.SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
        let metadata: [String: Any] = [
            "architecture": "TestModel", "globalStep": 42, "weightsSHA256": digest,
            "hasOptimizerState": true, "hasRecurrentState": true
        ]
        try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appendingPathComponent("metadata.json"))
        try Data("{}".utf8).write(to: directory.appendingPathComponent("shapes.json"))
        try Data().write(to: directory.appendingPathComponent("optimizer_state.bin"))
        try Data().write(to: directory.appendingPathComponent("recurrent_state.bin"))
        try weights.write(to: directory.appendingPathComponent("weights.bin"))

        let report = try CheckpointVerifier.verify(at: directory)
        XCTAssertEqual(report.step, 42)
        XCTAssertEqual(report.weightsSHA256, digest)
        try Data([1, 2, 3, 4, 6]).write(to: directory.appendingPathComponent("weights.bin"))
        XCTAssertThrowsError(try CheckpointVerifier.verify(at: directory)) { error in
            guard case CheckpointVerificationError.checksumMismatch = error else {
                XCTFail("Expected checksum mismatch, got \(error)")
                return
            }
        }
    }

    private func fixture() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let weights = Data((0..<257).map { UInt8($0 & 255) })
        let digest = CryptoKit.SHA256.hash(data: weights).map { String(format: "%02x", $0) }.joined()
        let metadata: [String: Any] = ["architecture": "TestModel", "globalStep": 42,
                                       "weightsSHA256": digest, "hasOptimizerState": true,
                                       "hasRecurrentState": true, "hasSchedulerState": true]
        try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appendingPathComponent("metadata.json"))
        try JSONSerialization.data(withJSONObject: ["w": [257]]).write(to: directory.appendingPathComponent("shapes.json"))
        try weights.write(to: directory.appendingPathComponent("weights.bin"))
        try Data([7, 8, 9]).write(to: directory.appendingPathComponent("optimizer_state.bin"))
        try Data([1, 2]).write(to: directory.appendingPathComponent("recurrent_state.bin"))
        try Data("{}".utf8).write(to: directory.appendingPathComponent("scheduler_state.json"))
        return directory
    }

    func testStreamingSHA256AcrossChunkBoundaries() throws {
        for length in [0, 1, 55, 56, 63, 64, 65, 1_048_575, 1_048_577] {
            let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            let bytes = Data((0..<length).map { UInt8($0 & 255) })
            try bytes.write(to: directory)
            defer { try? FileManager.default.removeItem(at: directory) }
            let actual = try CheckpointVerifier.hashFile(directory)
            let expected = CryptoKit.SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            XCTAssertEqual(actual.bytes, Int64(length))
            XCTAssertEqual(actual.sha256, expected)
        }
    }

    func testManifestDetectsCorruptedOptimizerAndMissingFiles() throws {
        let directory = try fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        let manifest = try CheckpointVerifier.createManifest(at: directory)
        XCTAssertEqual(manifest.files.count, 6)
        XCTAssertEqual(try CheckpointVerifier.verify(at: directory).manifestVersion, 1)
        try Data([7, 8, 0]).write(to: directory.appendingPathComponent("optimizer_state.bin"))
        XCTAssertThrowsError(try CheckpointVerifier.verify(at: directory)) { error in
            guard case CheckpointVerificationError.fileChecksumMismatch("optimizer_state.bin") = error else {
                XCTFail("Unexpected error: \(error)"); return
            }
        }
        try FileManager.default.removeItem(at: directory.appendingPathComponent("scheduler_state.json"))
        XCTAssertThrowsError(try CheckpointVerifier.verify(at: directory))
    }

    func testManifestRejectsInvalidMetadataArchitectureAndTruncation() throws {
        let directory = try fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        XCTAssertThrowsError(try CheckpointVerifier.verify(at: directory, expectedArchitecture: "WrongModel"))
        _ = try CheckpointVerifier.createManifest(at: directory)
        try Data([1]).write(to: directory.appendingPathComponent("weights.bin"))
        XCTAssertThrowsError(try CheckpointVerifier.verify(at: directory))
        let metadataURL = directory.appendingPathComponent("metadata.json")
        try Data("not json".utf8).write(to: metadataURL)
        XCTAssertThrowsError(try CheckpointVerifier.verify(at: directory))
    }

    func testInterruptedManifestWriteAndDurableResume() async throws {
        let directory = try fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        _ = try CheckpointVerifier.createManifest(at: directory)
        let stateURL = directory.appendingPathComponent("run_state.json")
        try await MainActor.run {
            let coordinator = RunCoordinator()
            XCTAssertTrue(coordinator.dispatch(.prepare("experiment-1")))
            XCTAssertFalse(coordinator.dispatch(.advanced(5)))
            XCTAssertTrue(coordinator.dispatch(.begin))
            XCTAssertTrue(coordinator.dispatch(.advanced(47)))
            XCTAssertFalse(coordinator.dispatch(.advanced(46)))
            XCTAssertTrue(coordinator.dispatch(.gracefulStop("SIGINT")))
            XCTAssertTrue(coordinator.dispatch(.checkpoint("latest")))
            XCTAssertTrue(coordinator.dispatch(.processExited(0)))
            XCTAssertTrue(coordinator.dispatch(.checkpointVerified(try CheckpointVerifier.verify(at: directory).weightsSHA256)))
            XCTAssertEqual(coordinator.snapshot.phase, .stopped)
            try coordinator.persist(to: stateURL)
            let resumed = try RunCoordinator.restore(from: stateURL)
            XCTAssertTrue(try resumed.validateResume(at: directory))
        }
        try FileManager.default.removeItem(at: directory.appendingPathComponent(CheckpointVerifier.manifestName))
        var metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("metadata.json"))) as! [String: Any]
        metadata["schemaVersion"] = 29
        try JSONSerialization.data(withJSONObject: metadata).write(to: directory.appendingPathComponent("metadata.json"))
        XCTAssertThrowsError(try CheckpointVerifier.verify(at: directory))
    }

    func testResearchManifestRequiresDatasetAndConfiguration() throws {
        let directory = try fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        let metadataURL = directory.appendingPathComponent("metadata.json")
        var metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: metadataURL)) as! [String: Any]
        metadata["schemaVersion"] = 29
        try JSONSerialization.data(withJSONObject: metadata).write(to: metadataURL)
        XCTAssertThrowsError(try CheckpointVerifier.createManifest(at: directory))
        try Data("{}".utf8).write(to: directory.appendingPathComponent("dataset_manifest.json"))
        XCTAssertThrowsError(try CheckpointVerifier.createManifest(at: directory))
        try Data("{}".utf8).write(to: directory.appendingPathComponent("experiment_config.json"))
        let manifest = try CheckpointVerifier.createManifest(at: directory)
        XCTAssertTrue(manifest.files.contains { $0.name == "dataset_manifest.json" })
        XCTAssertTrue(manifest.files.contains { $0.name == "experiment_config.json" })
        XCTAssertEqual(try CheckpointVerifier.verify(at: directory).verifiedFiles.count, 8)
    }
}
