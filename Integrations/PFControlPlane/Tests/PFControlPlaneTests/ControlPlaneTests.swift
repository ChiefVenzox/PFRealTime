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
}
