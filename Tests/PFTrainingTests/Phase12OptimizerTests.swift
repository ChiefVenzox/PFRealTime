import XCTest
import MLX
import PFCore
import PFByteEngine
import PFNeural
@testable import PFTraining

final class Phase12OptimizerTests: XCTestCase {
    func testPFMemoryOptimizer8BitCompression() {
        let optimizer = PFMemoryOptimizer(learningRate: 0.001, blockSize: 256)
        let params: [String: MLXArray] = [
            "w1": MLXRandom.normal([512, 512]).asType(.float32),
            "b1": MLXRandom.normal([512]).asType(.float32)
        ]
        let grads: [String: MLXArray] = [
            "w1": MLXRandom.normal([512, 512]).asType(.float32),
            "b1": MLXRandom.normal([512]).asType(.float32)
        ]
        eval(params["w1"]!, params["b1"]!, grads["w1"]!, grads["b1"]!)

        let comparison = optimizer.compareUpdateWithFP32(parameters: params, gradients: grads)

        XCTAssertGreaterThan(comparison.cosineSimilarity, 0.98, "Quantized update cosine similarity with FP32 must be >= 0.98")
        XCTAssertLessThan(comparison.relativeL2Error, 0.15, "Relative L2 error must be < 0.15")
        XCTAssertGreaterThan(comparison.memoryReductionPercentage, 70.0, "State memory reduction must exceed 70%")
        XCTAssertEqual(comparison.quantizedMemoryBytes, optimizer.persistentStateMemoryBytes)
    }

    func testTrainingExposureTrackerAccounting() {
        var tracker = TrainingExposureTracker(uniqueCorpusBytes: 1_000_000)
        tracker.recordStep(inputBytes: 64, targetBytes: 64, durationSeconds: 0.01)

        XCTAssertEqual(tracker.processedInputBytes, 64)
        XCTAssertEqual(tracker.supervisedTargetBytes, 64)
        XCTAssertEqual(tracker.optimizerUpdates, 1)
        XCTAssertEqual(tracker.gradientAccumulationSteps, 1)
        XCTAssertEqual(tracker.totalTrainingExposureBytes, 64)
        XCTAssertEqual(tracker.completedEpochs, 64.0 / 1_000_000.0)

        let report = tracker.formattedReport()
        XCTAssertTrue(report.contains("Training Exposure Audit"))
    }
}
