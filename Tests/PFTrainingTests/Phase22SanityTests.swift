import XCTest
import MLX
@testable import PFCore
@testable import PFNeural
@testable import PFTraining

final class Phase22SanityTests: XCTestCase {

    func testExperimentASingleByteRepetition() {
        let suite = Phase22SanitySuite()
        let result = suite.runExperimentA(steps: 35, learningRate: 1e-2)
        XCTAssertTrue(result.passed, "Experiment A failed: \(result.details)")
        XCTAssertLessThan(result.finalLoss, 0.20)
        XCTAssertGreaterThan(result.targetMetricValue, 0.85)
    }

    func testExperimentBAlternatingSequence() {
        let suite = Phase22SanitySuite()
        let result = suite.runExperimentB(steps: 40, learningRate: 1e-2)
        XCTAssertTrue(result.passed, "Experiment B failed: \(result.details)")
        XCTAssertLessThan(result.finalLoss, 0.40)
        XCTAssertGreaterThan(result.targetMetricValue, 0.80)
    }

    func testExperimentCSmallVocabularyWordLearning() {
        let suite = Phase22SanitySuite()
        let result = suite.runExperimentC(steps: 50, learningRate: 5e-3)
        XCTAssertTrue(result.passed, "Experiment C failed: \(result.details)")
        XCTAssertLessThan(result.finalLoss, 1.50)
        XCTAssertGreaterThan(result.targetMetricValue, 0.70)
    }

    func testExperimentDSingleBatchOverfitting() {
        let suite = Phase22SanitySuite()
        let result = suite.runExperimentD(steps: 60, learningRate: 8e-3)
        XCTAssertTrue(result.passed, "Experiment D failed: \(result.details)")
        XCTAssertLessThan(result.finalLoss, 0.60)
    }

    func testExperimentEGeneralizationHeldOut() {
        let suite = Phase22SanitySuite()
        let result = suite.runExperimentE(steps: 40, learningRate: 5e-3)
        XCTAssertTrue(result.passed, "Experiment E failed: \(result.details)")
        XCTAssertGreaterThan(result.targetMetricValue, 0.30)
    }

    func testExperimentFCheckpointSerializationEquivalence() {
        let suite = Phase22SanitySuite()
        let result = suite.runExperimentF()
        XCTAssertTrue(result.passed, "Experiment F failed: \(result.details)")
        XCTAssertLessThan(result.targetMetricValue, 1e-5)
    }

    func testOptimizerComparisonUnifiedArchitecture() {
        let storeTrain = URL(fileURLWithPath: "Datasets/corpus_store/train")
        let hasLocalStore = ((try? FileManager.default.contentsOfDirectory(atPath: storeTrain.path))?.isEmpty == false)
        let baseURL = URL(fileURLWithPath: hasLocalStore ? "Datasets/corpus_store" : "Datasets/sample")
        let streamer = PFRealCorpusStreamer(baseDirectory: baseURL)
        let engine = OptimizerComparisonEngine()
        let res = engine.compareOptimizersOnUnifiedArchitecture(streamer: streamer, steps: 5, learningRate: 4e-4, chunkSize: 64)
        print(">>> [OPTIMIZER CALIBRATION TEST] Cosine Similarity: \(res.cosineSimilarity) | RelL2Diff: \(res.relativeL2Diff) | AdamW Loss: \(res.adamw.finalLoss) | Metal Loss: \(res.metalQuantized.finalLoss)")
        XCTAssertGreaterThan(res.adamw.sustainedThroughputBytesPerSec, 0.0)
        XCTAssertGreaterThan(res.metalQuantized.sustainedThroughputBytesPerSec, 0.0)
        XCTAssertGreaterThan(res.cosineSimilarity, 0.90, "AdamW and PFMetalOptimizerV2 updates must achieve high cosine similarity >= 0.90, got \(res.cosineSimilarity)")
        XCTAssertLessThan(res.relativeL2Diff, 0.35, "Relative L2 difference must be < 0.35, got \(res.relativeL2Diff)")
    }
}
