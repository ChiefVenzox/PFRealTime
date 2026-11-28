import XCTest
import MLX
import PFCore
import PFByteEngine
import PFNeural
@testable import PFTraining

final class Phase11MemoryTests: XCTestCase {
    func testSelectiveMemoryContrastiveGateSeparation() {
        let validator = SelectiveMemoryValidator(embeddingDim: 64, hiddenDim: 96, vocabSize: 264)
        // Run short 15-step contrastive training
        let lossHistory = validator.train(numSteps: 15, learningRate: 0.01, retentionRegWeight: 2.5, seed: 42)
        XCTAssertEqual(lossHistory.count, 15)
        for l in lossHistory {
            XCTAssertFalse(l.isNaN)
        }

        let metrics = validator.evaluateDistances(distances: [16, 32], examplesPerDistance: 2, seed: 42)
        XCTAssertEqual(metrics.count, 2)
        for m in metrics {
            XCTAssertFalse(m.exactMatchAccuracy.isNaN)
            XCTAssertFalse(m.byteAccuracy.isNaN)
            // Verify key write gate is strictly higher than distractor write gate
            XCTAssertGreaterThan(m.meanWriteGateKey, m.meanWriteGateDistractor,
                                 "Key tokens must receive higher write gate allocation than distractor tokens")
        }
    }
}
