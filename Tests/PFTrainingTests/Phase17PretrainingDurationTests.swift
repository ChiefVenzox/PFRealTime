import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFNeural
@testable import PFTraining

final class Phase17PretrainingDurationTests: XCTestCase {

    func testLongDurationSchedulerContinuity() {
        let model = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 64)
        // Configure for a 1,000-step horizon (e.g. multi-hour target)
        let config = PretrainingConfiguration(
            learningRate: 1e-3,
            minLearningRate: 1e-5,
            warmupSteps: 50,
            maxSteps: 100,
            targetTotalSteps: 1_000
        )
        let engine = PFPretrainingEngine(model: model, config: config)

        // At step 25 (warmup halfway)
        let lr25 = engine.computeScheduledLR(step: 25)
        XCTAssertGreaterThan(lr25, 1e-5)
        XCTAssertLessThan(lr25, 1e-3)

        // At step 50 (warmup peak)
        let lr50 = engine.computeScheduledLR(step: 50)
        XCTAssertEqual(lr50, 1e-3, accuracy: 1e-6)

        // At step 60 (Crucial Phase 16 audit check: MUST NOT collapse to minLearningRate!)
        let lr60 = engine.computeScheduledLR(step: 60)
        XCTAssertGreaterThan(lr60, 5e-4, "LR at step 60 must stay high on 1,000-step target, NOT prematurely collapse!")

        // At step 500 (halfway through decay)
        let lr500 = engine.computeScheduledLR(step: 500)
        XCTAssertGreaterThan(lr500, 1e-4)

        // At step 1000 (end of decay)
        let lr1000 = engine.computeScheduledLR(step: 1000)
        XCTAssertEqual(lr1000, 1e-5, accuracy: 1e-6)
    }

    func testDurationBasedContinuousTraining() {
        let model = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 64)
        let config = PretrainingConfiguration(
            batchSize: 1,
            sequenceLength: 16,
            learningRate: 1e-3,
            warmupSteps: 5,
            targetTotalSteps: 50
        )
        let engine = PFPretrainingEngine(model: model, config: config)

        let dummyTokens = [Int](repeating: 65, count: 500)
        let targetDuration: TimeInterval = 0.35 // 350 ms

        let (totalDur, lastLoss, procBytes, steps) = engine.trainContinuous(
            corpusTokens: dummyTokens,
            stopCondition: .duration(targetDuration)
        )

        XCTAssertGreaterThanOrEqual(totalDur, targetDuration * 0.90, "Should run until duration target is reached.")
        XCTAssertGreaterThan(steps, 0)
        XCTAssertGreaterThan(procBytes, 0)
        XCTAssertFalse(lastLoss.isNaN)
    }
}
