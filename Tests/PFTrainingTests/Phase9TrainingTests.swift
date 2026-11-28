import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFTraining

final class Phase9TrainingTests: XCTestCase {

    func testPFParallelStateTrainerStep() {
        let model = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 96)
        let trainer = ParallelStateTrainer(model: model, config: TrainingConfiguration(learningRate: 0.01))

        let B = 2
        let T = 16
        let tokens = [Int32](repeating: 65, count: B * T)
        let inp = MLXArray(tokens).reshaped([B, T])
        let tgt = MLXArray(tokens.map { $0 + 1 }).reshaped([B, T])

        var state: MLXArray? = nil
        let (loss0, _) = trainer.trainStep(inputs: inp, targets: tgt, state: &state)
        XCTAssertGreaterThan(loss0, 0.0)
        XCTAssertFalse(loss0.isNaN)
        XCTAssertFalse(loss0.isInfinite)

        var lastLoss = loss0
        for _ in 0..<3 {
            let (stepL, updateN) = trainer.trainStep(inputs: inp, targets: tgt, state: &state)
            XCTAssertGreaterThan(updateN, 0.0, "Optimizer updates must change parameters")
            lastLoss = stepL
        }
        XCTAssertFalse(lastLoss.isNaN)
    }

    func testSelectiveMemoryAssociativeRecallDistances() {
        let validator = SelectiveMemoryValidator(embeddingDim: 48, hiddenDim: 64, vocabSize: 264)
        let distances = [16, 32, 64]
        let results = validator.evaluateDistances(distances: distances, examplesPerDistance: 3, seed: 42)

        XCTAssertEqual(results.count, 3)
        for r in results {
            XCTAssertGreaterThanOrEqual(r.byteAccuracy, 0.0)
            XCTAssertGreaterThan(r.stateRetentionRatio, 0.0)
            XCTAssertFalse(r.stateRetentionRatio.isNaN)
        }
    }
}
