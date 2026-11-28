import XCTest
import MLX
import PFCore
import PFByteEngine
@testable import PFNeural

final class Phase10UnifiedStateTests: XCTestCase {
    func testUnifiedStateParameterCountAndSparsity() {
        let model = PFUnifiedState(
            vocabSize: 264,
            embeddingDim: 128,
            hiddenDim: 240,
            memoryDim: 160,
            numExperts: 4,
            topK: 1,
            ablationMode: .fullUnified
        )

        let totalP = model.totalTrainableParameters
        let activeP = model.activeParametersPerEvent

        // Total parameters should be around 1.0M - 1.2M
        XCTAssertGreaterThan(totalP, 800_000)
        XCTAssertLessThan(totalP, 1_400_000)

        // Active parameters must be strictly less than total parameters due to Top-1 routing
        XCTAssertLessThan(activeP, totalP)
        let sparsity = 1.0 - (Double(activeP) / Double(totalP))
        XCTAssertGreaterThan(sparsity, 0.35, "Dynamic parameter savings should exceed 35% with Top-1 expert selection")
    }

    func testUnifiedStateIncrementalStep() {
        let model = PFUnifiedState(
            vocabSize: 264,
            embeddingDim: 64,
            hiddenDim: 96,
            memoryDim: 64,
            numExperts: 4,
            topK: 1,
            ablationMode: .fullUnified
        )

        var state = model.createInitialState()
        let (logits, activeExperts, bProb) = model.step(token: 65, state: &state)
        eval(logits, state.byteState, state.macroState, state.memoryState)

        XCTAssertEqual(logits.shape, [1, 264])
        XCTAssertEqual(activeExperts.count, 1)
        XCTAssertGreaterThanOrEqual(bProb, 0.0)
        XCTAssertLessThanOrEqual(bProb, 1.0)
    }

    func testUnifiedStateSequenceForwardAndAblations() {
        let modes: [UnifiedAblationMode] = [.fullUnified, .noRouting, .noAdaptiveRepresentation, .noSelectiveMemory]
        let tokens = MLXArray([Int32(65), Int32(66), Int32(67), Int32(68)]).reshaped([1, 4])

        for mode in modes {
            let model = PFUnifiedState(
                vocabSize: 264,
                embeddingDim: 64,
                hiddenDim: 96,
                memoryDim: 64,
                numExperts: 4,
                topK: 1,
                ablationMode: mode
            )

            let (logits, finalState, auxLoss, compRatio) = model.forwardSequence(tokens: tokens)
            eval(logits, auxLoss)

            XCTAssertEqual(logits.shape, [1, 4, 264], "Mode \(mode) should produce [1, 4, 264] logits")
            XCTAssertGreaterThanOrEqual(compRatio, 1.0)
            XCTAssertFalse(auxLoss.item(Float.self).isNaN)
        }
    }
}
