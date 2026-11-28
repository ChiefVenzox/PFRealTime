import XCTest
import MLX
import PFCore
import PFByteEngine
@testable import PFNeural

final class Phase11AccelerationTests: XCTestCase {
    func testUnifiedStateAblationSparsityAccounting() {
        // Verify full unified architecture with Top-1 routing has dynamic sparsity
        let fullModel = PFUnifiedState(
            vocabSize: 264,
            embeddingDim: 128,
            hiddenDim: 240,
            memoryDim: 160,
            numExperts: 4,
            topK: 1,
            ablationMode: .fullUnified
        )
        let fullTotal = fullModel.totalTrainableParameters
        let fullActive = fullModel.activeParametersPerEvent
        XCTAssertLessThan(fullActive, fullTotal)
        let fullSparsity = 1.0 - (Double(fullActive) / Double(fullTotal))
        XCTAssertGreaterThan(fullSparsity, 0.35, "Full unified state should exhibit >35% dynamic sparsity with Top-1")

        // Verify noRouting ablation correctly reports 0.0% dynamic sparsity (active == total)
        let noRoutingModel = PFUnifiedState(
            vocabSize: 264,
            embeddingDim: 128,
            hiddenDim: 240,
            memoryDim: 160,
            numExperts: 4,
            topK: 1,
            ablationMode: .noRouting
        )
        XCTAssertEqual(noRoutingModel.activeParametersPerEvent, noRoutingModel.totalTrainableParameters,
                       "noRouting baseline must register active == total parameters (0.0% dynamic sparsity)")

        // Verify pureParallelBaseline ablation correctly reports 0.0% dynamic sparsity
        let pureModel = PFUnifiedState(
            vocabSize: 264,
            embeddingDim: 128,
            hiddenDim: 240,
            memoryDim: 160,
            numExperts: 4,
            topK: 1,
            ablationMode: .pureParallelBaseline
        )
        XCTAssertEqual(pureModel.activeParametersPerEvent, pureModel.totalTrainableParameters,
                       "pureParallelBaseline must register active == total parameters (0.0% dynamic sparsity)")
    }

    func testPFRT50MExactParameterCount() {
        // Verify exact PFRT-50M parameter count on instantiated model
        let m50M = PFRealTimeModel(profile: .pfrt50M, temporalEnabled: false)
        let params = m50M.trainableParameterCount
        XCTAssertEqual(params, 50_407_016, "PFRT-50M configuration must equal exactly 50,407,016 parameters")
    }

    func testUnifiedStateAcceleratedSequenceForward() {
        let model = PFUnifiedState(
            vocabSize: 264,
            embeddingDim: 64,
            hiddenDim: 96,
            memoryDim: 64,
            numExperts: 4,
            topK: 1,
            ablationMode: .fullUnified
        )

        let tokens = MLXArray([Int32(65), Int32(66), Int32(67), Int32(68), Int32(69), Int32(70)]).reshaped([1, 6])
        let (logits, finalState, auxLoss, compRatio) = model.forwardSequence(tokens: tokens)
        eval(logits, auxLoss)

        XCTAssertEqual(logits.shape, [1, 6, 264])
        XCTAssertFalse(auxLoss.item(Float.self).isNaN)
        XCTAssertGreaterThanOrEqual(compRatio, 1.0)
        XCTAssertEqual(finalState.expertStates.count, 4)
    }
}
