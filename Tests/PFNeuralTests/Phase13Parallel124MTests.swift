import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural

final class Phase13Parallel124MTests: XCTestCase {

    func testPFParallelState124MParameterCount() {
        let model = PFParallelState124M(
            vocabSize: 264,
            embeddingDim: 1024,
            stateDim: 2560,
            numLayers: 12
        )

        let params = model.totalTrainableParameters
        // Expected: 126,499,080 parameters (+2.015% of 124M, within ±5% tolerance: [117.8M, 130.2M])
        XCTAssertGreaterThan(params, 117_800_000, "124M profile must exceed 117.8M parameters")
        XCTAssertLessThan(params, 130_200_000, "124M profile must be under 130.2M parameters")
        XCTAssertEqual(params, 126_499_080, "Exact 124M parameter count: 126,499,080")
    }

    func testPFParallelState124MForwardStepAndScan() {
        let model = PFParallelState124M(
            vocabSize: 264,
            embeddingDim: 64, // Micro configuration for unit test speed
            stateDim: 128,
            numLayers: 2
        )

        var states = model.createInitialState(batchSize: 1)
        XCTAssertEqual(states.count, 2)

        // Single step test
        let token = 65 // 'A'
        let logits = model.step(token: token, states: &states)
        eval(logits)
        XCTAssertEqual(logits.shape, [1, 264])

        // Sequence forward scan test
        let seq = MLXArray([Int32(65), Int32(66), Int32(67), Int32(68)]).reshaped([1, 4])
        let (scanLogits, finalS) = model.forwardParallelScan(tokens: seq)
        eval(scanLogits)
        for s in finalS { eval(s) }

        XCTAssertEqual(scanLogits.shape, [1, 4, 264])
        XCTAssertEqual(finalS.count, 2)
        XCTAssertEqual(finalS[0].shape, [1, 128])
    }
}
