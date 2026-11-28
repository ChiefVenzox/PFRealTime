import XCTest
import MLX
import MLXRandom
@testable import PFNeural
@testable import PFCore

final class Phase14UnifiedStateV2Tests: XCTestCase {

    func testHardSparseRouterTopK() {
        let router = HardSparseRouter(inputDim: 64, numExperts: 4, topK: 1)
        let x = MLXRandom.normal([1, 64])
        let (indices1, weights1, _) = router.route(x: x)
        XCTAssertEqual(indices1.count, 1, "Top-1 routing must return exactly 1 expert")
        XCTAssertEqual(weights1.count, 1)
        XCTAssertEqual(weights1[0], 1.0, accuracy: 1e-4)

        let router2 = HardSparseRouter(inputDim: 64, numExperts: 4, topK: 2)
        let (indices2, weights2, _) = router2.route(x: x)
        XCTAssertEqual(indices2.count, 2, "Top-2 routing must return exactly 2 experts")
        XCTAssertEqual(weights2.count, 2)
        let sumW = weights2.reduce(0.0, +)
        XCTAssertEqual(sumW, 1.0, accuracy: 1e-4)
    }

    func testGenuineExpertBypassStatePreservation() {
        let v2 = PFUnifiedStateV2(
            vocabSize: 264,
            embeddingDim: 64,
            hiddenDim: 64,
            keyDim: 16,
            valueDim: 16,
            numExperts: 4,
            topK: 1
        )

        let token = 70
        var expertStates = Array(repeating: MLXRandom.normal([1, 64]), count: 4)
        for i in 0..<4 { eval(expertStates[i]) }
        let memoryState = MLXArray.zeros([1, 16, 16])
        let bState = MLXArray.zeros([1, 64])
        let mState = MLXArray.zeros([1, 64])

        let (_, nextExpStates, _, _, _, selected, _) = v2.step(
            token: token,
            expertStates: expertStates,
            memoryState: memoryState,
            repByteState: bState,
            repMacroState: mState
        )
        for s in nextExpStates { eval(s) }

        XCTAssertEqual(selected.count, 1)
        let activeIdx = selected[0]

        for i in 0..<4 {
            if i != activeIdx {
                // Non-selected experts must be completely bypassed with ZERO state change!
                let diff = (nextExpStates[i] - expertStates[i]).abs().max().item(Float.self)
                XCTAssertEqual(diff, 0.0, accuracy: 1e-6, "Bypassed expert \(i) state must remain perfectly untouched")
            }
        }
    }

    func testAblationModesInstantiation() {
        let modes: [UnifiedV2AblationMode] = [
            .fullUnifiedV2,
            .noMatrixMemory,
            .noSparseRouting,
            .noAdaptiveRepresentation,
            .pureParallelBaseline
        ]

        for mode in modes {
            let model = PFUnifiedStateV2(
                vocabSize: 264,
                embeddingDim: 32,
                hiddenDim: 32,
                keyDim: 16,
                valueDim: 16,
                numExperts: 4,
                topK: 1,
                ablationMode: mode
            )
            XCTAssertGreaterThan(model.parameterCount, 0, "Model in mode \(mode.rawValue) must have registered parameters")

            let tokens = MLXArray([Int32(65), Int32(66), Int32(67)]).reshaped([1, 3])
            let (logits, _, _) = model.forward(tokens: tokens)
            eval(logits)
            XCTAssertEqual(logits.shape, [1, 3, 264])
        }
    }
}
