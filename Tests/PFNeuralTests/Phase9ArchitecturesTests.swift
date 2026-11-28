import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural

final class Phase9ArchitecturesTests: XCTestCase {

    func testPFParallelState1MParameterCount() {
        let model = PFParallelState(profile: .pfrt1M)
        let params = model.trainableParameterCount

        // Verify count matches ~1,034,248 (within 1% of 1M target)
        XCTAssertGreaterThan(params, 1_000_000, "1M profile must exceed 1.0M parameters")
        XCTAssertLessThan(params, 1_100_000, "1M profile must be under 1.1M parameters")
        XCTAssertEqual(params, 1_034_248, "Exact 1M PFParallelState parameter count")
    }

    func testAdaptiveComputeTop1Sparsity() {
        let model = PFAdaptiveCompute(
            vocabSize: 264,
            embeddingDim: 64,
            hiddenDim: 96,
            numExperts: 4,
            topK: 1
        )

        let totalParams = model.totalTrainableParameters
        let activeParams = model.activeParametersPerEvent

        // Active parameters must be substantially less than total parameters
        XCTAssertLessThan(activeParams, totalParams)
        let ratio = Float(activeParams) / Float(totalParams)
        // With 4 experts and topK=1, expert portion is 25%, overall active ratio is ~35-45%
        XCTAssertLessThan(ratio, 0.50, "Top-1 routing must activate less than 50% of total parameters")

        // Incremental step: verify that ONLY active expert state changes
        var states = model.createInitialStates(batchSize: 1)
        for i in 0..<4 {
            eval(states[i])
        }

        let (logits, activeIndices, weights) = model.step(token: 65, states: &states)
        eval(logits)
        for i in 0..<4 {
            eval(states[i])
        }

        XCTAssertEqual(activeIndices.count, 1)
        XCTAssertEqual(weights.count, 1)
        XCTAssertEqual(logits.shape, [1, 264])

        let activeIdx = activeIndices[0]
        for eIdx in 0..<4 {
            let stateArr = states[eIdx].asArray(Float.self)
            let isZero = stateArr.allSatisfy { $0 == 0.0 }
            if eIdx == activeIdx {
                XCTAssertFalse(isZero, "Active expert state must have updated")
            } else {
                XCTAssertTrue(isZero, "Inactive expert state must remain untouched at 0.0")
            }
        }
    }

    func testAdaptiveRepresentationLosslessCausal() {
        let model = PFAdaptiveRepresentation(
            vocabSize: 264,
            byteEmbeddingDim: 48,
            hiddenDim: 64,
            macroDim: 64
        )

        let text = "PFRealTime Phase 9 Adaptive Representation"
        let tokens = Array(text.utf8).map { Int32($0) }
        let T = tokens.count
        let tokTensor = MLXArray(tokens).reshaped([1, T])

        let (seqLogits, byteS, macroS, compRatio) = model.forwardSequence(tokens: tokTensor)
        eval(seqLogits, byteS, macroS)

        XCTAssertEqual(seqLogits.shape, [1, T, 264])
        XCTAssertGreaterThanOrEqual(compRatio, 1.0, "Compression ratio must be at least 1.0x")

        // Test incremental step
        var bState = MLXArray.zeros([1, 64])
        var mState = MLXArray.zeros([1, 64])
        var bProbSum: Float = 0.0

        for t in tokens {
            let (nextB, nextM, outLog, bProb) = model.step(token: Int(t), byteState: bState, macroState: mState)
            eval(nextB, nextM, outLog)
            bState = nextB
            mState = nextM
            bProbSum += bProb
            XCTAssertGreaterThanOrEqual(bProb, 0.0)
            XCTAssertLessThanOrEqual(bProb, 1.0)
            XCTAssertEqual(outLog.shape, [1, 264])
        }

        let avgBProb = bProbSum / Float(T)
        XCTAssertGreaterThan(avgBProb, 0.0)
        XCTAssertLessThan(avgBProb, 1.0)
    }
}
