import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFNeural

final class Phase17AdaptiveStateTests: XCTestCase {

    func testAdaptiveStateParameterCount() {
        let model = PFAdaptiveState(vocabSize: 264, embeddingDim: 352, fastDim: 170, midDim: 170, slowDim: 172)
        let count = model.trainableParameterCount
        XCTAssertEqual(count, 1_035_307, "PFAdaptiveState parameter count must exactly equal 1,035,307.")
        XCTAssertEqual(PFRTConfigID.pfrt1M_adaptive_state.verifiedParameters, 1_035_307)
    }

    func testAdaptiveStateStepVersusParallelScanEquivalence() {
        MLXRandom.seed(2027)
        let model = PFAdaptiveState(vocabSize: 264, embeddingDim: 128, fastDim: 64, midDim: 64, slowDim: 64)

        let tokens = [72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100] // "Hello World"
        let tokArr = MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count])

        // Parallel scan
        let (scanLogits, _) = model.forwardParallelScan(tokens: tokArr)
        eval(scanLogits)

        // Step by step
        var curS = model.initialRecurrentState(batchSize: 1)
        var stepLogitsList = [MLXArray]()
        for t in tokens {
            let (nextS, l) = model.step(token: t, previousState: curS)
            curS = nextS
            stepLogitsList.append(l)
        }

        // Compare last step logits
        let lastScanLogits = scanLogits[0, tokens.count - 1, 0...]
        let lastStepLogits = stepLogitsList.last![0...]
        eval(lastScanLogits, lastStepLogits)

        let maxDiff = (abs(lastScanLogits - lastStepLogits)).max().item(Float.self)
        XCTAssertLessThan(maxDiff, 2e-3, "Sequential step and parallel scan must be numerically equivalent (diff: \(maxDiff)).")
    }

    func testHierarchicalComputeFLOPAccounting() {
        MLXRandom.seed(2027)
        let hier = PFHierarchicalCompute(vocabSize: 264, byteDim: 64, macroDim: 128)
        let count = hier.trainableParameterCount
        XCTAssertGreaterThan(count, 50_000)

        var curS = hier.initialRecurrentState()
        let testString = "Neural learning advancement in PFRealTime."
        let bytes = Array(testString.utf8).map { Int($0) }

        var triggeredCount = 0
        for b in bytes {
            let (nextS, _, didTrig) = hier.step(token: b, previousState: curS)
            curS = nextS
            if didTrig { triggeredCount += 1 }
        }

        XCTAssertGreaterThan(triggeredCount, 0, "Macro trigger should fire on whitespace/punctuation boundaries.")
        XCTAssertGreaterThan(hier.executedFLOPs, 0.0)
        XCTAssertGreaterThan(hier.bypassedFLOPs, 0.0, "Hierarchical compute should bypass high-level FLOPs on intermediate bytes.")
        XCTAssertGreaterThan(hier.trueFLOPReductionRatio, 0.10, "Should achieve measurable FLOP reduction.")
    }
}
