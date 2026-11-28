import XCTest
import MLX
import MLXRandom
@testable import PFNeural
@testable import PFCore

final class Phase14Parallel500MTests: XCTestCase {

    func testParallelState500MParameterCountAndDeviation() {
        // Architecture specifications:
        // L = 24 layers, D_in = 1536, D_state = 3456, Vocab = 264
        // Target: 500,000,000 +/- 5% ([475M, 525M])
        let model = PFParallelState500M(vocabSize: 264, inputDim: 1536, stateDim: 3456, numLayers: 24)
        let totalParams = model.parameterCount

        XCTAssertEqual(totalParams, 510_778_632, "Exact parameter count must match theoretical derivation")
        let deviation = Double(totalParams - 500_000_000) / 500_000_000.0
        XCTAssertLessThan(abs(deviation), 0.05, "Deviation must be within +/- 5% of 500M")
        XCTAssertGreaterThan(model.weightMemoryGB, 1.8, "Weight memory must be approx 1.9-2.1 GB")
    }

    func testSingleLayerStepVsScanEquivalence() {
        let layer = ParallelStateLayer500M(inputDim: 64, stateDim: 128)
        let B = 1
        let T = 4
        let xSeq = MLXRandom.normal([B, T, 64])

        // Scan pass
        let (scanOutputs, finalScanState) = layer.forwardScan(xSeq: xSeq)
        eval(scanOutputs, finalScanState)

        // Incremental step pass
        var curState = MLXArray.zeros([B, 128])
        var stepOutputs = [MLXArray]()
        for t in 0..<T {
            let x_t = xSeq[0..., t, 0...]
            let (out_t, nextS) = layer.step(x: x_t, state: curState)
            eval(out_t, nextS)
            curState = nextS
            stepOutputs.append(expandedDimensions(out_t, axis: 1))
        }
        let allStepOut = concatenated(stepOutputs, axis: 1)
        eval(allStepOut)

        let diff = (scanOutputs - allStepOut).abs().max().item(Float.self)
        XCTAssertLessThan(diff, 5e-3, "Step and scan execution must be numerically equivalent")
    }

    func testBounded500MPilotStep() {
        // Verify bounded execution on physical Metal GPU
        let model = PFParallelState500M(vocabSize: 264, inputDim: 1536, stateDim: 3456, numLayers: 2) // 2-layer slice for fast test
        let token = MLXArray([Int32(65)]).reshaped([1, 1])
        let initStates = [MLXArray.zeros([1, 3456]), MLXArray.zeros([1, 3456])]
        let (logits, nextStates) = model.step(token: token, states: initStates)
        eval(logits, nextStates[0], nextStates[1])

        XCTAssertEqual(logits.shape, [1, 264])
        XCTAssertEqual(nextStates.count, 2)
        XCTAssertFalse(logits.sum().item(Float.self).isNaN)
    }
}
