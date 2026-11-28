import XCTest
import MLX
import PFCore
import PFByteEngine
import PFNeural

final class Phase15ArchitectureTests: XCTestCase {
    func testPFAdaptiveMatrixMemoryV2ShapesAndRetrieval() {
        let mem = PFAdaptiveMatrixMemoryV2(inputDim: 64, numHeads: 4, keyDim: 16, valueDim: 16)
        XCTAssertEqual(mem.stateByteSize, 4 * 16 * 16 * 4) // 4096 bytes

        let x = MLXRandom.normal([1, 64])
        let initM = mem.initialMatrixState()
        let (outH, nextM, wGate, rGate) = mem.step(x: x, previousMatrixState: initM)
        eval(outH, nextM, wGate, rGate)

        XCTAssertEqual(outH.shape, [1, 64])
        XCTAssertEqual(nextM.shape, [4, 16, 16])
        XCTAssertEqual(wGate.shape, [4])
        XCTAssertEqual(rGate.shape, [4])
    }

    func testPFParallelState1BParameterCount() {
        let model1B = PFParallelState1B(vocabSize: 264, embeddingDim: 2048, stateDim: 4608, numLayers: 27)
        let count = model1B.trainableParameterCount
        XCTAssertEqual(count, 1_020_836_616, "1B architecture must register 1,020,836,616 parameters")

        let target = 1_000_000_000.0
        let diffPct = abs(Double(count) - target) / target * 100.0
        XCTAssertLessThan(diffPct, 5.0, "Parameter count deviation must be within ±5%, got \(diffPct)%")
    }

    func testPFUnifiedStateV3InstrumentationAndSparsity() {
        let model = PFUnifiedStateV3(embeddingDim: 64, hiddenDim: 64, numExperts: 4, topK: 1, ablationMode: .fullUnifiedV3)
        let bState = MLXArray.zeros([1, 64])
        let mState = MLXArray.zeros([1, 64])
        let eStates = (0..<4).map { _ in MLXArray.zeros([1, 64]) }
        let matState = model.matrixMemory.initialMatrixState()

        let (logits, _, _, nextE, _) = model.step(token: 65, byteState: bState, macroState: mState, expertStates: eStates, matrixState: matState)
        eval(logits)

        XCTAssertEqual(logits.shape, [1, 264])
        XCTAssertEqual(model.stats.totalSteps, 1)
        XCTAssertEqual(model.stats.executedMatrixMultiplications, 4)
        XCTAssertEqual(model.stats.bypassedMatrixMultiplications, 12)
        XCTAssertEqual(model.stats.sparsityRatio, 0.75, accuracy: 1e-4) // 75% compute saved
    }
}
