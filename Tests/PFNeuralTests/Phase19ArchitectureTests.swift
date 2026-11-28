import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFNeural

final class Phase19ArchitectureTests: XCTestCase {

    override func setUp() {
        super.setUp()
        MLXRandom.seed(2029)
    }

    func testPFAdaptiveStateV3ParameterCount() {
        let model = PFAdaptiveStateV3(vocabSize: 264, embeddingDim: 352, fastDim: 128, midDim: 128, slowDim: 128, ultraDim: 128)
        let count = model.trainableParameterCount
        XCTAssertEqual(count, 1_175_692, "PFAdaptiveStateV3 must contain exactly 1,175,692 parameters, found \(count)")
        XCTAssertEqual(PFRTConfigID.pfrt1M_adaptive_v3.verifiedParameters, 1_175_692)
    }

    func testBillionParameterDeepStackedIdentity() {
        let config = PFRTConfigID.pfrt1B_parallel_dense
        XCTAssertEqual(config.verifiedParameters, 1_020_836_616)
        XCTAssertEqual(config.rawValue, "PFRT-1B-Parallel-Dense-27L")
        
        let layers = 27
        let inputDim = 2048
        let stateDim = 4608
        let vocab = 264
        
        // ParallelStateLayer1B contains wA, bA, wB, bB, wGate, bGate (each inputDim x stateDim + stateDim),
        // wProj, bProj (stateDim x inputDim + inputDim), lnGamma, lnBeta (each inputDim).
        let weightsPerLayer = 4 * (inputDim * stateDim) + 3 * stateDim + 3 * inputDim
        let totalWeights = layers * weightsPerLayer + 2 * (vocab * inputDim) + vocab
        XCTAssertEqual(totalWeights, 1_020_836_616, "27-layer configuration must match 1,020_836_616 exactly")
    }

    func testPFAdaptiveStateV3TimescaleBands() {
        let model = PFAdaptiveStateV3(vocabSize: 264, embeddingDim: 64, fastDim: 16, midDim: 16, slowDim: 16, ultraDim: 16)
        
        let (aFast, aMid, aSlow, aUltra) = model.effectiveRetentionFactors()
        eval(aFast, aMid, aSlow, aUltra)
        let fastVal: Float = aFast.mean().item(Float.self)
        let midVal: Float = aMid.mean().item(Float.self)
        let slowVal: Float = aSlow.mean().item(Float.self)
        let ultraVal: Float = aUltra.mean().item(Float.self)

        XCTAssertTrue(fastVal > 0.0 && fastVal < 1.0, "Fast retention must be in (0, 1), got \(fastVal)")
        XCTAssertTrue(midVal > 0.0 && midVal < 1.0, "Mid retention must be in (0, 1), got \(midVal)")
        XCTAssertTrue(slowVal > 0.0 && slowVal < 1.0, "Slow retention must be in (0, 1), got \(slowVal)")
        XCTAssertTrue(ultraVal > 0.0 && ultraVal < 1.0, "Ultra-slow retention must be in (0, 1), got \(ultraVal)")

        // Softplus decay parameters: r_fast = 1.5, r_mid = -0.5, r_slow = -2.1, r_ultra = -6.1
        // sp(r) decreases, so retention factor a = exp(-sp(r)) increases across bands:
        // fastVal < midVal < slowVal < ultraVal
        let fastLessThanMid: Bool = fastVal < midVal
        let midLessThanSlow: Bool = midVal < slowVal
        let slowLessThanUltra: Bool = slowVal < ultraVal
        XCTAssertTrue(fastLessThanMid, "Fast factor must be < Mid factor: \(fastVal) vs \(midVal)")
        XCTAssertTrue(midLessThanSlow, "Mid factor must be < Slow factor: \(midVal) vs \(slowVal)")
        XCTAssertTrue(slowLessThanUltra, "Slow factor must be < Ultra-slow factor: \(slowVal) vs \(ultraVal)")
    }

    func testPFAdaptiveStateV3StepVsScanEquivalence() {
        let model = PFAdaptiveStateV3(vocabSize: 264, embeddingDim: 32, fastDim: 16, midDim: 16, slowDim: 16, ultraDim: 16)
        let tokenIDs: [Int32] = [65, 66, 67, 68]
        let inArr = MLXArray(tokenIDs).reshaped([1, tokenIDs.count])

        let (scanLogits, scanFinalState) = model.forwardParallelScan(tokens: inArr)
        eval(scanLogits, scanFinalState.fastState, scanFinalState.midState, scanFinalState.slowState, scanFinalState.ultraState)

        var curState = model.initialRecurrentState(batchSize: 1)
        var stepLogitList = [MLXArray]()
        for tok in tokenIDs {
            let (nextS, logit) = model.step(token: Int(tok), previousState: curState)
            eval(nextS.fastState, nextS.midState, nextS.slowState, nextS.ultraState, logit)
            curState = nextS
            stepLogitList.append(logit)
        }

        let stepFinalFast = curState.fastState.asArray(Float.self)
        let scanFinalFast = scanFinalState.fastState.asArray(Float.self)

        for i in 0..<stepFinalFast.count {
            XCTAssertLessThan(abs(stepFinalFast[i] - scanFinalFast[i]), 1e-3,
                              "Step and Scan fast states must be equivalent at index \(i)")
        }
    }

    func testSelectiveWriteGating() {
        let model = PFAdaptiveStateV3(vocabSize: 264, embeddingDim: 32, fastDim: 16, midDim: 16, slowDim: 16, ultraDim: 16)
        let dummyInput = MLXRandom.normal([1, 4, 32])
        let (gSlow, gUltra) = model.computeWriteGates(embedded: dummyInput)
        eval(gSlow, gUltra)
        
        let slowGates = gSlow.asArray(Float.self)
        let ultraGates = gUltra.asArray(Float.self)
        
        for g in slowGates {
            XCTAssertTrue(g >= 0.0 && g <= 1.0, "Slow gate must be in [0, 1], got \(g)")
        }
        for g in ultraGates {
            XCTAssertTrue(g >= 0.0 && g <= 1.0, "Ultra-slow gate must be in [0, 1], got \(g)")
        }
    }
}
