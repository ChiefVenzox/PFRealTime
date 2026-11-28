import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFNeural

final class Phase18ArchitectureTests: XCTestCase {

    override func setUp() {
        super.setUp()
        MLXRandom.seed(2028)
    }

    func testAdaptiveStateV2ParameterCount() {
        let model = PFAdaptiveStateV2(vocabSize: 264, embeddingDim: 352, fastDim: 170, midDim: 170, slowDim: 172)
        let count = model.trainableParameterCount
        XCTAssertEqual(count, 1_093_447, "PFAdaptiveStateV2 must contain exactly 1,093,447 parameters, found \(count)")
        XCTAssertEqual(PFRTConfigID.pfrt1M_adaptive_v2.verifiedParameters, 1_093_447)
    }

    func testHierarchicalComputeV2ParameterCount() {
        let model = PFHierarchicalComputeV2(vocabSize: 264, byteDim: 128, midDim: 256, macroDim: 512)
        let count = model.trainableParameterCount
        XCTAssertEqual(count, 1_188_489, "PFHierarchicalComputeV2 must contain exactly 1,188,489 parameters, found \(count)")
        XCTAssertEqual(PFRTConfigID.pfrt1M_hierarchical_v2.verifiedParameters, 1_188_489)
    }

    func testSoftplusRetentionBounds() {
        let rValues: [Float] = [-10.0, -3.5, -0.9, 0.0, 1.0, 5.0, 10.0]
        for r in rValues {
            let sp = log(1.0 + exp(r))
            let a = exp(-sp)
            let halfLife = log(2.0) / sp

            XCTAssertTrue(a > 0.0 && a < 1.0, "Retention factor must strictly reside in (0, 1), got \(a) for r=\(r)")
            XCTAssertTrue(halfLife > 0.0, "Half-life must be strictly positive, got \(halfLife) for r=\(r)")
        }
    }

    func testAdaptiveStateV2StepVsScanEquivalence() {
        let model = PFAdaptiveStateV2(vocabSize: 264, embeddingDim: 64, fastDim: 32, midDim: 32, slowDim: 32)
        let tokenIDs: [Int32] = [65, 66, 67, 68]
        let inArr = MLXArray(tokenIDs).reshaped([1, tokenIDs.count])

        let (scanLogits, scanFinalState) = model.forwardParallelScan(tokens: inArr)
        eval(scanLogits, scanFinalState.fastState, scanFinalState.midState, scanFinalState.slowState)

        var curState = model.initialRecurrentState(batchSize: 1)
        var stepLogitList = [MLXArray]()
        for tok in tokenIDs {
            let (nextS, logit) = model.step(token: Int(tok), previousState: curState)
            eval(nextS.fastState, nextS.midState, nextS.slowState, logit)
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

    func testHierarchicalComputeV2ForwardInvariants() {
        let model = PFHierarchicalComputeV2(vocabSize: 264, byteDim: 32, midDim: 64, macroDim: 128)
        let tokens = MLXArray([Int32(72), Int32(101), Int32(108), Int32(108), Int32(111)]).reshaped([1, 5])

        let (logits, finalState, boundProbs) = model.forwardParallelScan(tokens: tokens)
        eval(logits, finalState.byteState, finalState.midState, finalState.macroState, boundProbs)

        XCTAssertEqual(logits.shape, [1, 5, 264], "Logits shape must match [B, T, V]")
        XCTAssertEqual(boundProbs.shape, [1, 5, 1], "Boundary probabilities shape must match [B, T, 1]")
        XCTAssertEqual(finalState.byteState.shape, [1, 32])
        XCTAssertEqual(finalState.midState.shape, [1, 64])
        XCTAssertEqual(finalState.macroState.shape, [1, 128])

        let pArr = boundProbs.asArray(Float.self)
        for p in pArr {
            XCTAssertTrue(p >= 0.0 && p <= 1.0, "Boundary probability must be in [0, 1]")
        }
    }
}
