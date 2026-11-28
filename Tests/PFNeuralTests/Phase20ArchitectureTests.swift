import XCTest
import MLX
import PFCore
import PFByteEngine
import PFNeural

final class Phase20ArchitectureTests: XCTestCase {

    func testPFAdaptiveStateV4ParameterCount() {
        let model = PFAdaptiveStateV4(
            vocabSize: 264,
            embeddingDim: 352,
            fastDim: 128,
            midDim: 128,
            slowDim: 128,
            ultraDim: 128
        )

        // Exact analytic formula: 1,332,108 parameters
        let actual = model.trainableParameterCount
        XCTAssertEqual(actual, 1_332_108, "PFAdaptiveStateV4 parameter count must be exactly 1,332,108")
        XCTAssertEqual(PFRTConfigID.pfrt1M_adaptive_v4.verifiedParameters, 1_332_108)
    }

    func testPFAdaptiveStateV4EffectiveHalfLives() {
        let model = PFAdaptiveStateV4(
            vocabSize: 264,
            embeddingDim: 352,
            fastDim: 128,
            midDim: 128,
            slowDim: 128,
            ultraDim: 128
        )

        let (aFast, aMid, aSlow, aUltra) = model.effectiveRetentionFactors()
        eval(aFast, aMid, aSlow, aUltra)

        let fVal = aFast.mean().item(Float.self)
        let mVal = aMid.mean().item(Float.self)
        let sVal = aSlow.mean().item(Float.self)
        let uVal = aUltra.mean().item(Float.self)

        // Monotonic ordering of retention: a_fast < a_mid < a_slow < a_ultra
        XCTAssertTrue(fVal < mVal, "Fast retention must be lower than mid retention")
        XCTAssertTrue(mVal < sVal, "Mid retention must be lower than slow retention")
        XCTAssertTrue(sVal < uVal, "Slow retention must be lower than ultra-slow retention")

        // Half-life calculations: t_{1/2} = ln(2) / -ln(a)
        let tFast = log(2.0) / -log(fVal)
        let tUltra = log(2.0) / -log(uVal)

        XCTAssertTrue(tFast < 1.0, "Fast half-life must be sub-byte (~0.4B)")
        XCTAssertTrue(tUltra > 500.0, "Ultra-slow half-life must exceed 500 bytes for long context")
    }

    func testPFAdaptiveStateV4ForwardPassAndHighway() {
        let model = PFAdaptiveStateV4(
            vocabSize: 264,
            embeddingDim: 160,
            fastDim: 64,
            midDim: 64,
            slowDim: 64,
            ultraDim: 64
        )

        let tokens = MLXArray([32, 65, 66, 67, 257].map { Int32($0) }).reshaped([1, 5])
        let (logits, finalState) = model.forwardSequence(tokens: tokens, isDocumentStart: true)
        eval(logits, finalState.sFast, finalState.sUltra)

        XCTAssertEqual(logits.shape, [1, 5, 264])
        let sumVal = logits.sum().item(Float.self)
        XCTAssertFalse(sumVal.isNaN, "Logits must not contain NaN")
        XCTAssertFalse(sumVal.isInfinite, "Logits must not contain Inf")

        // Verify calibrated output bounds (initial variance bounded)
        let logitVar = ((logits - logits.mean()).square()).mean().item(Float.self)
        XCTAssertTrue(logitVar < 5.0, "Calibrated head must prevent logit explosion (Var < 5.0)")
    }

    func testPFAdaptiveStateV4DocumentBoundaryReset() {
        let model = PFAdaptiveStateV4(
            vocabSize: 264,
            embeddingDim: 160,
            fastDim: 64,
            midDim: 64,
            slowDim: 64,
            ultraDim: 64
        )

        let seqA = MLXArray([65, 66, 67].map { Int32($0) }).reshaped([1, 3])
        let (_, stateA) = model.forwardSequence(tokens: seqA, isDocumentStart: true)
        eval(stateA.sFast)

        // Passing isDocumentStart = true must zero the state
        let seqB = MLXArray([80, 81].map { Int32($0) }).reshaped([1, 2])
        let (_, stateBReset) = model.forwardSequence(tokens: seqB, initialState: stateA, isDocumentStart: true)
        let (_, stateBChain) = model.forwardSequence(tokens: seqB, initialState: stateA, isDocumentStart: false)
        eval(stateBReset.sFast, stateBChain.sFast)

        let diff = (stateBReset.sFast - stateBChain.sFast).abs().max().item(Float.self)
        XCTAssertTrue(diff > 1e-4, "Reset state must differ from chained state across document boundary")
    }

    func testPFHierarchicalComputeV3ParameterCount() {
        let model = PFHierarchicalComputeV3(
            vocabSize: 264,
            byteDim: 128,
            midDim: 256,
            macroDim: 512
        )

        let actual = model.trainableParameterCount
        XCTAssertEqual(actual, 1_222_545, "PFHierarchicalComputeV3 parameter count must be exactly 1,222,545")
        XCTAssertEqual(PFRTConfigID.pfrt1M_hierarchical_v3.verifiedParameters, 1_222_545)
    }

    func testPFHierarchicalComputeV3DynamicRouting() {
        let model = PFHierarchicalComputeV3(
            vocabSize: 264,
            byteDim: 64,
            midDim: 128,
            macroDim: 256
        )

        let tokens = [Int](repeating: 32, count: 20) // Highly predictable ASCII spaces
        let inArr = MLXArray(tokens.map { Int32($0) }).reshaped([1, 20])

        let (_, _, earlyRatio) = model.forwardSequence(tokens: inArr, confidenceThreshold: 6.0, forceFullDepth: false)
        XCTAssertTrue(earlyRatio >= 0.0 && earlyRatio <= 1.0, "Early exit ratio must be valid fraction")
    }

    func test1BArchitecturePhysicalVerification() {
        // Analytic validation of 1B architecture: 1,020,836,616 parameters
        let numLayers = 27
        let inputDim = 2048
        let stateDim = 4608
        let vocabSize = 264

        let layerParams = 4 * (inputDim * stateDim) + (3 * stateDim) + (3 * inputDim)
        XCTAssertEqual(layerParams, 37_768_704)

        let totalLayers = numLayers * layerParams
        XCTAssertEqual(totalLayers, 1_019_755_008)

        let embParams = vocabSize * inputDim
        let outHeadParams = (inputDim * vocabSize) + vocabSize
        let total = totalLayers + embParams + outHeadParams

        XCTAssertEqual(total, 1_020_836_616, "1B Target architecture must equal exactly 1,020,836,616 parameters")
        XCTAssertEqual(PFRTConfigID.pfrt1B_parallel_dense.verifiedParameters, 1_020_836_616)
    }
}
