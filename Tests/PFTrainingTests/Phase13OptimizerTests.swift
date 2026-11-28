import XCTest
import MLX
@testable import PFCore
@testable import PFNeural
@testable import PFTraining

final class Phase13OptimizerTests: XCTestCase {

    /// 1. Multi-block size comparison: block sizes 64, 128, 256, 512
    /// All block sizes must achieve > 70% state memory reduction and > 0.999 cosine similarity.
    func testMultiBlockSizeMemoryAndAccuracyTradeoffs() {
        let blockSizes = [64, 128, 256, 512]
        let shape = [64, 64] // 4096 elements
        let initWeights = MLXRandom.normal(shape) * MLXArray(Float(0.02))
        let sampleGrad = MLXRandom.normal(shape) * MLXArray(Float(0.01))
        let params = ["weight": initWeights]
        let grads = ["weight": sampleGrad]

        for bs in blockSizes {
            let opt = PFMemoryOptimizer(blockSize: bs)
            let metrics = opt.compareUpdateWithFP32(parameters: params, gradients: grads)

            XCTAssertGreaterThan(metrics.cosineSimilarity, 0.999, "Block size \(bs) cosine similarity must exceed 0.999")
            XCTAssertLessThan(metrics.relativeL2Error, 0.05, "Block size \(bs) relative L2 error must be < 0.05")
            XCTAssertGreaterThan(metrics.memoryReductionPercentage, 70.0, "Block size \(bs) must achieve > 70% memory reduction")
        }
    }

    /// 2. Multi-step numerical stability across 50 consecutive optimization steps.
    func test50StepNumericalStabilityAgainstFP32() {
        let opt = PFMemoryOptimizer(learningRate: 1e-3, blockSize: 256)
        let shape = [32, 64] // 2048 elements
        let initWeights = MLXRandom.normal(shape) * MLXArray(Float(0.02))
        let params = ["layer.weight": initWeights]

        let stability = opt.compareMultiStepWithFP32(initialParameters: params, steps: 50)

        XCTAssertTrue(stability.isNumericallyStable, "PFMemoryOptimizer must maintain numerical stability over 50 steps")
        XCTAssertGreaterThan(stability.finalCosineSimilarity, 0.999, "Final cosine similarity after 50 steps must exceed 0.999")
        XCTAssertLessThan(stability.finalRelativeL2Error, 0.05, "Final relative L2 error after 50 steps must be < 0.05")
        XCTAssertFalse(stability.maxParameterDivergence.isNaN, "Max parameter divergence must not be NaN")
    }

    /// 3. Zero-scale and underflow handling.
    func testZeroScaleHandling() {
        let opt = PFMemoryOptimizer(blockSize: 128)
        let shape = [16, 16]
        let zeros = MLXArray.zeros(shape)
        let params = ["w": zeros]
        let zeroGrads = ["w": zeros]

        var qParams = params
        opt.update(parameters: &qParams, gradients: zeroGrads)
        eval(qParams["w"]!)

        let updated = qParams["w"]!.asArray(Float.self)
        for val in updated {
            XCTAssertFalse(val.isNaN, "Zero gradients must not produce NaN values")
            XCTAssertFalse(val.isInfinite, "Zero gradients must not produce Infinite values")
            XCTAssertEqual(val, 0.0, accuracy: 1e-7, "Zero gradients on zero weights must remain zero")
        }
    }
}
