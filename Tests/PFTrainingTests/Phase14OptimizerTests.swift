import XCTest
import MLX
import MLXRandom
@testable import PFTraining
@testable import PFCore

final class Phase14OptimizerTests: XCTestCase {

    func testSingleStepQuantizedUpdateAndMemoryReduction() {
        let opt = PFMemoryOptimizer(learningRate: 1e-3, blockSize: 256)
        var params: [String: MLXArray] = [
            "weight": MLXRandom.normal([128, 128]),
            "bias": MLXArray.zeros([128])
        ]
        let grads: [String: MLXArray] = [
            "weight": MLXRandom.normal([128, 128]) * 0.01,
            "bias": MLXRandom.normal([128]) * 0.01
        ]

        let metrics = opt.compareUpdateWithFP32(parameters: params, gradients: grads)
        XCTAssertGreaterThan(metrics.cosineSimilarity, 0.999, "Cosine similarity should exceed 0.999 on single step")
        XCTAssertLessThan(metrics.relativeL2Error, 0.02, "Relative L2 error should be under 2% on single step")
        XCTAssertGreaterThan(metrics.memoryReductionPercentage, 70.0, "Optimizer state memory reduction should exceed 70%")
    }

    func testMultiStepStabilityOver100Steps() {
        let opt = PFMemoryOptimizer(learningRate: 1e-3, blockSize: 256)
        let params: [String: MLXArray] = [
            "w1": MLXRandom.normal([64, 64]),
            "b1": MLXArray.zeros([64])
        ]

        let stability = opt.compareMultiStepWithFP32(initialParameters: params, steps: 100)
        XCTAssertTrue(stability.isNumericallyStable, "Quantized optimizer must remain stable over 100 steps")
        XCTAssertGreaterThan(stability.finalCosineSimilarity, 0.99, "Cosine similarity should remain > 0.99 after 100 steps")
        XCTAssertFalse(stability.maxParameterDivergence.isNaN, "Parameter divergence must not be NaN")
    }
}
