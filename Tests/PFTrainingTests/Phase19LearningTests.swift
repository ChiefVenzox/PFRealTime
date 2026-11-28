import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFTraining

final class Phase19LearningTests: XCTestCase {

    override func setUp() {
        super.setUp()
        MLXRandom.seed(2029)
    }

    func testExactNLLAtZeroVariance() {
        let V = 264
        let zeroLogits = MLXArray.zeros([1, V])
        let target = MLXArray([Int32(99)]).reshaped([1, 1])

        let logProbs = zeroLogits - logSumExp(zeroLogits, axis: -1, keepDims: true)
        let tgtLogProbs = takeAlong(logProbs, target, axis: -1).squeezed(axis: -1)
        let loss = -mean(tgtLogProbs).item(Float.self)

        let expectedUniform = log(Float(V)) // ln(264) ≈ 5.575949
        XCTAssertLessThan(abs(loss - expectedUniform), 1e-4, "Zero logits must evaluate to uniform loss ln(264) = \(expectedUniform)")
        XCTAssertTrue(expectedUniform > 5.575 && expectedUniform < 5.577)
    }

    func testGaussianLogitExtremeValueApproximationGap() {
        let V = 264
        let sigma: Float = 0.0
        // Extreme value approximation sigma * sqrt(2 * ln(V)) evaluates to 0 at sigma = 0
        let approx = sigma * sqrt(2.0 * log(Float(V)))
        XCTAssertEqual(approx, 0.0, "Extreme value formula evaluates to 0 at sigma=0")
        
        // But true expected NLL is ln(V) = 5.576 nats
        let trueExpectation = log(Float(V))
        let discrepancy = abs(trueExpectation - approx)
        XCTAssertEqual(discrepancy, trueExpectation, "Discrepancy at zero variance is exactly ln(V)")
    }

    func testPFAdaptiveStateV3TrainingStep() {
        let model = PFAdaptiveStateV3(vocabSize: 264, embeddingDim: 32, fastDim: 16, midDim: 16, slowDim: 16, ultraDim: 16)
        let config = PretrainingConfiguration(batchSize: 1, sequenceLength: 4, learningRate: 1e-3)
        let engine = PFPretrainingEngine(model: model, config: config)
        let inp = MLXArray([Int32(65), Int32(66), Int32(67), Int32(68)]).reshaped([1, 4])
        let tgt = MLXArray([Int32(66), Int32(67), Int32(68), Int32(69)]).reshaped([1, 4])
        let res = engine.trainBatch(inputs: inp, targets: tgt)
        XCTAssertTrue(res.loss > 0.0, "Loss must be positive, got \(res.loss)")
    }

    func testControlledContextualLearningSuiteBaselines() {
        let suite = ControlledContextualLearningSuite()
        let model = PFAdaptiveStateV3(vocabSize: 264, embeddingDim: 32, fastDim: 16, midDim: 16, slowDim: 16, ultraDim: 16)
        
        let testDistances = [8, 16]
        let results = suite.evaluateDelayedContextualRetrieval(model: model, distances: testDistances, samplesPerDistance: 3, seed: 123)
        
        XCTAssertEqual(results.count, 2, "Must evaluate both test distances")
        for r in results {
            XCTAssertTrue(r.chanceExactAcc > 0.0, "Chance baseline must be positive")
            XCTAssertTrue(r.mostFrequentByteAcc >= 0.0)
            XCTAssertTrue(r.correctContextExactAcc >= 0.0)
            XCTAssertTrue(r.correctContextByteAcc >= 0.0)
            XCTAssertTrue(r.shuffledContextExactAcc >= 0.0)
            XCTAssertTrue(r.resetContextExactAcc >= 0.0)
            XCTAssertTrue(r.confidenceIntervalLow >= 0.0)
            XCTAssertTrue(r.confidenceIntervalHigh <= 1.0)
        }
    }

    func testOptimizerComparisonEngineSmoke() {
        let engine = OptimizerComparisonEngine()
        let dummyTokens: [Int] = Array("The quick brown fox jumps over the lazy dog. 1234567890".utf8).map { Int($0) }
        let (adamw, quantized, cosineSimilarity, relativeL2Diff) = engine.compareOptimizers(
            corpusTokens: dummyTokens,
            evalTokens: dummyTokens,
            steps: 3,
            learningRate: 1e-3,
            sequenceLength: 16
        )
        
        XCTAssertTrue(adamw.sustainedThroughputBytesPerSec > 0.0)
        XCTAssertTrue(quantized.sustainedThroughputBytesPerSec > 0.0)
        XCTAssertTrue(adamw.finalLoss > 0.0)
        XCTAssertTrue(quantized.finalLoss > 0.0)
        XCTAssertTrue(cosineSimilarity >= -1.0 && cosineSimilarity <= 1.0)
        XCTAssertTrue(relativeL2Diff >= 0.0)
    }
}
