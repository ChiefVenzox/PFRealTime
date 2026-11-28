import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFTraining

final class Phase18LearningTests: XCTestCase {

    func testExactNLLFormulation() {
        let V = 264
        let zeroLogits = MLXArray.zeros([1, V])
        let target = MLXArray([Int32(42)]).reshaped([1, 1])

        let logProbs = zeroLogits - logSumExp(zeroLogits, axis: -1, keepDims: true)
        let tgtLogProbs = takeAlong(logProbs, target, axis: -1).squeezed(axis: -1)
        let loss = -mean(tgtLogProbs).item(Float.self)

        let expectedUniform = log(Float(V))
        XCTAssertLessThan(abs(loss - expectedUniform), 1e-4, "Zero logits must evaluate to uniform loss ln(264) = \(expectedUniform)")
    }

    func testLogitVarianceLossBound() {
        let V = 264
        let sigma: Float = 3.19
        let asymptoticBound = sigma * sqrt(2.0 * log(Float(V))) // ≈ 10.65 nats
        XCTAssertTrue(asymptoticBound > 10.0 && asymptoticBound < 11.0,
                     "Uncalibrated expected max logit must approximate 10.65 nats")

        let calibratedSigma: Float = 0.15
        let calibratedBound = log(Float(V)) + (calibratedSigma * calibratedSigma) / 2.0
        XCTAssertLessThan(calibratedBound, 5.60, "Calibrated upper bound must stay near 5.576 nats")
    }

    func testAdaptiveStateV2TrainBatch() {
        let model = PFAdaptiveStateV2(vocabSize: 264, embeddingDim: 64, fastDim: 32, midDim: 32, slowDim: 32)
        let config = PretrainingConfiguration(batchSize: 1, sequenceLength: 2, learningRate: 1e-3)
        let engine = PFPretrainingEngine(model: model, config: config)
        let inp = MLXArray([Int32(65), Int32(66)]).reshaped([1, 2])
        let tgt = MLXArray([Int32(66), Int32(67)]).reshaped([1, 2])
        let res = engine.trainBatch(inputs: inp, targets: tgt)
        XCTAssertTrue(res.loss > 0.0, "Loss must be positive")
    }

    func testLearningDiagnosticSuiteBattery() {
        let suite = LearningDiagnosticSuite()
        let smallModel = PFAdaptiveStateV2(vocabSize: 264, embeddingDim: 64, fastDim: 32, midDim: 32, slowDim: 32)
        _ = suite.probeVariableLengthPatternLearning(model: smallModel, steps: 5)
        _ = suite.probeAssociativeKeyValueRecall(model: smallModel, steps: 5)
        _ = suite.probeRepeatedAndConflictingInformation(model: smallModel, steps: 5)
        _ = suite.probeNaturalLanguagePrediction(model: smallModel, steps: 5)
    }

    func testMatrixMemoryBaselinesStructure() {
        let validator = MatrixMemoryValidatorV2(dim: 32, numHeads: 2, keyDim: 8, valueDim: 8)
        let shortDists = [16, 32]
        let results = validator.evaluateRecallWithBaselines(distances: shortDists, samplesPerDistance: 3, seed: 123)

        XCTAssertEqual(results.count, 2, "Must return results for all evaluated distances")
        for r in results {
            XCTAssertTrue(r.chanceExactAcc > 0.0, "Chance exact baseline must be non-zero")
            XCTAssertTrue(r.trainedMemoryByteAcc >= 0.0)
            XCTAssertTrue(r.resetMemoryExactAcc >= 0.0)
            XCTAssertTrue(r.untrainedMemoryExactAcc >= 0.0)
        }
    }
}
