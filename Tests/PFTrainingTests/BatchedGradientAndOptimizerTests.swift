import Foundation
import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFTraining

final class BatchedGradientAndOptimizerTests: XCTestCase {

    override func setUp() {
        super.setUp()
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
    }

    // MARK: - GradientEngine.computeGlobalNorm

    func testComputeGlobalNormFiniteZeroAndEmpty() {
        let g1 = MLXArray([Float(3.0), Float(4.0)])          // sum sq = 25
        let g2 = MLXArray([Float(0.0), Float(12.0)])         // sum sq = 144
        // total sum sq = 169 => sqrt = 13.0
        let norm = GradientEngine.computeGlobalNorm(["a": g1, "b": g2])
        XCTAssertEqual(norm, 13.0, accuracy: 1e-5)

        let zeroNorm = GradientEngine.computeGlobalNorm([
            "a": MLXArray.zeros([4, 4]),
            "b": MLXArray.zeros([8])
        ])
        XCTAssertEqual(zeroNorm, 0.0, accuracy: 1e-6)

        let emptyNorm = GradientEngine.computeGlobalNorm([:])
        XCTAssertEqual(emptyNorm, 0.0, accuracy: 1e-6)
    }

    func testComputeGlobalNormNaNAndInf() {
        let nanNorm = GradientEngine.computeGlobalNorm([
            "a": MLXArray([Float(1.0), Float.nan]),
            "b": MLXArray([Float(2.0), Float(3.0)])
        ])
        XCTAssertTrue(nanNorm.isNaN, "Global norm must be NaN when any gradient contains NaN")

        let infNorm = GradientEngine.computeGlobalNorm([
            "a": MLXArray([Float(1.0), Float.infinity]),
            "b": MLXArray([Float(2.0), Float(3.0)])
        ])
        XCTAssertTrue(infNorm.isInfinite, "Global norm must be infinite when any gradient contains Inf")
    }

    // MARK: - GradientEngine.computePerLayerNorms

    func testComputePerLayerNormsFiniteZeroAndNonFinite() {
        let grads: [String: MLXArray] = [
            "layer1": MLXArray([Float(3.0), Float(4.0)]),
            "layer2": MLXArray([Float(5.0), Float(12.0)]),
            "zeros": MLXArray.zeros([3, 3])
        ]
        let norms = GradientEngine.computePerLayerNorms(grads)
        XCTAssertEqual(norms.count, 3)
        XCTAssertEqual(norms["layer1"] ?? -1, 5.0, accuracy: 1e-5)
        XCTAssertEqual(norms["layer2"] ?? -1, 13.0, accuracy: 1e-5)
        XCTAssertEqual(norms["zeros"] ?? -1, 0.0, accuracy: 1e-6)

        let emptyNorms = GradientEngine.computePerLayerNorms([:])
        XCTAssertTrue(emptyNorms.isEmpty)

        let mixedGrads: [String: MLXArray] = [
            "finite": MLXArray([Float(6.0), Float(8.0)]),
            "nanLayer": MLXArray([Float.nan, Float(1.0)]),
            "infLayer": MLXArray([Float.infinity, Float(1.0)])
        ]
        let mixedNorms = GradientEngine.computePerLayerNorms(mixedGrads)
        XCTAssertEqual(mixedNorms["finite"] ?? -1, 10.0, accuracy: 1e-5)
        XCTAssertTrue(mixedNorms["nanLayer"]?.isNaN ?? false)
        XCTAssertTrue(mixedNorms["infLayer"]?.isInfinite ?? false)
    }

    // MARK: - GradientEngine.clipGradients & clipGradientsGPU

    func testClipGradientsFiniteBelowAndAboveThreshold() {
        let grads: [String: MLXArray] = [
            "w1": MLXArray([Float(3.0), Float(4.0)]),   // norm = 5
            "w2": MLXArray([Float(0.0), Float(12.0)])   // global norm = 13
        ]

        // Below threshold (maxNorm = 20 > 13): unchanged within float32 tolerance
        let unclipped = GradientEngine.clipGradients(grads, maxNorm: 20.0)
        eval(Array(unclipped.values))
        let w1Unclipped = unclipped["w1"]!.asArray(Float.self)
        let w2Unclipped = unclipped["w2"]!.asArray(Float.self)
        XCTAssertEqual(w1Unclipped[0], 3.0, accuracy: 1e-5)
        XCTAssertEqual(w1Unclipped[1], 4.0, accuracy: 1e-5)
        XCTAssertEqual(w2Unclipped[0], 0.0, accuracy: 1e-5)
        XCTAssertEqual(w2Unclipped[1], 12.0, accuracy: 1e-5)

        // Above threshold (maxNorm = 6.5 < 13): scaled by 0.5
        let maxNorm: Float = 6.5
        let clipped = GradientEngine.clipGradients(grads, maxNorm: maxNorm)
        let clippedNorm = GradientEngine.computeGlobalNorm(clipped)
        XCTAssertEqual(clippedNorm, maxNorm, accuracy: 1e-4)

        let expectedScale = maxNorm / (Float(13.0) + Float(1e-8))
        let w1Clipped = clipped["w1"]!.asArray(Float.self)
        let w2Clipped = clipped["w2"]!.asArray(Float.self)
        XCTAssertEqual(w1Clipped[0], 3.0 * expectedScale, accuracy: 1e-5)
        XCTAssertEqual(w1Clipped[1], 4.0 * expectedScale, accuracy: 1e-5)
        XCTAssertEqual(w2Clipped[1], 12.0 * expectedScale, accuracy: 1e-5)

        // Zero gradients remain zero
        let zeroGrads: [String: MLXArray] = [
            "w1": MLXArray.zeros([2, 2]),
            "w2": MLXArray.zeros([4])
        ]
        let clippedZeros = GradientEngine.clipGradients(zeroGrads, maxNorm: 1.0)
        XCTAssertEqual(GradientEngine.computeGlobalNorm(clippedZeros), 0.0, accuracy: 1e-6)
    }

    func testClipGradientsZerosAllTensorsOnNaNAndInf() {
        let nanGrads: [String: MLXArray] = [
            "w1": MLXArray([Float(1.0), Float.nan]),
            "w2": MLXArray([Float(2.0), Float(3.0)])
        ]
        let (gpuClippedNaN, nanNormTensor) = GradientEngine.clipGradientsGPU(nanGrads, maxNorm: 1.0)
        let clippedNaN = GradientEngine.clipGradients(nanGrads, maxNorm: 1.0)
        eval(Array(gpuClippedNaN.values) + Array(clippedNaN.values) + [nanNormTensor])

        XCTAssertTrue(nanNormTensor.item(Float.self).isNaN)
        for key in ["w1", "w2"] {
            for v in gpuClippedNaN[key]!.asArray(Float.self) {
                XCTAssertEqual(v, 0.0, accuracy: 1e-7, "clipGradientsGPU must zero \(key) on NaN global norm")
            }
            for v in clippedNaN[key]!.asArray(Float.self) {
                XCTAssertEqual(v, 0.0, accuracy: 1e-7, "clipGradients must zero \(key) on NaN global norm")
            }
        }

        let infGrads: [String: MLXArray] = [
            "w1": MLXArray([Float(1.0), Float.infinity]),
            "w2": MLXArray([Float(2.0), Float(3.0)])
        ]
        let (gpuClippedInf, infNormTensor) = GradientEngine.clipGradientsGPU(infGrads, maxNorm: 1.0)
        let clippedInf = GradientEngine.clipGradients(infGrads, maxNorm: 1.0)
        eval(Array(gpuClippedInf.values) + Array(clippedInf.values) + [infNormTensor])

        XCTAssertTrue(infNormTensor.item(Float.self).isInfinite)
        for key in ["w1", "w2"] {
            for v in gpuClippedInf[key]!.asArray(Float.self) {
                XCTAssertEqual(v, 0.0, accuracy: 1e-7, "clipGradientsGPU must zero \(key) on Inf global norm")
            }
            for v in clippedInf[key]!.asArray(Float.self) {
                XCTAssertEqual(v, 0.0, accuracy: 1e-7, "clipGradients must zero \(key) on Inf global norm")
            }
        }
    }

    // MARK: - GradientEngine.computeUpdateNorm & computeUpdateNormGPU

    func testComputeUpdateNormParityAndEdgeCases() {
        let oldParams: [String: MLXArray] = [
            "w1": MLXArray([Float(1.0), Float(2.0)]),
            "w2": MLXArray([Float(3.0), Float(4.0)])
        ]
        let newParams: [String: MLXArray] = [
            "w1": MLXArray([Float(4.0), Float(6.0)]),   // diff = [3, 4], sq = 25
            "w2": MLXArray([Float(3.0), Float(16.0)])   // diff = [0, 12], sq = 144
        ]
        let expected: Float = 13.0
        let gpuNorm = GradientEngine.computeUpdateNormGPU(oldParams: oldParams, newParams: newParams)
        let scalarNorm = GradientEngine.computeUpdateNorm(oldParams: oldParams, newParams: newParams)

        XCTAssertEqual(gpuNorm.item(Float.self), expected, accuracy: 1e-5)
        XCTAssertEqual(scalarNorm, expected, accuracy: 1e-5)

        XCTAssertEqual(
            GradientEngine.computeUpdateNorm(oldParams: oldParams, newParams: oldParams),
            0.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            GradientEngine.computeUpdateNorm(oldParams: [:], newParams: [:]),
            0.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            GradientEngine.computeUpdateNorm(oldParams: ["a": MLXArray([Float(1.0)])], newParams: ["b": MLXArray([Float(2.0)])]),
            0.0,
            accuracy: 1e-6
        )
    }

    // MARK: - AdamWOptimizer.update Batched Parity

    func testAdamWOptimizerBatchedUpdateMatchesReference() {
        let lr: Float = 1e-2
        let beta1: Float = 0.9
        let beta2: Float = 0.999
        let eps: Float = 1e-8
        let wd: Float = 1e-2

        let optimizer = AdamWOptimizer(
            learningRate: lr,
            beta1: beta1,
            beta2: beta2,
            eps: eps,
            weightDecay: wd
        )

        var params: [String: MLXArray] = [
            "w1": MLXArray([Float(1.0), Float(-2.0), Float(0.5)]),
            "w2": MLXArray([Float(3.0), Float(0.0)])
        ]
        let step1Grads: [String: MLXArray] = [
            "w1": MLXArray([Float(0.2), Float(-0.4), Float(0.1)]),
            "w2": MLXArray([Float(0.0), Float(0.0)])
        ]
        let step2Grads: [String: MLXArray] = [
            "w1": MLXArray([Float(-0.1), Float(0.3), Float(0.2)]),
            "w2": MLXArray([Float(0.5), Float(-0.5)])
        ]

        // Reference CPU AdamW implementation
        var refParams: [String: [Float]] = [
            "w1": [1.0, -2.0, 0.5],
            "w2": [3.0, 0.0]
        ]
        var refM: [String: [Float]] = [
            "w1": [0.0, 0.0, 0.0],
            "w2": [0.0, 0.0]
        ]
        var refV: [String: [Float]] = [
            "w1": [0.0, 0.0, 0.0],
            "w2": [0.0, 0.0]
        ]
        let refGradsSeq: [[String: [Float]]] = [
            ["w1": [0.2, -0.4, 0.1], "w2": [0.0, 0.0]],
            ["w1": [-0.1, 0.3, 0.2], "w2": [0.5, -0.5]]
        ]

        for (stepIdx, grads) in [step1Grads, step2Grads].enumerated() {
            optimizer.update(parameters: &params, gradients: grads)

            let t = Float(stepIdx + 1)
            let bc1 = 1.0 - pow(beta1, t)
            let bc2 = 1.0 - pow(beta2, t)
            for (name, gArr) in refGradsSeq[stepIdx] {
                var theta = refParams[name]!
                var m = refM[name]!
                var v = refV[name]!
                for i in 0..<theta.count {
                    let g = gArr[i]
                    m[i] = beta1 * m[i] + (1.0 - beta1) * g
                    v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
                    let mHat = m[i] / bc1
                    let vHat = v[i] / bc2
                    theta[i] = theta[i] * (1.0 - lr * wd) - lr * (mHat / (sqrt(vHat) + eps))
                }
                refParams[name] = theta
                refM[name] = m
                refV[name] = v
            }
        }

        for (name, expected) in refParams {
            let actual = params[name]!.asArray(Float.self)
            XCTAssertEqual(actual.count, expected.count)
            for i in 0..<expected.count {
                XCTAssertEqual(actual[i], expected[i], accuracy: 1e-5, "Mismatch in \(name)[\(i)]")
            }
        }
    }

    // MARK: - Regression Tests: Single Global Norm Pass & Zero Per-Tensor Syncs

    func testSingleGlobalNormPassAndNoPerTensorSyncRegressions() throws {
        let testFileURL = URL(fileURLWithPath: #filePath)
        let repoRoot = testFileURL
            .deletingLastPathComponent() // PFTrainingTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // repo root
        let trainingDir = repoRoot.appendingPathComponent("Sources/PFTraining")

        // 1. PFSustainedLearningEngineV2.trainChunk computes global norm only once via clipGradientsGPU
        let sustainedSrc = try String(
            contentsOf: trainingDir.appendingPathComponent("PFSustainedLearningEngineV2.swift"),
            encoding: .utf8
        )
        let trainChunkRange = try XCTUnwrap(sustainedSrc.range(of: "public func trainChunk("))
        let afterTrainChunk = sustainedSrc[trainChunkRange.lowerBound...]
        let evalValRange = try XCTUnwrap(afterTrainChunk.range(of: "public func evaluateValidation("))
        let trainChunkBody = String(afterTrainChunk[..<evalValRange.lowerBound])

        XCTAssertEqual(
            trainChunkBody.components(separatedBy: "GradientEngine.clipGradientsGPU(").count - 1,
            1,
            "PFSustainedLearningEngineV2.trainChunk must call clipGradientsGPU exactly once"
        )
        XCTAssertFalse(
            trainChunkBody.contains("GradientEngine.computeGlobalNorm("),
            "PFSustainedLearningEngineV2.trainChunk must not perform a duplicate computeGlobalNorm pass"
        )
        XCTAssertFalse(
            trainChunkBody.contains("GradientEngine.clipGradients("),
            "PFSustainedLearningEngineV2.trainChunk must use clipGradientsGPU"
        )

        // 2. ParallelState1BTrainer.trainStepProfiled computes global norm only once and has no redundant evals
        let trainer1BSrc = try String(
            contentsOf: trainingDir.appendingPathComponent("ParallelState1BTrainer.swift"),
            encoding: .utf8
        )
        let profiledRange = try XCTUnwrap(trainer1BSrc.range(of: "public func trainStepProfiled("))
        let profiledBody = String(trainer1BSrc[profiledRange.lowerBound...])

        XCTAssertEqual(
            profiledBody.components(separatedBy: "GradientEngine.clipGradientsGPU(").count - 1,
            1,
            "ParallelState1BTrainer.trainStepProfiled must call clipGradientsGPU exactly once"
        )
        XCTAssertFalse(
            profiledBody.contains("GradientEngine.clipGradients("),
            "ParallelState1BTrainer.trainStepProfiled must not call blocking clipGradients"
        )
        XCTAssertFalse(
            profiledBody.contains(".sum().item(Float.self)"),
            "ParallelState1BTrainer.trainStepProfiled must not contain a manual per-tensor norm loop"
        )
        XCTAssertFalse(
            profiledBody.contains("eval(clippedGrads.values)"),
            "ParallelState1BTrainer.trainStepProfiled must not call redundant eval(clippedGrads.values)"
        )
        XCTAssertFalse(
            profiledBody.contains("eval(model.parameters.values)"),
            "ParallelState1BTrainer.trainStepProfiled must not call redundant eval(model.parameters.values)"
        )

        // 3. AdamWOptimizer.update must not call eval(theta, mNext, vNext) inside loop
        let trainerSrc = try String(
            contentsOf: trainingDir.appendingPathComponent("Trainer.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(
            trainerSrc.contains("eval(theta, mNext, vNext)"),
            "AdamWOptimizer.update must batch eval(arraysToEvaluate) instead of per-parameter eval"
        )
    }

    func testSustainedLearningEngineTrainChunkWithBatchedAdamW() {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("pf_batched_sustained_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let model = PFUnifiedNeuralArchitectureV1(
            vocabSize: 264,
            embeddingDim: 32,
            stage1Dim: 32,
            stage2Dim: 32,
            stage3Dim: 32
        )
        let streamer = PFRealCorpusStreamer(baseDirectory: tmpDir)
        let config = SustainedTrainingConfiguration(
            sequenceLength: 16,
            learningRate: 1e-3,
            warmupSteps: 2,
            maxSteps: 10,
            gradientClipNorm: 1.0,
            useQuantizedOptimizer: false,
            lambdaPlasticity: 0.0
        )
        let engine = PFSustainedLearningEngineV2(model: model, streamer: streamer, config: config)
        let tokens = (0..<16).map { 65 + ($0 % 26) }

        let result = engine.trainChunk(tokens: tokens, isDocStart: true)
        XCTAssertTrue(result.loss.isFinite && result.loss > 0.0)
        XCTAssertTrue(result.gradNorm.isFinite && result.gradNorm > 0.0)
        XCTAssertGreaterThan(result.lr, 0.0)
        XCTAssertEqual(engine.totalOptimizerSteps, 1)
    }

    // MARK: - Step Latency & Throughput Benchmark Harness

    public struct StepBenchmarkResult: Sendable {
        public let modelName: String
        public let warmupSteps: Int
        public let measuredSteps: Int
        public let medianStepLatencyMs: Double
        public let throughputBytesPerSec: Double
    }

    /// Measures median step latency (ms/step) and throughput (bytes/sec) across warmup and measured steps.
    public static func measureStepBenchmark(
        modelName: String,
        bytesPerStep: Int,
        warmupSteps: Int = 20,
        measuredSteps: Int = 50,
        stepBody: () -> Void
    ) -> StepBenchmarkResult {
        for _ in 0..<warmupSteps {
            stepBody()
        }

        var latenciesMs: [Double] = []
        latenciesMs.reserveCapacity(measuredSteps)
        var totalElapsedSec: Double = 0.0

        for _ in 0..<measuredSteps {
            let t0 = DispatchTime.now().uptimeNanoseconds
            stepBody()
            let t1 = DispatchTime.now().uptimeNanoseconds
            let dtSec = Double(t1 - t0) / 1_000_000_000.0
            totalElapsedSec += dtSec
            latenciesMs.append(dtSec * 1000.0)
        }

        let sorted = latenciesMs.sorted()
        let mid = sorted.count / 2
        let medianMs: Double
        if sorted.isEmpty {
            medianMs = 0.0
        } else if sorted.count % 2 == 1 {
            medianMs = sorted[mid]
        } else {
            medianMs = 0.5 * (sorted[mid - 1] + sorted[mid])
        }

        let totalBytes = Double(bytesPerStep * measuredSteps)
        let throughput = totalElapsedSec > 0 ? (totalBytes / totalElapsedSec) : 0.0

        return StepBenchmarkResult(
            modelName: modelName,
            warmupSteps: warmupSteps,
            measuredSteps: measuredSteps,
            medianStepLatencyMs: medianMs,
            throughputBytesPerSec: throughput
        )
    }

    /// Set `PF_RUN_STEP_BENCHMARK=1` on Apple Silicon to run the full 20-warmup / 50-measured
    /// benchmark on PFUnifiedNeuralArchitectureV1 (51 tensors) and PFParallelState50M (63 tensors).
    func testStepLatencyBenchmarkHarness() {
        let fullBenchmark = ProcessInfo.processInfo.environment["PF_RUN_STEP_BENCHMARK"] == "1"
        let warmupSteps = fullBenchmark ? 20 : 1
        let measuredSteps = fullBenchmark ? 50 : 2
        let seqLen = fullBenchmark ? 64 : 16

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("pf_step_bench_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let v1Model = fullBenchmark
            ? PFUnifiedNeuralArchitectureV1()
            : PFUnifiedNeuralArchitectureV1(vocabSize: 264, embeddingDim: 32, stage1Dim: 32, stage2Dim: 32, stage3Dim: 32)
        let streamer = PFRealCorpusStreamer(baseDirectory: tmpDir)
        let v1Config = SustainedTrainingConfiguration(
            sequenceLength: seqLen,
            learningRate: 1e-4,
            warmupSteps: 10,
            maxSteps: 1000,
            gradientClipNorm: 1.0,
            useQuantizedOptimizer: false,
            lambdaPlasticity: 0.0
        )
        let v1Engine = PFSustainedLearningEngineV2(model: v1Model, streamer: streamer, config: v1Config)
        let tokens = (0..<seqLen).map { 65 + ($0 % 26) }

        let v1Result = Self.measureStepBenchmark(
            modelName: "PFUnifiedNeuralArchitectureV1",
            bytesPerStep: seqLen,
            warmupSteps: warmupSteps,
            measuredSteps: measuredSteps
        ) {
            _ = v1Engine.trainChunk(tokens: tokens, isDocStart: true)
        }
        XCTAssertGreaterThan(v1Result.medianStepLatencyMs, 0.0)
        XCTAssertGreaterThan(v1Result.throughputBytesPerSec, 0.0)

        let ps50Model = fullBenchmark
            ? PFParallelState50M()
            : PFParallelState50M(vocabSize: 264, embeddingDim: 32, stateDim: 64, numLayers: 2)
        let ps50Trainer = ParallelState50MTrainer(
            model: ps50Model,
            config: TrainingConfiguration(learningRate: 1e-4, gradientClipNorm: 1.0)
        )
        let inpArr = MLXArray(tokens.map { Int32($0) }).reshaped([1, seqLen])
        let tgtArr = MLXArray(tokens.map { Int32(($0 + 1) % 264) }).reshaped([1, seqLen])
        var states: [MLXArray]? = nil

        let ps50Result = Self.measureStepBenchmark(
            modelName: "PFParallelState50M",
            bytesPerStep: seqLen,
            warmupSteps: warmupSteps,
            measuredSteps: measuredSteps
        ) {
            _ = ps50Trainer.trainStep(inputs: inpArr, targets: tgtArr, states: &states)
        }
        XCTAssertGreaterThan(ps50Result.medianStepLatencyMs, 0.0)
        XCTAssertGreaterThan(ps50Result.throughputBytesPerSec, 0.0)
    }
}
