import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFTraining

final class FusedTrainingStepTests: XCTestCase {

    override func setUp() {
        super.setUp()
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
    }

    /// Verifies numerical parity between the fused `TrainingStepPipeline` (`AdamWOptimizer.buildUpdateGraph`
    /// + `GradientEngine.clipGradientsGPU` + GPU `finiteMask`) and the synchronous `AdamWOptimizer.update`
    /// path across 10 consecutive training steps within float32 tolerance.
    func testFusedAdamWNumericalParityOver10Steps() {
        let initialW1 = MLXArray((0..<64).map { Float($0 % 17 - 8) * 0.05 }).reshaped([8, 8])
        let initialB1 = MLXArray((0..<8).map { Float($0 - 4) * 0.02 }).reshaped([8])
        eval(initialW1, initialB1)

        var syncParams: [String: MLXArray] = [
            "w1": initialW1 + MLXArray(Float(0.0)),
            "b1": initialB1 + MLXArray(Float(0.0))
        ]
        var fusedParams: [String: MLXArray] = [
            "w1": initialW1 + MLXArray(Float(0.0)),
            "b1": initialB1 + MLXArray(Float(0.0))
        ]
        eval(Array(syncParams.values) + Array(fusedParams.values))

        let syncOpt = AdamWOptimizer(learningRate: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 1e-4)
        let fusedOpt = AdamWOptimizer(learningRate: 1e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 1e-4)
        let maxNorm: Float = 1.0

        for step in 1...10 {
            let gW1 = MLXArray((0..<64).map { Float((($0 * 7 + step * 13) % 29) - 14) * 0.15 }).reshaped([8, 8])
            let gB1 = MLXArray((0..<8).map { Float((($0 * 5 + step * 3) % 11) - 5) * 0.12 }).reshaped([8])
            let lossTensor = MLXArray(Float(2.5) / Float(step))
            eval(gW1, gB1, lossTensor)

            let grads: [String: MLXArray] = ["w1": gW1, "b1": gB1]

            // Reference synchronous path
            let syncClipped = GradientEngine.clipGradients(grads, maxNorm: maxNorm)
            let syncOld = syncParams
            syncOpt.update(parameters: &syncParams, gradients: syncClipped)
            let syncUpdateNorm = GradientEngine.computeUpdateNorm(oldParams: syncOld, newParams: syncParams)

            // Fused GPU pipeline path (1 eval, 0 host readbacks)
            let output = TrainingStepPipeline.executeStep(
                parameters: fusedParams,
                gradients: grads,
                lossTensor: lossTensor,
                optimizer: .adamW(fusedOpt),
                maxGradNorm: maxNorm,
                stepIndex: step,
                learningRate: 1e-3,
                processedBytes: 64,
                computeUpdateNorm: true
            )
            XCTAssertEqual(output.evalCallCount, 1)
            XCTAssertEqual(output.hostReadbackCount, 0)
            fusedParams = output.updatedParameters

            let hostMetrics = output.metrics.readHostScalars()
            XCTAssertTrue(hostMetrics.isFinite)
            XCTAssertEqual(hostMetrics.updateNorm ?? -1.0, syncUpdateNorm, accuracy: 1e-4, "Step \(step) updateNorm must match")
        }

        // Verify all final parameters and moments match within float32 tolerance
        for key in ["w1", "b1"] {
            let syncVals = syncParams[key]!.asArray(Float.self)
            let fusedVals = fusedParams[key]!.asArray(Float.self)
            XCTAssertEqual(syncVals.count, fusedVals.count)
            for i in 0..<syncVals.count {
                XCTAssertEqual(fusedVals[i], syncVals[i], accuracy: 1e-5, "Parameter \(key)[\(i)] diverged after 10 steps")
            }

            let syncM = syncOpt.firstMoments[key]!.asArray(Float.self)
            let fusedM = fusedOpt.firstMoments[key]!.asArray(Float.self)
            for i in 0..<syncM.count {
                XCTAssertEqual(fusedM[i], syncM[i], accuracy: 1e-5, "First moment \(key)[\(i)] diverged after 10 steps")
            }

            let syncV = syncOpt.secondMoments[key]!.asArray(Float.self)
            let fusedV = fusedOpt.secondMoments[key]!.asArray(Float.self)
            for i in 0..<syncV.count {
                XCTAssertEqual(fusedV[i], syncV[i], accuracy: 1e-5, "Second moment \(key)[\(i)] diverged after 10 steps")
            }
        }
    }

    /// Injects synthetic `NaN` and `Inf` gradients (and `NaN` loss) into the fused step graph
    /// and verifies that model parameters and optimizer moments remain unchanged and finite.
    func testSyntheticNaNAndInfGradientsPreserveParametersAndMoments() {
        let initW = MLXArray([Float(1.0), -2.0, 0.5, 3.25]).reshaped([2, 2])
        let initB = MLXArray([Float(0.1), -0.2]).reshaped([2])
        eval(initW, initB)

        let opt = AdamWOptimizer(learningRate: 1e-2, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 1e-3)
        var params: [String: MLXArray] = ["w": initW, "b": initB]

        // 1. Run one valid finite step to populate non-zero moments
        let validGrads: [String: MLXArray] = [
            "w": MLXArray([Float(0.2), -0.1, 0.3, -0.4]).reshaped([2, 2]),
            "b": MLXArray([Float(0.05), -0.05]).reshaped([2])
        ]
        let step1 = TrainingStepPipeline.executeStep(
            parameters: params,
            gradients: validGrads,
            lossTensor: MLXArray(Float(1.5)),
            optimizer: .adamW(opt),
            maxGradNorm: 1.0,
            stepIndex: 1,
            learningRate: 1e-2,
            computeUpdateNorm: true
        )
        params = step1.updatedParameters
        let baselineW = params["w"]!.asArray(Float.self)
        let baselineB = params["b"]!.asArray(Float.self)
        let baselineMW = opt.firstMoments["w"]!.asArray(Float.self)
        let baselineVW = opt.secondMoments["w"]!.asArray(Float.self)

        // 2. Inject synthetic NaN gradient
        let nanGrads: [String: MLXArray] = [
            "w": MLXArray([Float.nan, 0.1, -0.2, 0.3]).reshaped([2, 2]),
            "b": MLXArray([Float(0.1), -0.1]).reshaped([2])
        ]
        let nanStep = TrainingStepPipeline.executeStep(
            parameters: params,
            gradients: nanGrads,
            lossTensor: MLXArray(Float(1.4)),
            optimizer: .adamW(opt),
            maxGradNorm: 1.0,
            stepIndex: 2,
            learningRate: 1e-2,
            computeUpdateNorm: true
        )
        params = nanStep.updatedParameters
        let nanHost = nanStep.metrics.readHostScalars()
        XCTAssertFalse(nanHost.isFinite, "NaN gradient step must report finiteMask == false")
        XCTAssertEqual(nanHost.updateNorm ?? -1.0, 0.0, accuracy: 1e-7, "NaN step must produce zero parameter update")
        XCTAssertEqual(params["w"]!.asArray(Float.self), baselineW, "Weights must be unchanged after NaN gradient")
        XCTAssertEqual(params["b"]!.asArray(Float.self), baselineB, "Bias must be unchanged after NaN gradient")
        XCTAssertEqual(opt.firstMoments["w"]!.asArray(Float.self), baselineMW, "m must be unchanged after NaN gradient")
        XCTAssertEqual(opt.secondMoments["w"]!.asArray(Float.self), baselineVW, "v must be unchanged after NaN gradient")

        // 3. Inject synthetic +Inf / -Inf gradient
        let infGrads: [String: MLXArray] = [
            "w": MLXArray([Float.infinity, -Float.infinity, 0.1, 0.2]).reshaped([2, 2]),
            "b": MLXArray([Float(0.0), 0.0]).reshaped([2])
        ]
        let infStep = TrainingStepPipeline.executeStep(
            parameters: params,
            gradients: infGrads,
            lossTensor: MLXArray(Float(1.3)),
            optimizer: .adamW(opt),
            maxGradNorm: 1.0,
            stepIndex: 3,
            learningRate: 1e-2,
            computeUpdateNorm: true
        )
        params = infStep.updatedParameters
        let infHost = infStep.metrics.readHostScalars()
        XCTAssertFalse(infHost.isFinite, "Inf gradient step must report finiteMask == false")
        XCTAssertEqual(infHost.updateNorm ?? -1.0, 0.0, accuracy: 1e-7, "Inf step must produce zero parameter update")
        XCTAssertEqual(params["w"]!.asArray(Float.self), baselineW, "Weights must be unchanged after Inf gradient")
        XCTAssertEqual(opt.firstMoments["w"]!.asArray(Float.self), baselineMW, "m must be unchanged after Inf gradient")
        XCTAssertEqual(opt.secondMoments["w"]!.asArray(Float.self), baselineVW, "v must be unchanged after Inf gradient")

        // 4. Inject synthetic NaN loss with finite gradients
        let nanLossStep = TrainingStepPipeline.executeStep(
            parameters: params,
            gradients: validGrads,
            lossTensor: MLXArray(Float.nan),
            optimizer: .adamW(opt),
            maxGradNorm: 1.0,
            stepIndex: 4,
            learningRate: 1e-2,
            computeUpdateNorm: true
        )
        params = nanLossStep.updatedParameters
        let nanLossHost = nanLossStep.metrics.readHostScalars()
        XCTAssertFalse(nanLossHost.isFinite, "NaN loss step must report finiteMask == false")
        XCTAssertEqual(params["w"]!.asArray(Float.self), baselineW, "Weights must be unchanged after NaN loss")

        // Verify all tensors remain strictly finite
        for v in params["w"]!.asArray(Float.self) { XCTAssertTrue(v.isFinite) }
        for v in opt.firstMoments["w"]!.asArray(Float.self) { XCTAssertTrue(v.isFinite) }
        for v in opt.secondMoments["w"]!.asArray(Float.self) { XCTAssertTrue(v.isFinite) }
    }

    /// Verifies `PFMetalOptimizerV2` finite-guarding preserves parameters on synthetic NaN gradients.
    func testMetalOptimizerV2FiniteGuardPreservesParameters() {
        let initW = MLXArray((0..<64).map { Float($0) * 0.01 }).reshaped([8, 8])
        eval(initW)
        let opt = PFMetalOptimizerV2(learningRate: 1e-3, blockSize: 32)
        var params: [String: MLXArray] = ["w": initW]

        let validGrad = MLXArray((0..<64).map { Float($0 % 5 - 2) * 0.1 }).reshaped([8, 8])
        let step1 = TrainingStepPipeline.executeStep(
            parameters: params,
            gradients: ["w": validGrad],
            lossTensor: MLXArray(Float(2.0)),
            optimizer: .metalV2(opt),
            maxGradNorm: 1.0,
            stepIndex: 1,
            learningRate: 1e-3,
            computeUpdateNorm: true
        )
        params = step1.updatedParameters
        let beforeW = params["w"]!.asArray(Float.self)

        var badArr = [Float](repeating: 0.1, count: 64)
        badArr[7] = Float.nan
        let nanStep = TrainingStepPipeline.executeStep(
            parameters: params,
            gradients: ["w": MLXArray(badArr).reshaped([8, 8])],
            lossTensor: MLXArray(Float(2.0)),
            optimizer: .metalV2(opt),
            maxGradNorm: 1.0,
            stepIndex: 2,
            learningRate: 1e-3,
            computeUpdateNorm: true
        )
        params = nanStep.updatedParameters
        XCTAssertFalse(nanStep.metrics.readHostScalars().isFinite)
        XCTAssertEqual(params["w"]!.asArray(Float.self), beforeW)
    }

    /// Verifies `DeferredTelemetryBuffer` bounds retention to <= 32 steps and flushes accurately.
    func testDeferredTelemetryBufferRespectsUpperBoundAndFlushesAccurately() {
        let buffer = DeferredTelemetryBuffer(maxBufferedSteps: 100)
        XCTAssertEqual(buffer.maxBufferedSteps, DeferredTelemetryBuffer.hardMaxBufferedSteps)
        XCTAssertLessThanOrEqual(buffer.maxBufferedSteps, 32)

        for step in 1...10 {
            let m = DeferredStepMetrics(
                step: step,
                learningRate: 1e-3,
                processedBytes: 64,
                lossTensor: MLXArray(Float(step) * 0.5),
                gradNormTensor: MLXArray(Float(step) * 0.1),
                updateNormTensor: nil,
                finiteMaskTensor: MLXArray(true)
            )
            buffer.append(m)
        }
        XCTAssertEqual(buffer.pendingCount, 10)
        XCTAssertEqual(buffer.totalHostReadbackCount, 0, "Appending deferred metrics must perform 0 host readbacks")

        let flushed = buffer.flush()
        XCTAssertEqual(flushed.count, 10)
        XCTAssertEqual(buffer.pendingCount, 0)
        XCTAssertEqual(buffer.totalFlushCount, 1)
        XCTAssertEqual(flushed[0].loss, 0.5, accuracy: 1e-6)
        XCTAssertEqual(flushed[9].loss, 5.0, accuracy: 1e-6)
    }

    /// Verifies sustained training in `PFSustainedLearningEngineV2` executes 1 `eval()` per step
    /// and 0 host `.item(Float.self)` calls on non-logging steps.
    func testSustainedLearningEngineZeroHostReadbacksOnNonLoggingSteps() {
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent("pf_fused_sustained_test_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let streamer = PFRealCorpusStreamer(baseDirectory: tempDir)
        let sampleText = String(repeating: "Fused MLX training graph with deferred telemetry eliminates GPU-CPU stalls. ", count: 20)
        _ = streamer.ingestDocument(
            title: "Fused Graph Test",
            language: "en",
            domain: .technical,
            text: sampleText,
            targetPartition: .train
        )

        let model = PFUnifiedNeuralArchitectureV1(
            vocabSize: 264,
            embeddingDim: 32,
            stage1Dim: 32,
            stage2Dim: 48,
            stage3Dim: 64
        )
        let cfg = SustainedTrainingConfiguration(
            batchSize: 1,
            sequenceLength: 16,
            learningRate: 1e-3,
            minLearningRate: 1e-4,
            warmupSteps: 2,
            maxSteps: 6,
            gradientClipNorm: 1.0,
            weightDecay: 1e-4,
            useQuantizedOptimizer: false,
            validationFrequencySteps: 100,
            checkpointFrequencySteps: 100,
            logFrequencySteps: 25,
            maxDurationSeconds: 60.0,
            lambdaPlasticity: 0.0
        )

        let engine = PFSustainedLearningEngineV2(model: model, streamer: streamer, config: cfg)
        let result = engine.train()

        XCTAssertEqual(result.totalSteps, 6)
        XCTAssertEqual(engine.totalEvalCallsInLastRun, 6, "Each step must execute exactly 1 batched eval()")
        XCTAssertEqual(engine.nonLoggingHostReadbacksInLastRun, 0, "Non-logging steps must perform 0 host readbacks")
        XCTAssertTrue(result.finalTrainLoss.isFinite)
        XCTAssertEqual(engine.trainingLossHistory.count, 6, "Final flush must populate all 6 step losses")
    }
}
