import XCTest
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

final class Phase23SanityTests: XCTestCase {
    private func resolvedTestCorpusDirectory() -> URL {
        let storeTrain = URL(fileURLWithPath: "Datasets/corpus_store/train")
        let hasLocalStore = ((try? FileManager.default.contentsOfDirectory(atPath: storeTrain.path))?.isEmpty == false)
        return URL(fileURLWithPath: hasLocalStore ? "Datasets/corpus_store" : "Datasets/sample")
    }

    func testOptimizerCalibrationCosineSimilarity() {
        let streamer = PFRealCorpusStreamer(baseDirectory: resolvedTestCorpusDirectory())
        let engine = OptimizerComparisonEngine()
        let res = engine.compareOptimizersOnUnifiedArchitecture(streamer: streamer, steps: 5, learningRate: 4e-4, chunkSize: 64)

        XCTAssertGreaterThan(res.adamw.sustainedThroughputBytesPerSec, 0.0)
        XCTAssertGreaterThan(res.metalQuantized.sustainedThroughputBytesPerSec, 0.0)
        XCTAssertGreaterThan(res.cosineSimilarity, 0.90, "Calibrated PFMetalOptimizerV2 must achieve >= 0.90 cosine similarity with FP32 AdamW, got \(res.cosineSimilarity)")
        XCTAssertLessThan(res.relativeL2Diff, 0.35, "Relative L2 difference must be <= 0.35, got \(res.relativeL2Diff)")
    }

    func testStatisticalBaselineEngine() {
        let streamer = PFRealCorpusStreamer(baseDirectory: resolvedTestCorpusDirectory())
        let engine = StatisticalBaselineEngine()
        let model = PFUnifiedNeuralArchitectureV1()

        let report = engine.executeComparison(streamer: streamer, neuralModel: model, evalBytes: 256)
        XCTAssertGreaterThan(report.evaluationByteCount, 0)
        XCTAssertGreaterThan(report.unigram.nllLoss, 0.0)
        XCTAssertGreaterThan(report.bigram.nllLoss, 0.0)
        XCTAssertGreaterThan(report.trigram.nllLoss, 0.0)
        XCTAssertGreaterThan(report.fiveGram.nllLoss, 0.0)
        XCTAssertGreaterThan(report.neuralUnifiedV1.nllLoss, 0.0)
        XCTAssertGreaterThanOrEqual(report.unigram.top1Accuracy, 0.0)
    }

    private func loadPhase22Checkpoint(into model: PFUnifiedNeuralArchitectureV1) {
        let ckptDir = URL(fileURLWithPath: "Checkpoints/phase22_checkpoint")
        let weightsURL = ckptDir.appendingPathComponent("phase22_weights.bin")
        if let data = try? Data(contentsOf: weightsURL),
           let pDict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: [Float]] {
            var newParams = model.parameters
            for (k, floatList) in pDict {
                if let ex = newParams[k] {
                    newParams[k] = MLXArray(floatList).reshaped(ex.shape)
                }
            }
            model.parameters = newParams
        }
    }

    func testLinguisticEmergenceBenchmarkMini() {
        let model = PFUnifiedNeuralArchitectureV1()
        loadPhase22Checkpoint(into: model)
        let bench = PFLinguisticEmergenceBenchmark()
        let report = bench.evaluateModel(model: model, checkpointPath: "Checkpoints/phase22_checkpoint", generationLength: 16)

        XCTAssertEqual(report.evaluations.count, 20)
        XCTAssertEqual(report.totalNullBytes, 0, "No corrupted null bytes (0x00) permitted in generations")
        XCTAssertGreaterThanOrEqual(report.overallPrintableRatio, 0.90, "Printable character ratio must be >= 90%")
        XCTAssertGreaterThanOrEqual(report.meanUTF8Validity, 0.95, "Clean UTF-8 validity must be >= 95%")
    }

    func testKnowledgeAcquisitionSuite() {
        let model = PFUnifiedNeuralArchitectureV1()
        loadPhase22Checkpoint(into: model)
        let suite = PFKnowledgeAcquisitionSuite()
        let report = suite.executeSuite(model: model)

        XCTAssertEqual(report.associativeRecallResult.trialsCount, 10)
        XCTAssertEqual(report.compositionalReasoningResult.trialsCount, 10)
        XCTAssertEqual(report.delayedRetrievalResult.trialsCount, 10)
        XCTAssertTrue(report.associativeRecallResult.passed, "Associative recall must achieve below uniform loss (5.40)")
    }

    func testBatchedForwardSequenceEquivalence() {
        let model = PFUnifiedNeuralArchitectureV1()
        let tokens = [Int32]([65, 66, 67, 68, 69, 70, 71, 72])
        let inputArr = MLXArray(tokens).reshaped([1, 8])

        // Batched forward sequence
        let (batchedLogits, _) = model.forwardSequence(tokens: inputArr)
        eval(batchedLogits)

        // Step by step manual forward
        var curState: PFAdaptiveMemoryV5.MemoryState? = nil
        var stepLogitsList = [MLXArray]()
        for tok in tokens {
            let (logits, nextSt, _, _) = model.forwardStep(tokenID: tok, state: curState, allowEarlyExit: false)
            eval(logits)
            curState = nextSt
            stepLogitsList.append(logits.reshaped([1, 1, 264]))
        }
        let manualLogits = concatenated(stepLogitsList, axis: 1)
        eval(manualLogits)

        let diff = abs(batchedLogits - manualLogits).max().item(Float.self)
        XCTAssertLessThan(diff, 1e-4, "Batched and sequential forward passes must match within 1e-4, got max diff: \(diff)")
    }

    func testCheckpointResumptionContinuity() throws {
        let streamer = PFRealCorpusStreamer(baseDirectory: resolvedTestCorpusDirectory())
        let model = PFUnifiedNeuralArchitectureV1()
        let config = SustainedTrainingConfiguration(sequenceLength: 64, maxSteps: 4)
        let engine = PFSustainedLearningEngineV2(model: model, streamer: streamer, config: config)

        let phase22CkptDir = URL(fileURLWithPath: "Checkpoints/phase22_checkpoint")
        if FileManager.default.fileExists(atPath: phase22CkptDir.appendingPathComponent("phase22_metadata.json").path) {
            XCTAssertNoThrow(try engine.restoreCheckpoint(from: phase22CkptDir, prefix: "phase22"))
            XCTAssertEqual(engine.totalOptimizerSteps, 120)
            XCTAssertEqual(engine.totalProcessedBytes, 7680)
        } else {
            let tempCkptDir = FileManager.default.temporaryDirectory.appendingPathComponent("pf_ckpt_continuity_\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: tempCkptDir) }
            _ = engine.train(checkpointDirectory: tempCkptDir)
            try engine.saveCheckpoint(to: tempCkptDir, prefix: "portable_test")

            let restoredModel = PFUnifiedNeuralArchitectureV1()
            let restoredEngine = PFSustainedLearningEngineV2(model: restoredModel, streamer: streamer, config: config)
            XCTAssertNoThrow(try restoredEngine.restoreCheckpoint(from: tempCkptDir, prefix: "portable_test"))
            XCTAssertEqual(restoredEngine.totalOptimizerSteps, 4)
            XCTAssertEqual(restoredEngine.totalProcessedBytes, 256)
        }
    }
}
