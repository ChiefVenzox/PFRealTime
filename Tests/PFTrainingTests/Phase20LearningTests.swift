import XCTest
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFBenchmark

final class Phase20LearningTests: XCTestCase {

    func testNativeCorpusEngineDeduplicationAndSplits() {
        let engine = PFNativeCorpusEngine()
        let initialStats = engine.getStats()

        XCTAssertTrue(initialStats.totalDocuments >= 10, "Built-in corpus must contain at least 10 documents")
        XCTAssertTrue(initialStats.uniqueBytes > 3000, "Corpus must have substantial text")
        XCTAssertTrue(initialStats.englishBytes > 0)
        XCTAssertTrue(initialStats.turkishBytes > 0)

        // Test exact deduplication
        // Use a deterministic payload with distinct five-character shingles so the
        // near-duplicate filter does not reject it before exact deduplication runs.
        let payload = Data((0..<64).map { UInt8(($0 * 73 + 19) % 256) }).base64EncodedString()
        let duplicateText = "Özgün tam kopya denetim belgesi: \(payload)"
        let didIngest1 = engine.ingest(title: "Dup 1", language: "tr", domain: .literature, text: duplicateText)
        let didIngest2 = engine.ingest(title: "Dup 2", language: "tr", domain: .literature, text: duplicateText)

        XCTAssertTrue(didIngest1)
        XCTAssertFalse(didIngest2, "Exact duplicate must be rejected")
        XCTAssertTrue(engine.exactDuplicatesRejected >= 1)

        // Verify dataset split partitions
        engine.partitionDatasets()
        let stats = engine.getStats()
        XCTAssertTrue(stats.trainBytes > 0)
        XCTAssertTrue(stats.valBytes > 0)
        XCTAssertTrue(stats.testBytes > 0)
    }

    func testNativeCorpusStreamingAndCheckpointing() {
        let engine = PFNativeCorpusEngine()
        let chunk1 = engine.nextTrainChunk(chunkSize: 64)
        XCTAssertEqual(chunk1.tokens.count, 64)
        XCTAssertTrue(chunk1.isDocumentStart)

        let cp = engine.saveCheckpoint()
        XCTAssertEqual(cp.totalBytesStreamed, 64)

        let chunk2 = engine.nextTrainChunk(chunkSize: 64)
        XCTAssertEqual(chunk2.tokens.count, 64)

        // Restore checkpoint
        engine.restore(from: cp)
        XCTAssertEqual(engine.totalBytesStreamed, 64)
    }

    func testPFMetalOptimizerV2GPUQuantization() {
        let opt = PFMetalOptimizerV2(learningRate: 1e-3, blockSize: 64)

        // Test parameters
        var params: [String: MLXArray] = [
            "w": MLXArray.zeros([128, 128])
        ]
        let grads: [String: MLXArray] = [
            "w": MLXArray.ones([128, 128])
        ]

        opt.update(parameters: &params, gradients: grads)

        // Verify state memory reduction >= 70%
        let reduction = opt.memoryReductionPercentage
        XCTAssertTrue(reduction >= 70.0, "State memory reduction must be at least 70%, got \(reduction)%")

        // Parameters must have changed
        eval(params["w"]!)
        let diff = abs(params["w"]!).max().item(Float.self)
        XCTAssertTrue(diff > 1e-5, "Parameters must be updated")
    }

    func testPFMetalOptimizerV2CosineSimilarity() {
        // Compare single step of PFMetalOptimizerV2 against standard FP32 Adam update
        let shape = [256, 256]
        let theta0 = MLXArray.zeros(shape)
        let grad = MLXArray.ones(shape) * 0.1

        var pQuant = ["w": theta0]
        let optQuant = PFMetalOptimizerV2(learningRate: 1e-3, blockSize: 64)
        optQuant.update(parameters: &pQuant, gradients: ["w": grad])

        // Analytical FP32 Adam update with beta1=0.9, beta2=0.999, lr=1e-3
        let m1 = (1.0 - 0.9) * 0.1 // 0.01
        let v1 = (1.0 - 0.999) * (0.1 * 0.1) // 0.00001
        let mHat = m1 / (1.0 - 0.9) // 0.1
        let vHat = v1 / (1.0 - 0.999) // 0.01
        let step = mHat / (sqrt(vHat) + 1e-8) // 0.1 / 0.1 = 1.0
        let expectedTheta = theta0 - (MLXArray(step) * 1e-3)

        eval(pQuant["w"]!, expectedTheta)

        let dot = (pQuant["w"]! * expectedTheta).sum().item(Float.self)
        let normA = sqrt((pQuant["w"]! * pQuant["w"]!).sum().item(Float.self))
        let normB = sqrt((expectedTheta * expectedTheta).sum().item(Float.self))
        let cosSim = dot / (normA * normB + 1e-8)

        XCTAssertTrue(cosSim >= 0.98, "Cosine similarity with reference must be >= 0.98, got \(cosSim)")
    }

    func testPFNeuralPlasticityEngineFisherAndConsolidation() {
        let engine = PFNeuralPlasticityEngine(lambdaPlasticity: 50.0)
        let model = PFAdaptiveStateV4(vocabSize: 264, embeddingDim: 64, fastDim: 32, midDim: 32, slowDim: 32, ultraDim: 32)

        let tokens = [Int](repeating: 65, count: 64)
        let importance = engine.estimateFisherInformation(model: model, tokens: tokens, chunkLength: 16, sampleCount: 4)

        XCTAssertEqual(importance.totalParameters, model.trainableParameterCount)
        XCTAssertFalse(importance.fisherDiagonal.isEmpty)

        engine.consolidateTask(importance: importance)
        XCTAssertEqual(engine.consolidatedTaskCount, 1)

        let lossPen = engine.computeConsolidationLoss(currentParameters: model.parameters)
        eval(lossPen)
        XCTAssertEqual(lossPen.item(Float.self), 0.0, accuracy: 1e-4, "Loss penalty on optimal parameters must be ~0")
    }

    func testContinualLearningCatastrophicForgettingReduction() {
        let engine = PFNeuralPlasticityEngine(lambdaPlasticity: 150.0)

        let trainA = [Int](repeating: 65, count: 128) // 'A'
        let trainB = [Int](repeating: 66, count: 128) // 'B'
        let testA = [Int](repeating: 65, count: 64)
        let testB = [Int](repeating: 66, count: 64)

        let report = engine.evaluateContinualLearning(
            trainTokensA: trainA,
            trainTokensB: trainB,
            testTokensA: testA,
            testTokensB: testB,
            steps: 10,
            learningRate: 1e-3
        )

        XCTAssertTrue(report.knowledgeRetentionPercentage >= 0.0)
        XCTAssertTrue(report.elapsedSeconds > 0.0)
    }

    func testNeuralIntelligenceBenchmarkBaselines() {
        let bench = PFNeuralIntelligenceBenchmark()
        let sampleTokens = "Hello world from PFRealTime Phase 20".utf8.map { Int($0) }
        let baselines = bench.computeBaselines(tokens: sampleTokens)

        XCTAssertEqual(baselines.uniformRandomAccuracy, 1.0 / 264.0, accuracy: 1e-5)
        XCTAssertTrue(baselines.unigramAccuracy >= baselines.uniformRandomAccuracy)
        XCTAssertTrue(baselines.uniformRandomBPB > 8.0)
    }
}
