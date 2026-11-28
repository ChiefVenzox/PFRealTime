import XCTest
import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

final class Phase16PretrainingTests: XCTestCase {
    func testDeterministicTrainingResumption() throws {
        // Build model
        let modelRef = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 96)
        let initialWeights = modelRef.parameters

        let dummyTokens = [UInt8]("PFRealTime determinism verification sequence across recurrent states.".utf8)
        let inSlice = Array(dummyTokens[0..<32])
        let tgtSlice = Array(dummyTokens[1..<33])
        let inArr = MLXArray(inSlice.map { Int32($0) }).reshaped([1, 32])
        let tgtArr = MLXArray(tgtSlice.map { Int32($0) }).reshaped([1, 32])

        // 1. Uninterrupted Run: 6 steps
        let configRef = PretrainingConfiguration(
            batchSize: 1,
            sequenceLength: 32,
            learningRate: 1e-3,
            minLearningRate: 1e-4,
            warmupSteps: 2,
            maxSteps: 6,
            gradientAccumulationSteps: 1
        )
        let engineRef = PFPretrainingEngine(model: modelRef, config: configRef)
        var refLosses = [Float]()
        for _ in 0..<6 {
            let res = engineRef.trainBatch(inputs: inArr, targets: tgtArr)
            refLosses.append(res.loss)
        }

        // 2. Interrupted Run: 3 steps, checkpoint, reload, 3 steps
        let modelRes = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 96)
        modelRes.parameters = initialWeights
        let configRes = PretrainingConfiguration(
            batchSize: 1,
            sequenceLength: 32,
            learningRate: 1e-3,
            minLearningRate: 1e-4,
            warmupSteps: 2,
            maxSteps: 6,
            gradientAccumulationSteps: 1
        )
        let engineRes = PFPretrainingEngine(model: modelRes, config: configRes)
        var resLosses = [Float]()
        for _ in 0..<3 {
            let res = engineRes.trainBatch(inputs: inArr, targets: tgtArr)
            resLosses.append(res.loss)
        }

        // Save checkpoint
        let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try engineRes.saveCheckpoint(to: tempDir)

        // Reload into a fresh engine instance
        let modelReloaded = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 96)
        let engineReloaded = PFPretrainingEngine(model: modelReloaded, config: configRes)
        try engineReloaded.loadCheckpoint(from: tempDir)

        // Continue steps 4..6
        for _ in 0..<3 {
            let res = engineReloaded.trainBatch(inputs: inArr, targets: tgtArr)
            resLosses.append(res.loss)
        }

        try? FileManager.default.removeItem(at: tempDir)

        XCTAssertEqual(refLosses.count, 6)
        XCTAssertEqual(resLosses.count, 6)
        for i in 0..<6 {
            XCTAssertEqual(refLosses[i], resLosses[i], accuracy: 1e-4, "Step \(i) loss must match between reference and resumed execution.")
        }
    }

    func testCorpusPipelineDeduplicationAndSplitting() {
        let pipeline = CorpusPipeline()
        let doc1 = ProvenanceCorpusDocument(
            sourceTitle: "Test Article 1",
            sourceURL: "https://example.com/1",
            language: "tr",
            domain: "science",
            contentText: "Yapay sinir ağları doğal dil modellerinde yüksek başarı göstermektedir."
        )
        let docDuplicate = ProvenanceCorpusDocument(
            sourceTitle: "Duplicate Article",
            sourceURL: "https://example.com/dup",
            language: "tr",
            domain: "science",
            contentText: "Yapay sinir ağları doğal dil modellerinde yüksek başarı göstermektedir."
        )
        let doc2 = ProvenanceCorpusDocument(
            sourceTitle: "Test Article 2",
            sourceURL: "https://example.com/2",
            language: "en",
            domain: "literature",
            contentText: "Recurrent state space models execute parallel linear scans over associative algebra."
        )

        XCTAssertTrue(pipeline.ingest(document: doc1))
        XCTAssertFalse(pipeline.ingest(document: docDuplicate), "Exact duplicate document must be rejected.")
        XCTAssertTrue(pipeline.ingest(document: doc2))
        XCTAssertEqual(pipeline.documentCount, 2)

        let pureBytes = pipeline.exportPureTextBytes()
        let splits = pipeline.generateSplits(pureBytes: pureBytes)
        XCTAssertGreaterThan(splits.train.count, 0)
        XCTAssertEqual(splits.train.count + splits.val.count + splits.test.count, pureBytes.count)
    }

    func testWholeModelVsExpertSparsityDistinction() {
        let v3 = PFUnifiedStateV3(vocabSize: 264, embeddingDim: 64, hiddenDim: 64, numExperts: 4, topK: 1)
        let bState = MLXArray.zeros([1, 64])
        let mState = MLXArray.zeros([1, 64])
        let eStates = [MLXArray](repeating: MLXArray.zeros([1, 64]), count: 4)
        let matState = v3.matrixMemory.initialMatrixState()

        for _ in 0..<10 {
            _ = v3.step(token: 65, byteState: bState, macroState: mState, expertStates: eStates, matrixState: matState)
        }

        let expertRatio = v3.stats.expertSparsityRatio
        let wholeRatio = v3.stats.wholeModelSparsityRatio

        // Expert FLOP savings: 3 of 4 experts bypassed = 75%
        XCTAssertEqual(expertRatio, 0.75, accuracy: 1e-4)
        // Whole-model savings must be strictly less than 75% due to fixed layers (embedding, router, matrix memory, LM head)
        XCTAssertLessThan(wholeRatio, expertRatio, "Whole-model savings must account for non-expert layers and be less than raw expert sparsity.")
        XCTAssertGreaterThan(wholeRatio, 0.0, "Whole model savings must be positive.")
    }

    func testScheduledLearningRateWarmupAndCosineDecay() {
        let model = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 96)
        let config = PretrainingConfiguration(
            learningRate: 1e-3,
            minLearningRate: 1e-5,
            warmupSteps: 10,
            maxSteps: 100
        )
        let engine = PFPretrainingEngine(model: model, config: config)

        let lrStart = engine.computeScheduledLR(step: 0)
        let lrMidWarmup = engine.computeScheduledLR(step: 5)
        let lrPeak = engine.computeScheduledLR(step: 10)
        let lrEnd = engine.computeScheduledLR(step: 100)

        XCTAssertLessThan(lrStart, lrMidWarmup)
        XCTAssertLessThan(lrMidWarmup, lrPeak)
        XCTAssertEqual(lrPeak, 1e-3, accuracy: 1e-5)
        XCTAssertEqual(lrEnd, 1e-5, accuracy: 1e-5)
    }
}
