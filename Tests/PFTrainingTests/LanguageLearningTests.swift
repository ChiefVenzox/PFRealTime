import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFTraining
@testable import PFRuntime
@testable import PFGrowth

final class LanguageLearningTests: XCTestCase {

    override func setUp() {
        super.setUp()
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
    }

    func testDocumentDeduplication() {
        let engine = DatasetEngine(chunkLength: 32)
        let doc1 = "Yapay zeka motoru gerçek zamanlı bayt akışını kesintisiz işler."
        let doc2 = "The neural engine processes continuous byte streams incrementally."

        XCTAssertTrue(engine.addDocument(text: doc1, domain: .turkish))
        XCTAssertTrue(engine.addDocument(text: doc2, domain: .english))

        // Re-adding exact doc1 must be rejected
        XCTAssertFalse(engine.addDocument(text: doc1, domain: .turkish), "Duplicate document must be rejected")
        XCTAssertEqual(engine.documents.count, 2)
    }

    func testNearDuplicateDetectionAndSplitIsolation() {
        let engine = DatasetEngine(chunkLength: 16)
        engine.nearDuplicateThreshold = 0.70

        let baseText = "The quick brown fox jumps over the lazy dog and runs away into the forest."
        let nearDuplicate = "The quick brown fox jumps over the lazy dog and runs away into the trees."
        let distinctText = "A completely different sentence about quantum mechanics and particle physics."

        // Add base text to train
        engine.addDocument(text: baseText, domain: .english)
        // Add near-duplicate (will end up in candidate splits)
        engine.addDocument(text: nearDuplicate, domain: .english)
        engine.addDocument(text: distinctText, domain: .english)

        // Split: 1 doc to train, 1 candidate to val, 1 candidate to test
        engine.finalizeSplits(trainRatio: 0.34, valRatio: 0.33, testRatio: 0.33, enforceNearDuplicateFilter: true)

        XCTAssertGreaterThan(engine.nearDuplicatesFilteredCount, 0, "Near-duplicate must be detected and filtered from val/test")
    }

    func testDocumentBoundaryPreservation() {
        let engine = DatasetEngine(chunkLength: 32)
        engine.addDocument(text: "Doc A", domain: .english)
        engine.addDocument(text: "Doc B", domain: .english)
        engine.finalizeSplits(trainRatio: 1.0, valRatio: 0.0, testRatio: 0.0, enforceNearDuplicateFilter: false)

        let eosToken = ByteEncoder.eosTokenId
        let eosOccurrences = engine.trainTokens.filter { $0 == eosToken }.count
        XCTAssertEqual(eosOccurrences, 2, "Each document must end with explicit <EOS> boundary token")
    }

    func testNGramBaselineEvaluation() {
        let baseline = ByteNGramBaseline(n: 3, vocabSize: 264, smoothingAlpha: 0.1)
        let trainText = "The recurrent neural engine processes data byte by byte continuously."
        let testText = "The recurrent neural engine processes unseen tokens."

        let encoder = ByteEncoder()
        let trainTokens = encoder.encode(text: trainText, appendEOS: true)
        let testTokens = encoder.encode(text: testText, appendEOS: true)

        baseline.train(tokens: trainTokens)
        let evalResult = baseline.evaluate(tokens: testTokens)

        XCTAssertGreaterThan(evalResult.loss, 0.0, "Loss must be positive")
        XCTAssertGreaterThan(evalResult.bpc, 0.0, "BPC must be positive")
        XCTAssertGreaterThanOrEqual(evalResult.accuracy, 0.0, "Accuracy must be >= 0")
        XCTAssertLessThanOrEqual(evalResult.accuracy, 1.0, "Accuracy must be <= 1")
    }

    func testGradientPropagationAcrossAllLayers() {
        let config = ModelConfiguration(profile: .micro, temporal: .disabled)
        let model = PFRealTimeModel(config: config)
        let trainer = Trainer(model: model, config: TrainingConfiguration(learningRate: 0.01))

        var state = model.createInitialState()
        let encoder = ByteEncoder()
        let tokens = encoder.encode(text: "Real-time stateful computation")
        let inputs = MLXArray(tokens.dropLast().map { Int32($0) }).reshaped([1, tokens.count - 1])
        let targets = MLXArray(tokens.dropFirst().map { Int32($0) }).reshaped([1, tokens.count - 1])

        let (loss, updateNorm, gradNorm, layerNorms) = trainer.trainStepDetailed(
            inputs: inputs,
            targets: targets,
            state: &state
        )

        XCTAssertGreaterThan(loss, 0.0, "Loss must be positive")
        XCTAssertGreaterThan(gradNorm, 0.0, "Global gradient norm must be positive")
        XCTAssertGreaterThan(updateNorm, 0.0, "Parameter update norm must be positive")

        // Check key layer tensors have non-zero gradients
        XCTAssertGreaterThan(layerNorms["embedding.weight"] ?? 0, 0, "Embedding gradients must propagate")
        XCTAssertGreaterThan(layerNorms["memoryCell.layer_0_wInput"] ?? 0, 0, "Layer 0 input weight gradients must propagate")
        XCTAssertGreaterThan(layerNorms["memoryCell.layer_0_wState"] ?? 0, 0, "Layer 0 state weight gradients must propagate")
        XCTAssertGreaterThan(layerNorms["memoryCell.layer_1_wState"] ?? 0, 0, "Layer 1 state weight gradients must propagate")
        XCTAssertGreaterThan(layerNorms["output.wOut"] ?? 0, 0, "Output projection gradients must propagate")
    }

    func testParameterWeightChangeVerification() {
        let config = ModelConfiguration(profile: .micro, temporal: .disabled)
        let model = PFRealTimeModel(config: config)
        let trainer = Trainer(model: model, config: TrainingConfiguration(learningRate: 0.05))

        let oldWeights = model.parameters["output.wOut"]!.asArray(Float.self)

        var state = model.createInitialState()
        let inputs = MLXArray([Int32(65), Int32(66), Int32(67)]).reshaped([1, 3])
        let targets = MLXArray([Int32(66), Int32(67), Int32(68)]).reshaped([1, 3])

        _ = trainer.trainStep(inputs: inputs, targets: targets, state: &state)

        let newWeights = model.parameters["output.wOut"]!.asArray(Float.self)
        var hasChanged = false
        for (w0, w1) in zip(oldWeights, newWeights) {
            if abs(w0 - w1) > 1e-6 {
                hasChanged = true
                break
            }
        }
        XCTAssertTrue(hasChanged, "Model parameters must change after optimizer update step")
    }

    func testTBPTTTruncationEffects() {
        let config = ModelConfiguration(profile: .micro, temporal: .disabled)
        let text = "Truncated backpropagation through time across multiple length regimes."
        let encoder = ByteEncoder()
        let tokens = encoder.encode(text: text)

        let lengths = [8, 16, 32]
        var losses: [Float] = []

        for len in lengths {
            let model = PFRealTimeModel(config: config)
            let trainer = Trainer(model: model, config: TrainingConfiguration(learningRate: 0.01))
            var state = model.createInitialState()

            let inp = MLXArray(tokens.prefix(len).map { Int32($0) }).reshaped([1, len])
            let tgt = MLXArray(tokens.dropFirst().prefix(len).map { Int32($0) }).reshaped([1, len])

            let (loss, _) = trainer.trainStep(inputs: inp, targets: tgt, state: &state)
            losses.append(loss)
            XCTAssertFalse(loss.isNaN, "Loss for chunk length \(len) must not be NaN")
        }

        XCTAssertEqual(losses.count, 3)
    }

    func testScalingCalculatorExactParameterCounts() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: true)
        let actualParams = model.trainableParameterCount
        let calculatedParams = ScalingCalculator.calculateExactParameters(
            layers: 2,
            hiddenDim: 96,
            embeddingDim: 64,
            vocabSize: 264,
            temporalEnabled: true
        )

        XCTAssertEqual(actualParams, calculatedParams, "ScalingCalculator exact count must match instantiated model")
        XCTAssertEqual(actualParams, 117_448, "Micro model parameter count must be exactly 117,448")
    }

    func testPFRT1MProfileParameterCount() {
        let model = PFRealTimeModel(profile: .pfrt1M, temporalEnabled: false)
        let actualParams = model.trainableParameterCount
        let calculated = ScalingCalculator.calculateExactParameters(
            layers: ModelProfile.pfrt1M.layers,
            hiddenDim: ModelProfile.pfrt1M.hiddenDim,
            embeddingDim: ModelProfile.pfrt1M.embeddingDim,
            vocabSize: 264,
            temporalEnabled: false
        )

        XCTAssertEqual(actualParams, calculated, "PFRT-1M actual parameters must match ScalingCalculator")
        let target = 1_000_000
        let diffPct = abs(Double(actualParams - target)) / Double(target)
        XCTAssertLessThan(diffPct, 0.05, "PFRT-1M parameter count (\(actualParams)) must be within 5% of 1,000,000")
    }

    func testAllProfileParameterCountsWithin5PercentTolerance() {
        let targets: [ModelProfile: Double] = [
            .micro:    117_000,
            .pfrt1M:   1_000_000,
            .pfrt10M:  10_000_000,
            .pfrt50M:  50_000_000,
            .pfrt124M: 124_000_000,
            .pfrt500M: 500_000_000,
            .pfrt1B:   1_000_000_000,
        ]

        for profile in ModelProfile.allCases {
            guard let target = targets[profile] else { continue }
            let count = Double(ScalingCalculator.calculateExactParameters(
                layers: profile.layers,
                hiddenDim: profile.hiddenDim,
                embeddingDim: profile.embeddingDim,
                vocabSize: 264,
                temporalEnabled: false
            ))

            let diffPct = abs(count - target) / target
            XCTAssertLessThan(diffPct, 0.05, "Profile \(profile.rawValue) (\(Int(count))) must be within 5% of target (\(Int(target))), got diff \(diffPct * 100)%")
        }
    }

    func testMemoryRetentionAuditStructure() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let evaluator = GeneralizationEvaluator()

        let results = evaluator.auditMemoryRetention(
            model: model,
            distances: [16, 32],
            numExamplesPerDistance: 5,
            seed: 42
        )

        XCTAssertEqual(results.count, 2)
        XCTAssertEqual(results[0].totalEvaluated, 5)
        XCTAssertGreaterThanOrEqual(results[0].exactMatchAccuracy, 0.0)
        XCTAssertLessThanOrEqual(results[0].exactMatchAccuracy, 1.0)
    }

    func testGradientDecayAuditStructure() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let evaluator = GeneralizationEvaluator()

        let results = evaluator.auditTBPTTGradientDecay(
            model: model,
            truncationLengths: [8, 16]
        )

        XCTAssertEqual(results.count, 2)
        XCTAssertGreaterThan(results[0].globalGradientNorm, 0.0)
        XCTAssertGreaterThan(results[1].globalGradientNorm, 0.0)
    }

    func testPerplexityCalculationFormula() {
        let baseline = ByteNGramBaseline(n: 3, vocabSize: 264)
        let tokens = [72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100]
        baseline.train(tokens: tokens)
        let res = baseline.evaluateDetailed(tokens: tokens)

        let expectedPpl = exp(res.totalLoss)
        XCTAssertEqual(res.totalPerplexity, expectedPpl, accuracy: 1e-4, "PPL must equal exp(Loss)")
    }

    func testTTFBvsTTFCDistinction() {
        MLXRandom.seed(42)
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let engine = InferenceEngine(model: model)
        let evaluator = GeneralizationEvaluator()

        let (ttfb, ttfc, firstByte, _) = evaluator.measureTTFBAndTTFC(engine: engine, prompt: "Test prompt")

        XCTAssertGreaterThan(ttfb, 0.0, "TTFB must be positive")
        XCTAssertGreaterThan(ttfc, 0.0, "TTFC must be positive")
        XCTAssertNotNil(firstByte, "First byte must be produced")
    }

    func testMultiTimescaleModelParameterCountsWithin5PercentTolerance() {
        let m1 = PFRealTimeModel(profile: .micro, temporalEnabled: false, memoryArchitecture: .standardMicro)
        let m2 = PFRealTimeModel(profile: .micro, temporalEnabled: false, memoryArchitecture: .twoTimescale)
        let m3 = PFRealTimeModel(profile: .micro, temporalEnabled: false, memoryArchitecture: .threeTimescale)

        let p1 = m1.trainableParameterCount
        let p2 = m2.trainableParameterCount
        let p3 = m3.trainableParameterCount

        XCTAssertEqual(p1, 117_192, "1-Scale Micro must have exactly 117,192 parameters")

        let d1 = Double(p1)
        let d2 = Double(p2)
        let d3 = Double(p3)

        let diff2 = abs(d2 - d1) / d1 * 100.0
        let diff3 = abs(d3 - d1) / d1 * 100.0

        XCTAssertLessThan(diff2, 5.0, "2-Scale count (\(p2)) must be within 5% of baseline (\(p1)), got \(diff2)%")
        XCTAssertLessThan(diff3, 5.0, "3-Scale count (\(p3)) must be within 5% of baseline (\(p1)), got \(diff3)%")
    }

    func testPFRT1MArchitecturesParameterCountsWithin5PercentTolerance() {
        let m1 = PFRealTimeModel(profile: .pfrt1M, temporalEnabled: false, memoryArchitecture: .standardMicro)
        let m2 = PFRealTimeModel(profile: .pfrt1M, temporalEnabled: false, memoryArchitecture: .twoTimescale)
        let m3 = PFRealTimeModel(profile: .pfrt1M, temporalEnabled: false, memoryArchitecture: .threeTimescale)

        let p1 = m1.trainableParameterCount
        let p2 = m2.trainableParameterCount
        let p3 = m3.trainableParameterCount

        // 1-Scale 1M registered parameter count
        XCTAssertEqual(p1, 1_031_784, "1-Scale 1M must have 1,031,784 parameters")

        let d1 = Double(p1)
        let d2 = Double(p2)
        let d3 = Double(p3)

        let diff2 = abs(d2 - d1) / d1 * 100.0
        let diff3 = abs(d3 - d1) / d1 * 100.0

        XCTAssertLessThan(diff2, 5.0, "1M 2-Scale count (\(p2)) must be within 5% of baseline (\(p1)), got \(diff2)%")
        XCTAssertLessThan(diff3, 5.0, "1M 3-Scale count (\(p3)) must be within 5% of baseline (\(p1)), got \(diff3)%")
    }

    func testPFRT10MProfileParameterCount() {
        let model10M = PFRealTimeModel(profile: .pfrt10M, temporalEnabled: false)
        let actualParams = model10M.trainableParameterCount

        // Verify count is 10,321,640, within 3.3% of 10,000,000 target (< 5% tolerance)
        XCTAssertEqual(actualParams, 10_321_640, "PFRT-10M must have 10,321,640 registered parameters")

        let target = 10_000_000.0
        let diffPct = abs(Double(actualParams) - target) / target * 100.0
        XCTAssertLessThan(diffPct, 5.0, "PFRT-10M parameter count must be within 5% of 10M target, got \(diffPct)%")
    }

    func testFunctionPreservingDepthExpansionEquivalence() {
        let baseConfig = ModelConfiguration(
            profile: .micro,
            customLayers: 2,
            customHiddenDim: 64,
            customEmbeddingDim: 64,
            vocabSize: 264,
            temporal: TemporalConfiguration(enabled: false),
            memoryArchitecture: .standardMicro
        )
        let baseModel = PFRealTimeModel(config: baseConfig)

        let expandedConfig = ModelConfiguration(
            profile: .micro,
            customLayers: 4,
            customHiddenDim: 64,
            customEmbeddingDim: 64,
            vocabSize: 264,
            temporal: TemporalConfiguration(enabled: false),
            memoryArchitecture: .standardMicro
        )
        let expandedModel = PFRealTimeModel(config: expandedConfig)

        ModelExpansion.expandDepthFunctionPreserving(source: baseModel, destination: expandedModel)

        let testTokens = [72, 101, 108, 108, 111] // "Hello"
        let (maxDiff, mse, isPreserved) = WarmStartWeightMigration.verifyOutputEquivalence(
            source: baseModel,
            destination: expandedModel,
            testTokens: testTokens,
            tolerance: 1e-4
        )

        XCTAssertTrue(isPreserved, "Depth expansion with identity-initialized residual blocks must preserve function within tolerance")
        XCTAssertLessThan(maxDiff, 1e-4, "Max logit difference must be < 1e-4, got \(maxDiff)")
        XCTAssertLessThan(mse, 1e-6, "MSE must be < 1e-6, got \(mse)")
    }

    func testModelExpansionMultiSeedEquivalence() {
        let baseConfig = ModelConfiguration(profile: .micro, customLayers: 2, customHiddenDim: 64, customEmbeddingDim: 64, temporal: .disabled)
        let baseModel = PFRealTimeModel(config: baseConfig)
        let expConfig = ModelConfiguration(profile: .micro, customLayers: 4, customHiddenDim: 64, customEmbeddingDim: 64, temporal: .disabled)
        let expModel = PFRealTimeModel(config: expConfig)

        ModelExpansion.expandDepthFunctionPreserving(source: baseModel, destination: expModel)

        let (allPass, maxObsDiff, maxObsMSE) = ModelExpansion.verifyMultiSeedEquivalence(
            source: baseModel,
            destination: expModel,
            seeds: [42, 99, 777],
            sequenceLength: 16,
            tolerance: 1e-3
        )

        XCTAssertTrue(allPass, "All seeds must preserve function")
        XCTAssertLessThan(maxObsDiff, 1e-3, "Max observed diff across all seeds must be < 1e-3")
        XCTAssertLessThan(maxObsMSE, 1e-5, "Max observed MSE across all seeds must be < 1e-5")
    }

    func testModelExpansionLayerGradients() {
        let expConfig = ModelConfiguration(profile: .micro, customLayers: 4, customHiddenDim: 64, customEmbeddingDim: 64, temporal: .disabled)
        let expModel = PFRealTimeModel(config: expConfig)

        let (allLayersHaveGrads, layerNorms) = ModelExpansion.verifyLayerGradientPropagation(model: expModel)
        XCTAssertTrue(allLayersHaveGrads, "All layers (including newly added layers) must receive non-zero gradients")
        XCTAssertEqual(layerNorms.count, 4, "Must record gradient norm for all 4 layers")
        for (k, v) in layerNorms {
            XCTAssertGreaterThan(v, 1e-9, "\(k) gradient norm must be > 0, got \(v)")
        }
    }

    func testSelectiveMemoryRecallAtDistances() {
        let validator = SelectiveMemoryValidator(embeddingDim: 32, hiddenDim: 48, vocabSize: 264)
        let metrics = validator.evaluateDistances(distances: [16, 32], examplesPerDistance: 3, seed: 100)

        XCTAssertEqual(metrics.count, 2)
        XCTAssertEqual(metrics[0].distance, 16)
        XCTAssertEqual(metrics[1].distance, 32)
        XCTAssertGreaterThan(metrics[0].meanWriteGateKey, 0.0)
        XCTAssertGreaterThan(metrics[0].stateRetentionRatio, 0.0)
    }

    func testModeCollapseLogitEntropy() {
        let analyzer = ModeCollapseAnalyzer()
        let B = 1
        let T = 4
        let V = 264
        // Uniform logits produce log2(264) ≈ 8.044 bits of entropy
        let uniformLogits = MLXArray.zeros([B, T, V])
        let res = analyzer.measureLogitEntropy(logits: uniformLogits)

        let expectedEntropy = log(Float(V)) / log(Float(2.0))
        XCTAssertEqual(res.meanEntropyBits, expectedEntropy, accuracy: 1e-3, "Uniform logits must have log2(V) entropy")
        XCTAssertEqual(res.lowEntropyRatio, 0.0, "Uniform logits must not have low entropy positions")
    }
}

