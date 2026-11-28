import XCTest
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFBenchmark

final class Phase21ArchitectureTests: XCTestCase {

    func testPFAdaptiveMemoryV5StepAndTimescales() {
        let mem = PFAdaptiveMemoryV5(
            embeddingDim: 128,
            fastDim: 32,
            midDim: 32,
            slowDim: 32,
            ultraDim: 32,
            keyDim: 32,
            valDim: 32
        )

        let rF = mem.computeRetention(r: mem.bR_fast)
        let rM = mem.computeRetention(r: mem.bR_mid)
        let rS = mem.computeRetention(r: mem.bR_slow)
        let rU = mem.computeRetention(r: mem.bR_ultra)
        eval(rF, rM, rS, rU)

        let f = rF.mean().item(Float.self)
        let m = rM.mean().item(Float.self)
        let s = rS.mean().item(Float.self)
        let u = rU.mean().item(Float.self)

        XCTAssertTrue(f < m, "Fast retention (\(f)) must be less than Mid (\(m))")
        XCTAssertTrue(m < s, "Mid retention (\(m)) must be less than Slow (\(s))")
        XCTAssertTrue(s < u, "Slow retention (\(s)) must be less than Ultra (\(u))")

        // Exact half-life checks: t_{1/2} = ln(2) / -ln(a)
        let tFast = log(2.0) / -log(f)
        let tUltra = log(2.0) / -log(u)
        XCTAssertTrue(tFast < 1.0, "Fast half-life must be < 1 byte (got \(tFast))")
        XCTAssertTrue(tUltra > 1000.0, "Ultra half-life must exceed 1000 bytes (got \(tUltra))")

        // Single step test
        let x = MLXArray.ones([1, 128]) * 0.1
        let state0 = mem.initialMemoryState(batchSize: 1)
        let (out, state1) = mem.step(x: x, state: state0)
        eval(out, state1.sFast, state1.matrixMem)

        XCTAssertEqual(out.shape, [1, mem.stateDim])
        XCTAssertEqual(state1.matrixMem.shape, [1, 32, 32])
        XCTAssertFalse(out.sum().item(Float.self).isNaN)
    }

    func testPFNeuralRepresentationEngineProbing() {
        let engine = PFNeuralRepresentationEngine(hiddenDim: 64)
        let sampleModel = PFUnifiedNeuralArchitectureV1(
            vocabSize: 264,
            embeddingDim: 64,
            stage1Dim: 48,
            stage2Dim: 48,
            stage3Dim: 64
        )

        let sampleTexts = [
            "Apple Silicon M5 Mac OS X Swift 6 MLX",
            "Turkce dogal dil yapisi ve buyuk unlu uyumu."
        ]

        // Multi-scale probing battery
        let probeResults = engine.evaluateRepresentationBattery(model: sampleModel, sampleTexts: sampleTexts)
        XCTAssertEqual(probeResults.count, 4, "Must probe all 4 scale tasks")

        for res in probeResults {
            XCTAssertTrue(res.probeAccuracy >= 0.0 && res.probeAccuracy <= 1.0)
            XCTAssertTrue(res.probeAccuracy > res.chanceAccuracy, "Probe accuracy must exceed chance")
            XCTAssertFalse(res.probeAccuracy.isNaN)
        }

        // Probing individual vectors
        let h = MLXRandom.normal([1, 64])
        let (byteLogits, bytePred) = engine.probeByteCategory(hidden: h)
        eval(byteLogits)
        XCTAssertEqual(byteLogits.shape, [1, 4])
        XCTAssertTrue(bytePred >= 0 && bytePred < 4)

        // Representational Similarity Analysis
        let h1 = MLXRandom.normal([1, 64])
        let h2 = MLXRandom.normal([1, 64])
        let selfSim = engine.computeRepresentationalSimilarity(h1: h1, h2: h1)
        let crossSim = engine.computeRepresentationalSimilarity(h1: h1, h2: h2)
        XCTAssertEqual(selfSim, 1.0, accuracy: 1e-4, "Self-similarity must be 1.0")
        XCTAssertTrue(crossSim >= -1.0 && crossSim <= 1.0)
    }

    func testPFUnifiedNeuralArchitectureV1ForwardAndLoss() {
        let arch = PFUnifiedNeuralArchitectureV1(
            vocabSize: 264,
            embeddingDim: 64,
            stage1Dim: 48,
            stage2Dim: 48,
            stage3Dim: 64,
            ablation: .fullyIntegrated
        )

        XCTAssertTrue(arch.parameterCount > 50_000, "Parameter count must be non-trivial")

        // Forward sequence
        let tokens = MLXArray([Int32(65), Int32(66), Int32(67), Int32(68)]).reshaped([1, 4])
        let (logits, finalState) = arch.forwardSequence(tokens: tokens, isDocumentStart: true)
        eval(logits, finalState.sFast)

        XCTAssertEqual(logits.shape, [1, 4, 264])
        XCTAssertFalse(logits.sum().item(Float.self).isNaN)

        // Loss computation
        let (lossVal, _) = arch.loss(tokens: tokens, isDocumentStart: true)
        eval(lossVal)
        let l = lossVal.item(Float.self)
        XCTAssertFalse(l.isNaN)
        XCTAssertTrue(l > 0.0)

        // Reset token 258 behavior
        let resetTokens = MLXArray([Int32(65), Int32(ByteEncoder.resetTokenId), Int32(66)]).reshaped([1, 3])
        let (resetLogits, resetState) = arch.forwardSequence(tokens: resetTokens, isDocumentStart: false)
        eval(resetLogits, resetState.sFast)
        XCTAssertEqual(resetLogits.shape, [1, 3, 264])
    }

    func testPFUnifiedNeuralArchitectureV1Ablations() {
        for ablation in UnifiedArchitectureAblation.allCases {
            let model = PFUnifiedNeuralArchitectureV1(
                vocabSize: 264,
                embeddingDim: 32,
                stage1Dim: 32,
                stage2Dim: 32,
                stage3Dim: 32,
                ablation: ablation
            )

            let (logits, _, exitStage, ent) = model.forwardStep(tokenID: 65, state: nil, allowEarlyExit: true)
            eval(logits)
            XCTAssertEqual(logits.shape, [1, 264])
            XCTAssertTrue(exitStage >= 1 && exitStage <= 3)
            XCTAssertFalse(ent.isNaN)
        }
    }

    func testPFUnifiedIntelligenceBenchmarkV2Baselines() {
        let bench = PFUnifiedIntelligenceBenchmarkV2()
        let testTokens = Array("Quick brown fox jumps over the lazy dog. Swift 6 on Apple M5.".utf8).map { Int($0) }
        let baselines = bench.computeBaselines(tokens: testTokens)

        XCTAssertEqual(baselines.uniformRandomAccuracy, 1.0 / 264.0, accuracy: 1e-5)
        XCTAssertEqual(baselines.uniformRandomBPB, Float(log2(264.0)), accuracy: 1e-4)
        XCTAssertTrue(baselines.unigramAccuracy >= baselines.uniformRandomAccuracy)
        XCTAssertTrue(baselines.bigramAccuracy >= 0.0)

        // Wilson CI verification
        let ci = PFUnifiedIntelligenceBenchmarkV2.computeWilsonCI(k: 50, n: 100)
        XCTAssertTrue(ci.lower >= 0.35 && ci.lower <= 0.45)
        XCTAssertTrue(ci.upper >= 0.55 && ci.upper <= 0.65)
        XCTAssertTrue(ci.lower < ci.upper)
    }
}
