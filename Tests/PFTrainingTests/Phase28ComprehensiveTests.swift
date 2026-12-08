import XCTest
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

final class Phase28ComprehensiveTests: XCTestCase {

    /// 1. Verifies `PFUnifiedNeuralArchitectureV3_10M_Delta` parameter budget (~10.13M), V2->V3 backbone transfer,
    ///    and lossless atomic checkpoint bundle + `PFFP32MetalAdamW` binary state round-trip.
    func testV3DeltaArchitectureBackboneTransferAndCheckpointRoundTrip() throws {
        let v2 = PFUnifiedNeuralArchitectureV2_10M()
        let v3 = PFUnifiedNeuralArchitectureV3_10M_Delta()
        XCTAssertEqual(v2.parameterCount, 10_130_329)
        XCTAssertEqual(v3.architectureIdentifier, "PFUnifiedNeuralArchitectureV3-10M-Delta")
        XCTAssertEqual(v3.parameterCount, 10_130_713, "V3-10M-Delta must remain ~10.13M (+384 calibration/bias params over V2)")

        let tr = v3.transferBackboneFromV2(source: v2, transferKeyValQuery: true, calibratedPathwayScale: 0.22)
        XCTAssertEqual(tr.transferredParameterCount, 10_064_665)
        XCTAssertEqual(tr.newlyInitializedParameterCount, v3.parameterCount - tr.transferredParameterCount)

        // Test step vs sequence forward consistency
        let toks: [Int32] = [258, 263, 76, 65, 78, 71, 61, 69, 78, 10, 261, 72, 105, 262]
        var st: PFDeltaRuleMemoryV3.StateV3? = nil
        var lastStepLogits: MLXArray? = nil
        for t in toks {
            let r = v3.forwardStep(tokenID: t, state: st, allowEarlyExit: false)
            st = r.nextState
            lastStepLogits = r.logits
        }
        let seqRes = v3.forwardSequence(tokens: MLXArray(toks).reshaped([1, toks.count]), isDocumentStart: true)
        eval(lastStepLogits!, seqRes.logits)
        let maxStepVsSeq = abs(lastStepLogits![0] - seqRes.logits[0, toks.count - 1, 0...]).max().item(Float.self)
        XCTAssertLessThan(maxStepVsSeq, 1e-4, "Incremental step and fused Metal sequence logits must match closely")

        // Atomic checkpoint + FP32 optimizer state round-trip
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("pf28_v3_test_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let opt = PFFP32MetalAdamW(learningRate: 1e-4)
        var dummyParams: [String: MLXArray] = ["w": MLXArray([Float(1.0), Float(2.0), Float(3.0), Float(4.0)])]
        opt.update(parameters: &dummyParams, gradients: ["w": MLXArray([Float(0.1), Float(-0.2), Float(0.05), Float(0.3)])])
        let optData = try XCTUnwrap(opt.exportBinaryState())

        let shaSaved = v3.saveCheckpointBundle(
            to: tmpDir, category: "latest", globalStep: 176_500, learningRate: 1e-4,
            cumulativeSupervisedBytes: 265_000_000, validationNLL: 1.45, optimizerData: optData, optimizerFormat: opt.identifier
        )
        let v3Reloaded = PFUnifiedNeuralArchitectureV3_10M_Delta()
        let loaded = try XCTUnwrap(v3Reloaded.loadCheckpointBundle(from: tmpDir))
        XCTAssertEqual(loaded.step, 176_500)
        XCTAssertEqual(loaded.cumulativeBytes, 265_000_000)
        XCTAssertEqual(loaded.weightsSHA256, shaSaved)

        let optReloaded = PFFP32MetalAdamW(learningRate: 1e-4)
        XCTAssertTrue(optReloaded.restoreBinaryState(try XCTUnwrap(loaded.optimizerData)))
        XCTAssertEqual(optReloaded.stepCount, 1)

        // A changed payload must be rejected before any parameters are restored.
        let weightsURL = tmpDir.appendingPathComponent("weights.bin")
        let weightsHandle = try FileHandle(forWritingTo: weightsURL)
        try weightsHandle.seekToEnd()
        try weightsHandle.write(contentsOf: Data([0]))
        try weightsHandle.close()
        XCTAssertNil(PFUnifiedNeuralArchitectureV3_10M_Delta().loadCheckpointBundle(from: tmpDir))
    }

    /// 2. Verifies Section 6 spectral non-orthogonality proof (`beta != 2 / ||k||^2`), directional contraction,
    ///    4,096-step boundedness, and Section 8 multi-length Metal forward + barrier-coalesced VJP equivalence (`T=64..2048`).
    func testDeltaMathematicalAuditAndMultiLengthMetalValidation() {
        let math = PFDeltaMemoryMathematicalAuditor.runMathematicalAudit(dK: 64, dV: 128)
        XCTAssertGreaterThan(math.nonOrthogonalityDeviationAtBeta08, 0.90, "I - 0.8 k k^T is NOT an orthogonal Householder reflection")
        XCTAssertLessThan(math.householderOrthogonalityDeviationAtBeta2, 1e-5, "Only beta = 2 gives an orthogonal reflection")
        XCTAssertEqual(math.directionalEigenvalueAlongKeyAtBeta08, 0.20, accuracy: 1e-5)
        XCTAssertLessThan(math.orthogonalComplementMaxDeviation, 1e-6)
        XCTAssertTrue(math.allMathematicalInvariantsVerified)

        let metal = PFDeltaMemoryMathematicalAuditor.runMultiLengthMetalValidation()
        XCTAssertEqual(metal.lengthSweepResults.map { $0.sequenceLength }, [64, 128, 256, 512, 1024, 2048])
        XCTAssertTrue(metal.allChecksPassed, "All T=64..2048 and B=1..8 Metal V3 forward/backward checks must pass")
    }

    /// 3. Verifies Section 17 optimizer quantization root cause: legacy 8-bit (`scaleM >= 1e-8`) suppresses `3.5e-8`
    ///    gradients (`0%` momentum carry), whereas `PFFP32MetalAdamW` and `PFMixedPrecisionAdamW` preserve `100%`
    ///    and `PFErrorFeedback8BitAdamW` (`32`-element blocks + `FP16` residual) recovers `>50%` carry (`32/63`) vs `0%`.
    func testOptimizerSmallGradientPreservationVsLegacy8Bit() {
        func preservation(_ opt: PFNeuralOptimizerProtocol) -> Float {
            opt.learningRate = 1e-3
            let w0 = [Float](repeating: 0.0, count: 64)
            var g = [Float](repeating: 3.5e-8, count: 64)
            g[0] = 2.0e-5
            var p: [String: MLXArray] = ["w": MLXArray(w0)]
            let gradsActive: [String: MLXArray] = ["w": MLXArray(g)]
            let gradsZero: [String: MLXArray] = ["w": MLXArray.zeros([64])]
            for _ in 0..<4 { opt.update(parameters: &p, gradients: gradsActive) }
            eval(p["w"]!)
            let beforeCarry = p["w"]!.asArray(Float.self)
            for _ in 0..<4 { opt.update(parameters: &p, gradients: gradsZero) }
            eval(p["w"]!)
            let afterCarry = p["w"]!.asArray(Float.self)
            return Float((1..<64).filter { abs(afterCarry[$0] - beforeCarry[$0]) > 1e-11 }.count) / 63.0
        }

        let leg = preservation(PFLegacy8BitOptimizerAdapter())
        let fp32 = preservation(PFFP32MetalAdamW())
        let fp16 = preservation(PFMixedPrecisionMetalAdamW())
        let ef8 = preservation(PFErrorFeedback8BitAdamW())
        XCTAssertEqual(leg, 0.0, accuracy: 1e-5, "Legacy 8-bit 1e-8 floor + intra-block truncation zeroes 3.5e-8 coordinates")
        XCTAssertEqual(fp32, 1.0, accuracy: 1e-5, "FP32 AdamW preserves 100% of small-gradient coordinates")
        XCTAssertEqual(fp16, 1.0, accuracy: 1e-5, "Mixed FP16 AdamW with dynamic scaling preserves 100% of small-gradient coordinates")
        XCTAssertGreaterThan(ef8, 0.50, "32-element block isolation + FP16 error-feedback preserves >50% zero-step carry vs 0% legacy")
    }

    /// 4. Verifies Section 11 frozen 5-partition factual suite (`150` items = `30 x 5`), Turkish vowel/consonant harmony,
    ///    and zero prompt overlap between mandatory train seed facts and frozen evaluation items.
    func testFrozen5PartitionDisjointnessAndTurkishMorphology() {
        XCTAssertEqual(PFTurkishMorphology.genitive("Türkiye"), "Türkiye'nin")
        XCTAssertEqual(PFTurkishMorphology.genitive("Japonya"), "Japonya'nın")
        XCTAssertEqual(PFTurkishMorphology.copula("Ankara"), "Ankara'dır")
        XCTAssertEqual(PFTurkishMorphology.copula("Münih"), "Münih'tir")

        let frozen = PFPhase28FrozenFactualBenchmark.buildFrozenEvaluationSuite()
        XCTAssertEqual(frozen.evalItems.count, 150)
        for cat in Phase28FactualEvalCategory.allCases {
            XCTAssertEqual(frozen.evalItems.filter { $0.evalCategory == cat }.count, 30)
        }
        let trainQuestions = Set(frozen.mandatoryTrainSeedFacts.map { $0.trainQ.lowercased() })
        for item in frozen.evalItems {
            XCTAssertFalse(trainQuestions.contains(item.question.lowercased()), "Frozen eval question leaked into seed train set: \(item.question)")
        }
    }

    /// 5. Verifies Section 14 1,000-trial held-out relational dataset count (`200 x 5 = 1,000`) and Section 19 220-question bilingual count (`110 EN + 110 TR`).
    func testBenchmarkTrialCountsAndBilingualBalance() {
        XCTAssertEqual(PFPhase28BenchmarksAndReasoningEngine.count1000HeldOutTrials(), 1000)
        let frozen = PFPhase28FrozenFactualBenchmark.buildFrozenEvaluationSuite().evalItems
        let q220 = PFPhase28BenchmarksAndReasoningEngine.build220BilingualQuestions(frozenItems: frozen)
        XCTAssertEqual(q220.count, 220)
        XCTAssertEqual(q220.filter { $0.lang == "en" }.count, 110)
        XCTAssertEqual(q220.filter { $0.lang == "tr" }.count, 110)
        XCTAssertEqual(q220.filter { $0.isUnknownUnsupported }.count, 20)
    }

    /// 6. Verifies Section 26 scaling roadmap preserves V1 (`874,425`), V2 (`10,130,329`), V3-Delta (`10,130,713`), and 1B (`1,020,836,616`).
    func testUnifiedScalingRoadmapWithV3Delta() {
        let roadmap = PFUnifiedScalingRoadmap.generateRoadmap(
            actualV1Params: 874_425,
            actualV2Params: 10_130_329,
            actual1BParams: 1_020_836_616,
            actualV3DeltaParams: 10_130_713
        )
        XCTAssertTrue(roadmap.contains(where: { $0.profileName == "PFUnifiedNeuralArchitectureV1" && $0.exactParameters == 874_425 }))
        XCTAssertTrue(roadmap.contains(where: { $0.profileName == "PFUnifiedNeuralArchitectureV2-10M" && $0.exactParameters == 10_130_329 }))
        XCTAssertTrue(roadmap.contains(where: { $0.profileName == "PFUnifiedNeuralArchitectureV3-10M-Delta" && $0.exactParameters == 10_130_713 }))
        XCTAssertTrue(roadmap.contains(where: { $0.profileName.contains("1B") && $0.exactParameters == 1_020_836_616 }))
    }
}
