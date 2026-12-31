import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFGrowth
@testable import PFTraining

final class Phase25ComprehensiveTests: XCTestCase {

    func testFusedMemoryV5MatchesSequentialStepEquivalence() {
        MLXRandom.seed(42)
        let model = PFUnifiedNeuralArchitectureV1()
        let bytes: [Int32] = [72, 101, 108, 108, 111, 44, 32, 77, 101, 114, 104, 97, 98, 97, 33]
        let seqArr = MLXArray(bytes).reshaped([1, bytes.count])

        let (seqLogits, _) = model.forwardSequence(tokens: seqArr, initialState: nil, isDocumentStart: true)
        eval(seqLogits)

        var st: PFAdaptiveMemoryV5.MemoryState? = nil
        var maxDiff: Float = 0.0
        for (t, tok) in bytes.enumerated() {
            let (stepLogits, nextSt, _, _) = model.forwardStep(tokenID: tok, state: st, allowEarlyExit: false)
            eval(stepLogits)
            let diff = abs(stepLogits[0] - seqLogits[0, t]).max().item(Float.self)
            if diff > maxDiff { maxDiff = diff }
            st = nextSt
        }
        XCTAssertLessThan(maxDiff, 1e-4, "Fused forwardSequence and incremental forwardStep must match within 1e-4")
    }

    func testRoffCleanerRemovesFormattingArtifactsWhilePreservingProse() {
        let dirty = """
        .\\" Comment header
        .IX Header "NAME"
        "\\(bu" 4
        The \\f(CW\\*(C`string\\*(C' subroutine in \\s-1UTF-8\\s0 mode handles valid input properly.
        """
        let fmt = PFNativeCorpusReconstructor.detectFormat(text: dirty)
        XCTAssertEqual(fmt, .roffManPage)
        let (cleaned, removed) = PFNativeCorpusReconstructor.cleanDocument(rawText: dirty, format: fmt)
        XCTAssertGreaterThan(removed, 4)
        XCTAssertFalse(cleaned.contains("\\f(CW"))
        XCTAssertFalse(cleaned.contains("\\*(C"))
        XCTAssertFalse(cleaned.contains("\\(bu"))
        XCTAssertTrue(cleaned.contains("string"))
        XCTAssertTrue(cleaned.contains("subroutine"))
    }

    func testDialogueControlTokenConsistency() {
        XCTAssertTrue(PFDialogueLearningPipeline.verifyControlSymbolConsistency())
    }

    func testUnified10MArchitectureParameterBudgetAndForwardBackward() {
        MLXRandom.seed(123)
        let v2 = PFUnifiedNeuralArchitectureV2_10M()
        let count = v2.parameterCount
        XCTAssertGreaterThanOrEqual(count, 9_500_000)
        XCTAssertLessThanOrEqual(count, 10_500_000)

        let toks = MLXArray([Int32(65), 66, 67, 68, 69, 70, 71, 72]).reshaped([1, 8])
        let (seqLogits, _, _, _) = v2.forwardSequence(tokens: toks, initialState: nil, isDocumentStart: true)
        eval(seqLogits)

        var st: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        var maxDiff: Float = 0.0
        for t in 0..<8 {
            let (stZ, nSt, _, _, _) = v2.forwardStep(tokenID: Int32(65 + t), state: st, allowEarlyExit: false)
            eval(stZ)
            let d = abs(stZ[0] - seqLogits[0, t]).max().item(Float.self)
            if d > maxDiff { maxDiff = d }
            st = nSt
        }
        XCTAssertLessThan(maxDiff, 2e-4, "V2-10M step and fused sequence must match within 2e-4")
    }

    func testUnified10MForwardStepDefaultEntropySkippingAndParity() throws {
        MLXRandom.seed(321)
        let v2 = PFUnifiedNeuralArchitectureV2_10M()
        let tokens: [Int32] = [65, 66, 67, 68]

        var refState: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        var defaultState: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        var opaqueState: [String: MLXArray]? = nil

        for tok in tokens {
            let refRes = v2.forwardStep(tokenID: tok, state: refState, allowEarlyExit: false, computeEntropy: true)
            let defaultRes = v2.forwardStep(tokenID: tok, state: defaultState, allowEarlyExit: false)
            let opaqueRes = v2.forwardStepOpaque(tokenID: tok, state: opaqueState, allowEarlyExit: false)

            XCTAssertTrue(refRes.entropy.isFinite && refRes.entropy >= 0, "Explicit computeEntropy: true must return finite non-negative entropy")
            XCTAssertTrue(defaultRes.entropy.isNaN, "Default forwardStep with allowEarlyExit: false must skip entropy and return .nan")
            XCTAssertTrue(opaqueRes.entropy.isNaN, "forwardStepOpaque with allowEarlyExit: false must skip entropy and return .nan")

            XCTAssertEqual(defaultRes.exitStage, refRes.exitStage)
            XCTAssertEqual(opaqueRes.exitStage, refRes.exitStage)

            eval(refRes.logits, defaultRes.logits, opaqueRes.logits, refRes.hiddenSummary, defaultRes.hiddenSummary, opaqueRes.hiddenSummary)
            XCTAssertLessThan(abs(defaultRes.logits - refRes.logits).max().item(Float.self), 1e-6, "Default forwardStep logits must match computeEntropy: true")
            XCTAssertLessThan(abs(opaqueRes.logits - refRes.logits).max().item(Float.self), 1e-6, "forwardStepOpaque logits must match computeEntropy: true")
            XCTAssertLessThan(abs(defaultRes.hiddenSummary - refRes.hiddenSummary).max().item(Float.self), 1e-6, "Default forwardStep hiddenSummary must match computeEntropy: true")
            XCTAssertLessThan(abs(opaqueRes.hiddenSummary - refRes.hiddenSummary).max().item(Float.self), 1e-6, "forwardStepOpaque hiddenSummary must match computeEntropy: true")

            let refPacked = PFUnifiedNeuralArchitectureV2_10M.packState(refRes.nextState)
            let defaultPacked = PFUnifiedNeuralArchitectureV2_10M.packState(defaultRes.nextState)
            for (key, refTensor) in refPacked {
                let defTensor = try XCTUnwrap(defaultPacked[key], "Missing state tensor \(key) in default forwardStep")
                let opqTensor = try XCTUnwrap(opaqueRes.nextState[key], "Missing state tensor \(key) in forwardStepOpaque")
                eval(refTensor, defTensor, opqTensor)
                XCTAssertLessThan(abs(defTensor - refTensor).max().item(Float.self), 1e-6, "Default forwardStep state \(key) must match computeEntropy: true")
                XCTAssertLessThan(abs(opqTensor - refTensor).max().item(Float.self), 1e-6, "forwardStepOpaque state \(key) must match computeEntropy: true")
            }

            refState = refRes.nextState
            defaultState = defaultRes.nextState
            opaqueState = opaqueRes.nextState
        }

        let earlyStep = v2.forwardStep(tokenID: 65, state: nil, allowEarlyExit: true)
        XCTAssertTrue(earlyStep.entropy.isFinite && earlyStep.entropy >= 0, "forwardStep with allowEarlyExit: true must compute finite non-negative entropy")

        let earlyOpaque = v2.forwardStepOpaque(tokenID: 65, state: nil, allowEarlyExit: true)
        XCTAssertTrue(earlyOpaque.entropy.isFinite && earlyOpaque.entropy >= 0, "forwardStepOpaque with allowEarlyExit: true must compute finite non-negative entropy")
        XCTAssertEqual(earlyOpaque.exitStage, earlyStep.exitStage)
        XCTAssertEqual(earlyOpaque.entropy, earlyStep.entropy, accuracy: 1e-5)
    }

    func testKnowledgePreservingExpansionExactLogitEquivalence() {
        MLXRandom.seed(2025)
        let v1 = PFUnifiedNeuralArchitectureV1()
        let v2 = UnifiedKnowledgeExpansion.expandKnowledgePreserving(source: v1, symmetryEpsilon: 5e-4, seed: 99)

        let toks = MLXArray([Int32(72), 101, 108, 108, 111, 32, 195, 188, 108, 107, 101]).reshaped([1, 11])
        let (z1, _) = v1.forwardSequence(tokens: toks, initialState: nil, isDocumentStart: true)
        let (z2, _, _, _) = v2.forwardSequence(tokens: toks, initialState: nil, isDocumentStart: true)
        eval(z1, z2)

        let maxDiff = abs(z1 - z2).max().item(Float.self)
        XCTAssertLessThan(maxDiff, 1e-3, "Knowledge-preserving expansion from 874K V1 to 10.13M V2 must preserve logits to < 1e-3, got \(maxDiff)")
    }

    func testAdaptiveSchedulerDeterminismAndSnapshotRestoration() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("pf_sched_test_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let rec = PFNativeCorpusReconstructor(outputDirectory: tmpDir)
        for pack in PFDialogueLearningPipeline.buildFoundationalBilingualCorpusPacks() {
            rec.ingestCleanedDocument(
                title: pack.title,
                sourceOrigin: pack.sourceOrigin,
                license: pack.license,
                rawText: pack.text,
                languageHint: pack.language,
                domain: pack.domain,
                forcedPartition: .train
            )
        }

        let s1 = PFAdaptiveCorpusScheduler(baseDirectory: tmpDir, records: rec.records, numParallelLanes: 2)
        _ = s1.nextTrainBatch(batchSize: 2, sequenceLength: 32)
        let snap = s1.exportSnapshot()
        let b1Next = s1.nextTrainBatch(batchSize: 2, sequenceLength: 32).tokens

        let s2 = PFAdaptiveCorpusScheduler(baseDirectory: tmpDir, records: rec.records, numParallelLanes: 2)
        s2.restoreSnapshot(snap)
        let b2Next = s2.nextTrainBatch(batchSize: 2, sequenceLength: 32).tokens

        XCTAssertEqual(b1Next, b2Next, "Restored PFAdaptiveCorpusScheduler must produce identical subsequent batches")
    }

    func testGracefulShutdownControllerThreadSafety() {
        let ctrl = PFGracefulShutdownController()
        XCTAssertFalse(ctrl.isShutdownRequested)
        ctrl.requestShutdown(signal: SIGTERM)
        XCTAssertTrue(ctrl.isShutdownRequested)
        XCTAssertEqual(ctrl.signalName, "SIGTERM")
        ctrl.reset()
        XCTAssertFalse(ctrl.isShutdownRequested)
    }
}
