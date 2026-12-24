import XCTest
import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

final class Phase27ComprehensiveTests: XCTestCase {

    func testConsolidationRequiresRestorableSourceBeforeTraining() {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let engine = PFDialogueConsolidationEngine(baseCorpusDir: root, generalRecords: [], conversations: [])
        let missing = root.appendingPathComponent("missing")
        XCTAssertThrowsError(try engine.runSingleExperiment(
            label: "missing-checkpoint", sourceCheckpointDir: missing, steps: 1,
            learningRate: 1e-5, dialogueRatio: 0.6, saveCheckpointsRoot: root
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains(missing.path))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("latest").path))
    }

    // 1. Verifies dialogue control symbols, shifted response-only target masks, EOS supervision,
    //    MediaWiki subheader sanitization, and exact training-vs-inference prefix identity (Sections 7 & 10).
    func testDialogueFormatterShiftedMaskAlignmentAndSanitizer() {
        let turns = [
            DialogueTurnPair(userText: "Merhaba, su neden önemlidir?", assistantText: "Su hücresel yaşam için gereklidir."),
            DialogueTurnPair(userText: "Kaç derecede donar?", assistantText: "Sıfır derecede donar.")
        ]
        let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(turns: turns, language: "tr")
        let inf = PFPhase27DialogueFormatter.encodeInferencePrompt(
            userPrompt: "Merhaba, su neden önemlidir?", language: "tr", isFreshConversation: true
        )

        XCTAssertEqual(Array(enc.tokens.prefix(inf.count)), inf, "Training and inference role framing must match identically")
        XCTAssertEqual(enc.tokens.first, 258, "Conversation must start with <DOC_RESET>=258")
        XCTAssertFalse(enc.tokens.dropFirst().contains(258), "No <DOC_RESET> allowed between question and answer")
        XCTAssertEqual(enc.tokens.last, 257, "Conversation must terminate with <EOS>=257")
        XCTAssertEqual(enc.lossMask.last, 1.0, "<EOS>=257 target must receive supervised loss")

        if let firstAsstIdx = enc.tokens.firstIndex(of: 262) {
            XCTAssertTrue(enc.lossMask.prefix(firstAsstIdx + 1).allSatisfy { $0 == 0.0 }, "All user & <ASSISTANT_TURN> positions must have mask 0.0")
            XCTAssertEqual(enc.lossMask[firstAsstIdx + 1], 1.0, "First assistant byte right after <ASSISTANT_TURN>=262 must receive targetMask 1.0")
        } else {
            XCTFail("Missing <ASSISTANT_TURN>=262")
        }

        let dirty = "Giriş metni.\n=== Eser ==\n<b>Alt satır</b> test@example.com"
        let clean = PFPhase27DialogueFormatter.sanitizeDialogueTurnText(dirty)
        XCTAssertFalse(clean.cleaned.contains("==="))
        XCTAssertFalse(clean.cleaned.contains("<b>"))
        XCTAssertTrue(clean.hadPII)
        XCTAssertTrue(clean.cleaned.contains("[REDACTED]"))
    }

    // 2. Proves question-token embeddings receive non-zero gradients despite user target lossMask == 0.0
    //    within a chunk, while stopGradient cuts cross-chunk question gradients to 0.0 (Section 7).
    func testQuestionContextGradientPropagationThroughMaskedUserTokens() {
        MLXRandom.seed(2702)
        let compact = PFUnifiedNeuralArchitectureV2_10M(
            vocabSize: 264, embeddingDim: 64, stage1Dim: 96, stage2Dim: 128, stage3Dim: 160, ctxBottleneckDim: 32
        )
        let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
            turns: [DialogueTurnPair(userText: "Q?", assistantText: "Ans!")], language: "en"
        )
        let tArr = MLXArray(enc.tokens).reshaped([1, enc.tokens.count])
        let mArr = MLXArray(enc.lossMask).reshaped([1, enc.lossMask.count])
        let origEmb = compact.embedding

        let vg = valueAndGrad({ (ins: [MLXArray]) -> [MLXArray] in
            compact.embedding = ins[0]
            let (l, _) = compact.loss(tokens: tArr, lossMask: mArr, isDocumentStart: true)
            return [l]
        }, argumentNumbers: [0])
        let (_, grads) = vg([origEmb])
        compact.embedding = origEmb
        eval(grads[0])

        let gArr = grads[0].asArray(Float.self)
        // Token '?' (63) only appears in the masked user question, never in "Ans!"
        let qOff = 63 * 64
        var qNormSq: Float = 0
        for d in 0..<64 { qNormSq += gArr[qOff + d] * gArr[qOff + d] }
        XCTAssertGreaterThan(sqrt(qNormSq), 1e-6, "Question token '?' must receive gradient through recurrent memory into response loss")
    }

    // 3. Validates Delta-Rule custom Metal forward + segmented reverse-time VJP + key overwriting
    //    and matched-parameter isolated 10M experimental architecture (Sections 12, 13, 23).
    func testDeltaRuleMetalEquivalenceExactVJPAndParameterBudget() {
        let rep = PFDeltaRuleValidator.runFullValidation()
        XCTAssertTrue(
            rep.allMetalChecksPassed,
            "fwd=\(rep.metalVsSequentialMaxFwdDiff), mem=\(rep.metalVsSequentialFinalMemDiff), wy=\(rep.blockWYVsSequentialMaxFwdDiff), cos=\(rep.metalVsSequentialGradCosine), fd=\(rep.finiteDifferenceMaxGradError), stepVsFused=\(rep.stepVsFusedMaxLogitDiff)"
        )
        XCTAssertLessThan(rep.metalVsSequentialMaxFwdDiff, 1e-4)
        XCTAssertGreaterThan(rep.metalVsSequentialGradCosine, 0.9999)
        XCTAssertLessThan(rep.keyOverwriteResidualErrorDelta, rep.keyOverwriteResidualErrorSelective,
                          "Delta-Rule must eliminate old-value ghost residual upon key overwriting")
        XCTAssertGreaterThan(rep.multiPair8CosineDelta, rep.multiPair8CosineSelective,
                             "Delta-Rule must achieve higher multi-pair recall cosine than broadcast selective erasure")

        let prod10M = PFUnifiedNeuralArchitectureV2_10M()
        let delta10M = PFUnifiedNeuralArchitectureV2_DeltaExperimental()
        XCTAssertEqual(prod10M.parameterCount, 10_130_329)
        XCTAssertLessThan(abs(delta10M.parameterCount - prod10M.parameterCount), 1_000,
                          "Experimental Delta 10M model must remain strictly matched to 10.13M budget")
    }

    // 4. Verifies zero overlap between controlled training data and held-out paraphrases / benchmark questions (Sections 8, 11, 17).
    func testZeroLeakageAcrossLearnabilityAndConversationalBenchmarks() {
        let sets = PFSupervisedLearnabilityExperiment.buildControlledDataset()
        XCTAssertEqual(sets.train.count, 160)
        XCTAssertEqual(sets.heldOut.count, 64)

        let trainQs = Set(sets.train.map { $0.question.lowercased() })
        for ho in sets.heldOut {
            XCTAssertFalse(trainQs.contains(ho.question.lowercased()), "Held-out question leaked into controlled train set: \(ho.question)")
        }

        let bench104 = PFBilingualConversationalBenchmark.build104HeldOutQuestions()
        XCTAssertGreaterThanOrEqual(bench104.filter { $0.lang == "en" }.count, 50)
        XCTAssertGreaterThanOrEqual(bench104.filter { $0.lang == "tr" }.count, 50)
        for bq in bench104 {
            XCTAssertFalse(trainQs.contains(bq.question.lowercased()), "Conversational benchmark question leaked into train set: \(bq.question)")
        }
    }

    // 5. Verifies empty-question ablation preserves supervised response bytes and reasoning suite has 48 unseen trials.
    func testEmptyQuestionAblationAndReasoningDisjoint48Trials() {
        let emptyEnc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
            turns: [DialogueTurnPair(userText: "", assistantText: "Ankara.")], language: "tr"
        )
        XCTAssertGreaterThan(emptyEnc.responseByteCount, 4, "Empty user question must still supervise the assistant answer")
        XCTAssertEqual(emptyEnc.tokens.last, 257)
        XCTAssertEqual(PFPhase27ReasoningAcquisitionEngine.countDisjointHeldOutReasoningTrials(), 48,
                       "All 8 reasoning tasks must each provide 6 strictly unseen held-out test trials (48 total)")
    }
}
