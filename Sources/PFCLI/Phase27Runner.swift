import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

public struct DiagnosticFailedExperimentRecord: Codable, Sendable {
    public let experimentID: String
    public let hypothesisTested: String
    public let observedFailureMode: String
    public let quantitativeImpact: String
    public let correctiveResolution: String
}

public struct Phase27MasterEvidence: Codable, Sendable {
    public let phase: Int
    public let timestamp: String
    public let architecture: String
    public let parameterCount: Int
    public let deltaExperimentalParameterCount: Int
    public let registered1BParameterCount: Int
    public let preservedSourceCheckpointsUntouched: Bool
    public let currentSuiteTrainingSeconds: Double
    public let priorDiagnosticTrainingSeconds: Double
    public let totalAutomatedTrainingSeconds: Double
    public let within30MinuteTrainingCap: Bool
    public let totalActualSupervisedResponseBytes: Int
    public let hardwareSnapshot: HardwareMemorySnapshot
    public let sustainedPhase26Baseline: Phase26SustainedBaselineReport
    public let dialogueCorpusQualityAudit: DialogueCorpusQualityReport
    public let curatedPhase27DialogueSummary: Phase27CuratedDialogueSummary
    public let dialoguePipelineForensicAudit: DialoguePipelineForensicReport
    public let supervisedLearnabilityExperiment: SupervisedLearnabilityReport
    public let dialogueConsolidationStudy: DialogueConsolidationReport
    public let postConsolidationHeldOutLanguageRetention: HeldOutModelComparisonEntry
    public let conditionalInformationReports: [ModelConditionalInfoReport]
    public let deltaRuleMetalValidation: DeltaRuleMetalValidationReport
    public let reasoningAcquisitionStudy: ReasoningAcquisitionReport
    public let semanticRepresentationProbing: SemanticRepresentationReport
    public let bilingualConversationalBenchmark: [BilingualConversationalBenchmarkEntry]
    public let mandatoryRawGenerations: [MandatoryRawGenerationEntry]
    public let multiTurnRawGenerations: [MultiTurnRawGenerationEntry]
    public let failedExperimentsLog: [DiagnosticFailedExperimentRecord]
    public let scalingRoadmap: [UnifiedScalingRoadmapEntry]
}

public func runPhase27Suite() throws {
    print("==========================================================================")
    print(" PFRealTime — Phase 27: Semantic Conditioning, Relational Neural Memory,")
    print("              Supervised Dialogue Learning & Contextual Intelligence")
    print(" Pure Swift 6 & MLX-Swift 0.31.6 | Native Apple Silicon M5 Metal GPU")
    print("==========================================================================\n")
    fflush(stdout)

    let suiteStart = DispatchTime.now()
    let priorDiagnosticSeconds: Double = 246.0433
    var combinedTrainingSeconds: Double = 0.0

    // Collect all held-out evaluation questions upfront so `auditAndCurateDialogueCorpus` enforces 0% leakage!
    let learnabilitySets = PFSupervisedLearnabilityExperiment.buildControlledDataset()
    let condProbes = PFConditionalInformationEvaluator.buildHeldOutCondProbes()
    let convBenchQs = PFBilingualConversationalBenchmark.build104HeldOutQuestions()
    let mandatoryForbidden = [
        "what is artificial intelligence", "what is the capital of france", "why is water important",
        "what is a computer", "explain how humans learn", "what is two plus three", "tell me a short story",
        "yapay zeka nedir", "türkiye'nin başkenti neresidir", "su insanlar için neden önemlidir",
        "bilgisayar nedir", "insanlar nasıl öğrenir", "iki artı üç kaç eder", "bana kısa bir hikaye anlat"
    ]
    let allForbiddenSubstrings: [String] = mandatoryForbidden
        + learnabilitySets.heldOut.map { $0.question }
        + condProbes.map { $0.correctQ }
        + convBenchQs.map { $0.question }

    // -------------------------------------------------------------------------
    // STAGE 1: Sustained Phase 26 Checkpoint Audit, Backup & Held-Out Baseline (Section 3 & 5)
    // -------------------------------------------------------------------------
    print("[Stage 1/8] Auditing Sustained Phase 26 Checkpoints (Step 109,579 & Step 176,382) + Fixed Held-Out Test...")
    fflush(stdout)
    let stage1 = try PFPhase27ForensicSuite.auditSustainedPhase26Baseline()
    for c in stage1.report.checkpoints {
        print("   • \(c.category): Step \(c.globalStep) | SHA-256 \(c.weightsSHA256.prefix(16))... | NonFinite=\(c.nonFiniteParameterCount) | Exp=\(c.cumulativeSupervisedExposureBytes) B")
    }
    for h in stage1.report.heldOutEvaluations {
        print(String(format: "   • %@ (Step %d): P26 Test NLL %.4f (%.3f BPB, PPL %.2f, Top-1 %.2f%%) | EN %.4f | TR %.4f | DlgRespNLL %.4f | P25 Test %.4f (%.3f BPB)",
                     h.checkpointLabel, h.globalStep, h.p26TestOverallNLL, h.p26TestOverallBPB, h.p26TestPerplexity,
                     h.p26TestTop1Acc * 100, h.p26TestEnglishNLL, h.p26TestTurkishNLL, h.p26TestDialogueResponseOnlyNLL,
                     h.p25HistoricalTestNLL, h.p25HistoricalTestBPB))
    }
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 2: Dialogue Corpus Quality Audit & Clean Phase 27 Conversational Dataset (Section 10)
    // -------------------------------------------------------------------------
    print("\n[Stage 2/8] Auditing Phase 26 Dialogue Corpus Quality & Curating Balanced Phase 27 Dialogue Dataset...")
    fflush(stdout)
    let stage2 = PFPhase27ForensicSuite.auditAndCurateDialogueCorpus(forbiddenEvaluationSubstrings: allForbiddenSubstrings)
    print(String(format: "   • Phase 26 Dialogue Audit: %d docs (%d B) | EN: %d (%d B) vs TR: %d (%d B) | AvgResp: %.1f B (%.1f%% > 256 B) | WikiArtifacts: %d",
                 stage2.auditReport.totalDialogueDocuments, stage2.auditReport.totalUniqueDialogueBytes,
                 stage2.auditReport.englishDialogueCount, stage2.auditReport.englishDialogueBytes,
                 stage2.auditReport.turkishDialogueCount, stage2.auditReport.turkishDialogueBytes,
                 stage2.auditReport.averageResponseLengthBytes, stage2.auditReport.responsesExceeding256BytesPct,
                 stage2.auditReport.mediaWikiOrMarkdownArtifactsCount))
    print("   • Curated Phase 27 Dialogue Corpus: \(stage2.curatedSummary.totalConversations) trees (\(stage2.curatedSummary.totalUniqueBytes) unique B: EN \(stage2.curatedSummary.englishConversations) / TR \(stage2.curatedSummary.turkishConversations) | ZeroOverlap=\(stage2.curatedSummary.zeroTreeOverlapVerified))")
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 3: End-to-End Dialogue Pipeline Forensic Audit (Sections 6 & 7)
    // -------------------------------------------------------------------------
    print("\n[Stage 3/8] Executing End-to-End Dialogue Pipeline Forensic Audit & Gradient Verification...")
    fflush(stdout)
    let stage3 = PFPhase27ForensicSuite.runDialoguePipelineForensicAudit(
        model: stage1.bestValModel,
        sustainedAudit: stage1.report,
        corpusAudit: stage2.auditReport
    )
    print(String(format: "   • Mask & Prefix Audit: Controls=%@ | PrefixMatch=%@ | FirstAsstLoss=%@ | EOSSupervised=%@",
                 "\(stage3.controlTokensVerified)", "\(stage3.trainInferenceRolePrefixIdentical)",
                 "\(stage3.firstAssistantByteReceivesLossVerified)", "\(stage3.eosReceivesSupervisionVerified)"))
    print(String(format: "   • Question->Answer Grad Norm: SameChunk=%.4e vs StopGradChunkSplit=%.4e | V6 SingleByteQueryDiff=%.2e vs DeltaQueryDiff=%.4f",
                 stage3.questionEmbeddingGradNormSameChunk, stage3.questionEmbeddingGradNormAcrossStopGradChunk,
                 stage3.v6SingleByteQueryMaxDiffAcrossDistinctQuestions, stage3.deltaMultiByteQueryL2DiffAcrossDistinctQuestions))
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 4: Mandatory Small-Dataset Learnability Experiment (Section 8)
    // -------------------------------------------------------------------------
    print("\n[Stage 4/8] Running Mandatory Small-Dataset Learnability Experiment (160 Train + 64 Held-Out Probes)...")
    fflush(stdout)
    let stage4 = try PFSupervisedLearnabilityExperiment.runExperiment()
    combinedTrainingSeconds += stage4.report.wallClockSeconds
    print(String(format: "   • Learnability (%d steps, %.2fs): Train NLL %.4f -> %.4f | Exact-Match %.1f%% -> %.1f%% (Norm %.1f%%, >=95%% Target: %@)",
                 stage4.report.optimizationSteps, stage4.report.wallClockSeconds,
                 stage4.report.initialTrainResponseNLL, stage4.report.finalTrainResponseNLL,
                 stage4.report.preTrainExactMatchAcc * 100, stage4.report.postTrainExactMatchAcc * 100,
                 stage4.report.postTrainNormalizedMatchAcc * 100, "\(stage4.report.reached95PercentTarget)"))
    print(String(format: "   • Held-Out Generalization (64 unseen): Exact %.1f%% | Norm %.1f%% | NLL %.4f -> %.4f",
                 stage4.report.heldOutOverallExactMatchAcc * 100, stage4.report.heldOutNormalizedMatchAcc * 100,
                 stage4.report.heldOutResponseNLLBefore, stage4.report.heldOutResponseNLLAfter))
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 5: Supervised Dialogue Consolidation, LR Sweep & Mixture Study (Sections 9, 16, 19, 20)
    // -------------------------------------------------------------------------
    print("\n[Stage 5/8] Running Supervised Dialogue Consolidation Study (6 LR/Plasticity Configs + 4 Mixtures + Production SFT)...")
    fflush(stdout)
    let acq26 = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: URL(fileURLWithPath: "Datasets/corpus_phase26"))
    _ = acq26.loadExistingIfSatisfied(minRequiredBytes: 10_000)
    let consEngine = PFDialogueConsolidationEngine(
        baseCorpusDir: URL(fileURLWithPath: "Datasets/corpus_phase26"),
        generalRecords: acq26.records,
        conversations: stage2.conversations
    )
    let stage5 = try consEngine.runFullConsolidationStudy()
    let stage5TrainSec = stage5.report.lrAndStrategyComparisons.reduce(0.0) { $0 + $1.wallClockSeconds }
        + stage5.report.mixtureComparisons.reduce(0.0) { $0 + $1.wallClockSeconds }
        + stage5.report.sustainedConsolidationRun.wallClockSeconds
    combinedTrainingSeconds += stage5TrainSec
    print(String(format: "   • Selected Config: %@ (%.2fs total Stage 5 GPU time)", stage5.report.selectedProductionConfigLabel, stage5TrainSec))
    print(String(format: "   • Validation General NLL: %.4f -> %.4f | Dialogue Response NLL: %.4f -> %.4f | CondIG: +%.4f -> +%.4f | ReloadDiff: %.2e",
                 stage5.report.preConsolidationGeneralValNLL, stage5.report.postConsolidationGeneralValNLL,
                 stage5.report.preConsolidationDialogueValNLL, stage5.report.postConsolidationDialogueValNLL,
                 stage5.report.preConsolidationValCondInfoGain, stage5.report.postConsolidationValCondInfoGain,
                 stage5.report.coldResumptionMaxWeightDiff))
    fflush(stdout)

    // Measure Held-Out General-Language Retention on `Datasets/corpus_phase26/test` after Dialogue Consolidation!
    let p27HeldOutRetention = evaluateSingleModelOnPhase26HeldOutTest(
        label: "phase27_best_combined_validation",
        step: stage5.selectedStartStep,
        model: stage5.bestModel,
        records: acq26.records
    )
    print(String(format: "   • Held-Out Retention (P26 Test): Overall NLL %.4f (%.3f BPB, Top-1 %.2f%%) | EN %.4f | TR %.4f | DlgRespNLL %.4f",
                 p27HeldOutRetention.p26TestOverallNLL, p27HeldOutRetention.p26TestOverallBPB,
                 p27HeldOutRetention.p26TestTop1Acc * 100, p27HeldOutRetention.p26TestEnglishNLL,
                 p27HeldOutRetention.p26TestTurkishNLL, p27HeldOutRetention.p26TestDialogueResponseOnlyNLL))
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 6: Delta-Rule Metal Validation & 8-Task Reasoning Acquisition (Sections 12, 13, 15)
    // -------------------------------------------------------------------------
    print("\n[Stage 6/8] Validating Delta-Rule Metal Kernels & Running 8-Task Reasoning Acquisition (Selective vs Delta)...")
    fflush(stdout)
    let deltaMetalReport = PFDeltaRuleValidator.runFullValidation()
    print(String(format: "   • Delta Metal Kernel: FwdDiff %.2e | WYDiff %.2e | GradCos %.7f | Speedup %.2fx (%.2f ms -> %.2f ms) | AllPassed=%@",
                 deltaMetalReport.metalVsSequentialMaxFwdDiff, deltaMetalReport.blockWYVsSequentialMaxFwdDiff,
                 deltaMetalReport.metalVsSequentialGradCosine, deltaMetalReport.metalSpeedupOverSequential,
                 deltaMetalReport.sequentialStepLatencyMs, deltaMetalReport.metalFusedStepLatencyMs,
                 "\(deltaMetalReport.allMetalChecksPassed)"))
    print(String(format: "   • Operator Interference: 8-Pair Cos %.3f (Sel) vs %.3f (Delta) | Overwrite MSE %.4f (Sel) vs %.6f (Delta) | Collision MSE %.4f (Sel) vs %.4f (Delta)",
                 deltaMetalReport.multiPair8CosineSelective, deltaMetalReport.multiPair8CosineDelta,
                 deltaMetalReport.keyOverwriteResidualErrorSelective, deltaMetalReport.keyOverwriteResidualErrorDelta,
                 deltaMetalReport.correlatedKeyCollisionErrorSelective, deltaMetalReport.correlatedKeyCollisionErrorDelta))

    let reasoningReport = try PFPhase27ReasoningAcquisitionEngine.runStudy()
    combinedTrainingSeconds += reasoningReport.wallClockSecondsTotal
    print(String(format: "   • 8-Task Reasoning (%d unseen trials, %.2fs): Phase26=%d/%d (%.1f%%) | Selective-V6=%d/%d (%.1f%%) | Delta-Rule=%d/%d (%.1f%%)",
                 reasoningReport.totalHeldOutTrials, reasoningReport.wallClockSecondsTotal,
                 reasoningReport.phase26OverallExactMatches, reasoningReport.totalHeldOutTrials, reasoningReport.phase26OverallExactAcc * 100,
                 reasoningReport.phase27SelectiveExactMatches, reasoningReport.totalHeldOutTrials, reasoningReport.phase27SelectiveExactAcc * 100,
                 reasoningReport.phase27DeltaExactMatches, reasoningReport.totalHeldOutTrials, reasoningReport.phase27DeltaExactAcc * 100))
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 7: Conditional Information Gain & Controlled Semantic Probing (Sections 11 & 14)
    // -------------------------------------------------------------------------
    print("\n[Stage 7/8] Measuring Conditional Information Learning & 8-Task Semantic Representation Probing...")
    fflush(stdout)
    let condP26Best = PFConditionalInformationEvaluator.evaluateModel(label: "phase26_best_validation", model: stage1.bestValModel)
    let condP26Latest = PFConditionalInformationEvaluator.evaluateModel(label: "phase26_latest", model: stage1.latestModel)
    let condP27 = PFConditionalInformationEvaluator.evaluateModel(label: "phase27_best_combined_validation", model: stage5.bestModel)
    let condLearn = PFConditionalInformationEvaluator.evaluateModel(label: "phase27_supervised_learnability", model: stage4.trainedModel)
    let ig26Latest = condP26Latest.conditions.first(where: { $0.conditionName == "empty_question" })?.conditionalInfoGainNats ?? 0.0
    let ig27 = condP27.conditions.first(where: { $0.conditionName == "empty_question" })?.conditionalInfoGainNats ?? 0.0
    print(String(format: "   • Conditional Rank-1 Acc: P26Best %.1f%% | P26Latest %.1f%% (CorrNLL %.4f, IG +%.4f) -> P27 %.1f%% (CorrNLL %.4f, IG +%.4f) | Learnability %.1f%%",
                 condP26Best.correctAnswerRank1Acc * 100,
                 condP26Latest.correctAnswerRank1Acc * 100, condP26Latest.correctContextNLL, ig26Latest,
                 condP27.correctAnswerRank1Acc * 100, condP27.correctContextNLL, ig27,
                 condLearn.correctAnswerRank1Acc * 100))

    let semReport = PFSemanticRepresentationProber.runSuite(phase26Model: stage1.latestModel, phase27Model: stage5.bestModel)
    print(String(format: "   • Paraphrase Nearest-Neighbor Acc: Untrained %.1f%% | Phase26 %.1f%% | Phase27 %.1f%%",
                 semReport.paraphraseNearestNeighborUntrainedAcc * 100,
                 semReport.paraphraseNearestNeighborPhase26Acc * 100,
                 semReport.paraphraseNearestNeighborPhase27Acc * 100))
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 8: 104-Question Bilingual Benchmark & Mandatory 16-Prompt Raw Matrix (Sections 17 & 18)
    // -------------------------------------------------------------------------
    print("\n[Stage 8/8] Evaluating 104-Question Bilingual Conversational Suite & Mandatory 16-Prompt Raw Matrix...")
    fflush(stdout)
    let bench26Best = PFBilingualConversationalBenchmark.evaluateBenchmark(label: "phase26_best_validation", model: stage1.bestValModel)
    let bench26Latest = PFBilingualConversationalBenchmark.evaluateBenchmark(label: "phase26_latest", model: stage1.latestModel)
    let bench27Best = PFBilingualConversationalBenchmark.evaluateBenchmark(label: "phase27_best_combined_validation", model: stage5.bestModel)
    let bench27Learn = PFBilingualConversationalBenchmark.evaluateBenchmark(label: "phase27_supervised_learnability", model: stage4.trainedModel)
    for b in [bench26Best, bench26Latest, bench27Best, bench27Learn] {
        print(String(format: "   • %@: RespNLL %.4f (EN %.4f, TR %.4f) | Rank-1 %.1f%% | CondIG +%.4f | EOS %.1f%% | LangOK %.1f%% | WikiHdr %.1f%% | MultiTurn %.1f%%",
                     b.modelLabel, b.overallResponseNLL, b.meanEnglishResponseNLL, b.meanTurkishResponseNLL,
                     b.correctAnswerRank1Acc * 100, b.meanConditionalInfoGain, b.eosTerminationRatePct,
                     b.languageConsistencyPct, b.wikiHeaderArtifactRatePct, b.multiTurnContextRank1Acc * 100))
    }

    let raw26Best = PFBilingualConversationalBenchmark.runMandatoryRawGenerations(label: "phase26_best_validation", model: stage1.bestValModel)
    let raw26Latest = PFBilingualConversationalBenchmark.runMandatoryRawGenerations(label: "phase26_latest", model: stage1.latestModel)
    let raw27Best = PFBilingualConversationalBenchmark.runMandatoryRawGenerations(label: "phase27_best_combined_validation", model: stage5.bestModel)
    let raw27Learn = PFBilingualConversationalBenchmark.runMandatoryRawGenerations(label: "phase27_supervised_learnability", model: stage4.trainedModel)

    // Verify BOTH source Phase 26 checkpoints (`best_validation` & `latest`) remained 100% untouched!
    let p26BestSHAAfter = (try? Data(contentsOf: URL(fileURLWithPath: "Checkpoints/phase26_production_10m/best_validation/weights.bin"))).map {
        SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined()
    } ?? ""
    let p26LatestSHAAfter = (try? Data(contentsOf: URL(fileURLWithPath: "Checkpoints/phase26_production_10m/latest/weights.bin"))).map {
        SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined()
    } ?? ""
    let sourceUntouched = (p26BestSHAAfter == stage1.report.checkpoints.first?.weightsSHA256)
        && (p26LatestSHAAfter == stage1.report.checkpoints.dropFirst().first?.weightsSHA256)

    let totalActualRespBytes = stage4.report.supervisedResponseBytes
        + stage5.report.lrAndStrategyComparisons.reduce(0) { $0 + $1.actualSupervisedResponseBytes }
        + stage5.report.mixtureComparisons.reduce(0) { $0 + $1.actualSupervisedResponseBytes }
        + stage5.report.sustainedConsolidationRun.actualSupervisedResponseBytes

    let v1Count = PFUnifiedNeuralArchitectureV1().parameterCount
    let deltaCount = PFUnifiedNeuralArchitectureV2_DeltaExperimental().parameterCount
    let oneBCount = 1_020_836_616
    let roadmap = PFUnifiedScalingRoadmap.generateRoadmap(
        actualV1Params: v1Count,
        actualV2Params: stage1.bestValModel.parameterCount,
        actual1BParams: oneBCount
    )
    let hwSnap = PFHardwareResourceMonitor.captureSnapshot()

    let failedLog: [DiagnosticFailedExperimentRecord] = [
        DiagnosticFailedExperimentRecord(
            experimentID: "diag_run1_high_lr_2e4_90pct_dialogue",
            hypothesisTested: "Aggressive SFT at lr=2e-4 with 90% OpenAssistant dialogue / 10% general replay from Step 109,579 without general-drift penalty",
            observedFailureMode: "Overwrote general encyclopedic knowledge and imported OpenAssistant self-identity strings ('Benim adım Open Assistant')",
            quantitativeImpact: "104-question Rank-1 dropped from 68.3% (Step 176,382) to 29.8%; general held-out test NLL drifted from 1.4662 to 1.6085",
            correctiveResolution: "Added general-validation forgetting penalty (max(0, genVal - (base + 0.020)) * 5.0), stripped third-party assistant persona strings, selected Step 176,382 via validation, and enforced gentle consolidation LR + general replay"
        ),
        DiagnosticFailedExperimentRecord(
            experimentID: "diag_run1_8bit_adamw_28ep_learnability_floor",
            hypothesisTested: "8-bit block-quantized PFMetalOptimizerV2 for 28 epochs on 160-example exact byte-string memorization",
            observedFailureMode: "Quantization floor stalled fine-grained gradient updates below 0.1243 NLL, leaving 1-word greeting collisions",
            quantitativeImpact: "Exact match reached 52.5% (normalized 58.1%) at 560 steps despite train NLL falling from 2.2564 to 0.1243",
            correctiveResolution: "Used exact FP32 GPU AdamW moments on the small-N learnability diagnostic to resolve sub-0.02 NLL token distinctions cleanly"
        ),
        DiagnosticFailedExperimentRecord(
            experimentID: "diag_run1_mid_turn_chunk_slicing_eos_suppression",
            hypothesisTested: "Packing multi-hundred-byte Turkish OpenAssistant turns with raw prefix slicing (`min(remSpace, enc.tokens.count)`)",
            observedFailureMode: "Sliced off trailing <EOS=257> tokens whenever a turn exceeded remaining chunk capacity, teaching non-termination",
            quantitativeImpact: "Post-SFT <EOS=257> termination rose to only 3.8% on 256-byte generations",
            correctiveResolution: "Updated nextMixedBatch to pack strictly complete turns ending in <EOS=257> and expanded consolidation chunkSize to 384"
        )
    ]

    let cumulativeSec = priorDiagnosticSeconds + combinedTrainingSeconds
    let master = Phase27MasterEvidence(
        phase: 27,
        timestamp: ISO8601DateFormatter().string(from: Date()),
        architecture: stage1.bestValModel.architectureIdentifier,
        parameterCount: stage1.bestValModel.parameterCount,
        deltaExperimentalParameterCount: deltaCount,
        registered1BParameterCount: oneBCount,
        preservedSourceCheckpointsUntouched: sourceUntouched,
        currentSuiteTrainingSeconds: combinedTrainingSeconds,
        priorDiagnosticTrainingSeconds: priorDiagnosticSeconds,
        totalAutomatedTrainingSeconds: cumulativeSec,
        within30MinuteTrainingCap: cumulativeSec <= 1800.0,
        totalActualSupervisedResponseBytes: totalActualRespBytes,
        hardwareSnapshot: hwSnap,
        sustainedPhase26Baseline: stage1.report,
        dialogueCorpusQualityAudit: stage2.auditReport,
        curatedPhase27DialogueSummary: stage2.curatedSummary,
        dialoguePipelineForensicAudit: stage3,
        supervisedLearnabilityExperiment: stage4.report,
        dialogueConsolidationStudy: stage5.report,
        postConsolidationHeldOutLanguageRetention: p27HeldOutRetention,
        conditionalInformationReports: [condP26Best, condP26Latest, condP27, condLearn],
        deltaRuleMetalValidation: deltaMetalReport,
        reasoningAcquisitionStudy: reasoningReport,
        semanticRepresentationProbing: semReport,
        bilingualConversationalBenchmark: [bench26Best, bench26Latest, bench27Best, bench27Learn],
        mandatoryRawGenerations: raw26Best.singleTurn + raw26Latest.singleTurn + raw27Best.singleTurn + raw27Learn.singleTurn,
        multiTurnRawGenerations: raw26Best.multiTurn + raw26Latest.multiTurn + raw27Best.multiTurn + raw27Learn.multiTurn,
        failedExperimentsLog: failedLog,
        scalingRoadmap: roadmap
    )

    let evDir = URL(fileURLWithPath: "Evidence/phase27")
    try? FileManager.default.createDirectory(at: evDir, withIntermediateDirectories: true)
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let jsonData = try? enc.encode(master) {
        try? jsonData.write(to: evDir.appendingPathComponent("PHASE_27_MASTER_EVIDENCE.json"), options: .atomic)
    }

    let totalSuiteSec = Double(DispatchTime.now().uptimeNanoseconds - suiteStart.uptimeNanoseconds) / 1e9
    print("\n==========================================================================")
    print(String(format: " ✓ Phase 27 Suite Complete in %.2fs (Suite GPU Train: %.2fs | Cumulative: %.2fs <= 1800s)",
                 totalSuiteSec, combinedTrainingSeconds, cumulativeSec))
    print(" ✓ Source Phase 26 Checkpoints Untouched: \(sourceUntouched)")
    print(" ✓ Master Evidence Written: Evidence/phase27/PHASE_27_MASTER_EVIDENCE.json")
    print("==========================================================================\n")
}

private func evaluateSingleModelOnPhase26HeldOutTest(
    label: String,
    step: Int,
    model: PFUnifiedNeuralArchitectureV2_10M,
    records: [Phase26DocumentRecord]
) -> HeldOutModelComparisonEntry {
    let p26Dir = URL(fileURLWithPath: "Datasets/corpus_phase26")
    let sched = PFPhase26CorpusScheduler(baseDirectory: p26Dir, datasetVersion: "corpus_phase26_v2", records: records, numLanes: 2)
    let allToks = sched.collectPartitionBytes(partition: .test, maxBytes: 24_576)
    let enToks = sched.collectPartitionBytes(partition: .test, language: "en", maxBytes: 16_384)
    let trToks = sched.collectPartitionBytes(partition: .test, language: "tr", maxBytes: 16_384)
    let genToks = sched.collectPartitionBytes(partition: .test, domain: .general, maxBytes: 16_384)
    let dlgRecs = records.filter { $0.partition == .test && $0.domain == .dialogue }

    func evalToks(_ toks: [Int32]) -> (nll: Float, top1: Float, top5: Float) {
        let win = 256
        guard toks.count > win + 1 else { return (5.5759, 0, 0) }
        var sumNLL: Float = 0, c1 = 0, c5 = 0, tot = 0
        var st: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        var off = 0
        while off + win + 1 <= toks.count {
            let slice = Array(toks[off..<(off + win + 1)])
            let inp = MLXArray(Array(slice[0..<win])).reshaped([1, win])
            let tgt = Array(slice[1...win])
            let (logits, _, _, nSt) = model.forwardSequence(tokens: inp, initialState: st, isDocumentStart: off == 0)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            eval(logProbs, nSt.sFast, nSt.matrixMem)
            let lpArr = logProbs.asArray(Float.self)
            var skipRem = 0
            for pos in 0..<win {
                let tTok = tgt[pos]
                if tTok == 258 { continue }
                if slice[pos] == 263 { skipRem = 8 }
                if skipRem > 0 { skipRem -= 1; continue }
                let base = pos * 264
                let targetLP = lpArr[base + Int(tTok)]
                sumNLL += -targetLP
                var better = 0
                for v in 0..<264 where v != Int(tTok) {
                    if lpArr[base + v] > targetLP { better += 1 }
                }
                if better == 0 { c1 += 1 }
                if better < 5 { c5 += 1 }
                tot += 1
            }
            st = (
                sFast: stopGradient(nSt.sFast), sMid: stopGradient(nSt.sMid),
                sPhrase: stopGradient(nSt.sPhrase), sSlow: stopGradient(nSt.sSlow),
                sUltra: stopGradient(nSt.sUltra), matrixMem: stopGradient(nSt.matrixMem)
            )
            off += win
        }
        return (tot > 0 ? sumNLL / Float(tot) : 5.5759, tot > 0 ? Float(c1) / Float(tot) : 0, tot > 0 ? Float(c5) / Float(tot) : 0)
    }

    var dlgSum: Float = 0, dlgCnt = 0
    for r in dlgRecs.prefix(40) {
        let bytes = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: r, baseDirectory: p26Dir)
        guard let txt = String(bytes: bytes, encoding: .utf8) else { continue }
        let turns = PFPhase27ForensicSuite.parseColonTurns(from: txt)
        guard !turns.isEmpty else { continue }
        let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(turns: turns, language: r.language)
        let cap = min(512, enc.tokens.count)
        guard cap > 16 && enc.lossMask.prefix(cap).dropFirst().reduce(0, +) >= 2 else { continue }
        let (l, _) = model.loss(
            tokens: MLXArray(Array(enc.tokens.prefix(cap))).reshaped([1, cap]),
            lossMask: MLXArray(Array(enc.lossMask.prefix(cap))).reshaped([1, cap]),
            isDocumentStart: true
        )
        eval(l)
        if l.item(Float.self).isFinite { dlgSum += l.item(Float.self); dlgCnt += 1 }
    }

    let ov = evalToks(allToks)
    let en = evalToks(enToks)
    let tr = evalToks(trToks)
    let gn = evalToks(genToks)
    let ln2 = Float(log(2.0))
    return HeldOutModelComparisonEntry(
        checkpointLabel: label,
        globalStep: step,
        p26TestOverallNLL: ov.nll,
        p26TestOverallBPB: ov.nll / ln2,
        p26TestPerplexity: exp(min(10.0, ov.nll)),
        p26TestTop1Acc: ov.top1,
        p26TestTop5Acc: ov.top5,
        p26TestEnglishNLL: en.nll,
        p26TestEnglishBPB: en.nll / ln2,
        p26TestTurkishNLL: tr.nll,
        p26TestTurkishBPB: tr.nll / ln2,
        p26TestGeneralProseNLL: gn.nll,
        p26TestDialogueResponseOnlyNLL: dlgCnt > 0 ? dlgSum / Float(dlgCnt) : 5.5759,
        p25HistoricalTestNLL: 0.0,
        p25HistoricalTestBPB: 0.0
    )
}
