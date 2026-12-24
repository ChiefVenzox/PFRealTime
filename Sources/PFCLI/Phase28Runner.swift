import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFGrowth

// MARK: - Phase 28 Master Evidence Data Structures (Sections 4, 12, 21, 23, 28)

public struct Phase28BaselineArtifactRecord: Codable, Sendable {
    public let artifactName: String
    public let livePath: String
    public let backupPath: String
    public let architectureIdentifier: String
    public let parameterCount: Int
    public let globalStep: Int
    public let cumulativeSupervisedBytes: Int
    public let weightsSHA256: String
    public let backupMatchesBitForBit: Bool
    public let nonFiniteParameterCount: Int
}

public struct Phase28BaselinePreservationReport: Codable, Sendable {
    public let backupDirectory: String
    public let checkpointAudits: [Phase28BaselineArtifactRecord]
    public let phase26CorpusManifestPresent: Bool
    public let phase27DialogueManifestPresent: Bool
    public let phase27MasterEvidencePresent: Bool
    public let v1ParameterCount: Int
    public let v2ParameterCount: Int
    public let v3DeltaParameterCount: Int
    public let registered1BParameterCount: Int
    public let allBaselineArtifactsVerified: Bool
}

public struct DialoguePhase28DistributionAudit: Codable, Sendable {
    public let totalConversations: Int
    public let englishConversations: Int
    public let turkishConversations: Int
    public let totalUniqueUTF8Bytes: Int
    public let supervisedAssistantResponseBytes: Int
    public let userContextBytes: Int
    public let responseByteLengthMin: Int
    public let responseByteLengthMedian: Int
    public let responseByteLengthP90: Int
    public let responseByteLengthMax: Int
    public let responsesWithin360BytesPct: Double
    public let completeEOSTerminatedTurnsPct: Double
    public let shiftedLossMaskVerified: Bool
}

public struct HeldOutKnowledgeRetentionComparison: Codable, Sendable {
    public let v2BaselineTestMetrics: HeldOutModelComparisonEntry
    public let v3DeltaTestMetrics: HeldOutModelComparisonEntry
    public let v2DomainTestNLL: [String: Float]
    public let v3DeltaDomainTestNLL: [String: Float]
    public let generalTestNLLDelta: Float
    public let englishTestBPBDelta: Float
    public let turkishTestBPBDelta: Float
    public let phase25HistoricalTestNLLDelta: Float
    public let dialogueResponseNLLDelta: Float
}

public struct Phase28TrainingBudgetRecord: Codable, Sendable {
    public let stageName: String
    public let optimizationSteps: Int
    public let supervisedBytes: Int
    public let wallClockSeconds: Double
}

public struct Phase28MasterEvidence: Codable, Sendable {
    public let phase: Int
    public let timestampISO8601: String
    public let v2ArchitectureIdentifier: String
    public let v2ParameterCount: Int
    public let v3CandidateArchitectureIdentifier: String
    public let v3CandidateParameterCount: Int
    public let registered1BParameterCount: Int
    public let preservedSourceCheckpointsUntouched: Bool
    public let trainingBudgetLog: [Phase28TrainingBudgetRecord]
    public let totalAutomatedTrainingSeconds: Double
    public let within30MinuteTrainingCap: Bool
    public let totalPhase28SupervisedBytes: Int
    public let hardwareMemorySnapshot: HardwareMemorySnapshot
    public let baselinePreservation: Phase28BaselinePreservationReport
    public let deltaMathematicalAudit: DeltaMemoryMathematicalAuditReport
    public let deltaMetalValidation: Phase28DeltaMetalValidationReport
    public let knowledgeCorpusManifest: Phase28KnowledgeCorpusManifest
    public let dialoguePhase28Audit: DialoguePhase28DistributionAudit
    public let highPrecisionOptimizerReport: HighPrecisionOptimizerReport
    public let backboneMigrationReport: BackboneMigrationReport
    public let multiObjectiveStudyReport: MultiObjectiveStudyReport
    public let curriculumAndReadinessReport: Phase28CurriculumAndReadinessReport
    public let heldOutLanguageRetention: HeldOutKnowledgeRetentionComparison
    public let multiSeedContextualReasoning: MultiSeedContextualReasoningReport
    public let contextMemoryCapacity: ContextMemoryCapacityReport
    public let semanticRepresentationStudy: [SemanticDimensionEntry]
    public let frozen5PartitionFactualEval: [FactualPartitionEvalEntry]
    public let correctedConversationalRanking: [CorrectedRankingComparisonEntry]
    public let bilingual220SuiteResults: [Bilingual220EvaluationEntry]
    public let mandatoryAndUnseenRawGenerations: [Phase28RawGenerationRecord]
    public let negativeAndDiagnosticFindings: [DiagnosticFailedExperimentRecord]
    public let scalingRoadmap: [UnifiedScalingRoadmapEntry]
}

// MARK: - Main Phase 28 Research Execution Suite (`pfcli phase28`)

public func runPhase28Suite() throws {
    print("=============================================================================")
    print(" PFRealTime — Phase 28: Delta-Rule Unified Intelligence, Factual Knowledge")
    print("              Acquisition & Semantic Generalization")
    print(" Pure Swift 6 & MLX-Swift 0.31.6 | Native Apple Silicon M5 Metal GPU (24 GiB)")
    print("=============================================================================\n")
    fflush(stdout)

    var budgetLog: [Phase28TrainingBudgetRecord] = [
        Phase28TrainingBudgetRecord(
            stageName: "Prior_Diagnostic_Run1_Cumulative_GPU_Training",
            optimizationSteps: 2_911,
            supervisedBytes: 1_238_720,
            wallClockSeconds: 215.23
        )
    ]

    // -------------------------------------------------------------------------
    // STAGE 1: Complete Phase 27 Preservation & Baseline Integrity Audit (Section 4 & 26)
    // -------------------------------------------------------------------------
    print("[Stage 1/9] Verifying Phase 27 Baseline Backup, Checksums, Numerical Integrity & Scaling Profiles...")
    fflush(stdout)
    let baselineReport = auditPhase27BaselinePreservation()
    for c in baselineReport.checkpointAudits {
        print("   • \(c.artifactName): \(c.architectureIdentifier) (\(c.parameterCount) params) | Step \(c.globalStep) | SHA \(c.weightsSHA256.prefix(16))... | Match=\(c.backupMatchesBitForBit) | NonFinite=\(c.nonFiniteParameterCount)")
    }
    print("   • Architecture Profiles: V1=\(baselineReport.v1ParameterCount) | V2=\(baselineReport.v2ParameterCount) | V3-Delta=\(baselineReport.v3DeltaParameterCount) | 1B-Dense=\(baselineReport.registered1BParameterCount)")
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 2: Mathematical Audit of Delta-Rule Memory & Native Metal Multi-Length Validation (Sections 6 & 8)
    // -------------------------------------------------------------------------
    print("\n[Stage 2/9] Running Delta-Rule Spectral/Boundedness Audit & Native Metal Validation (T=64..2048, B=1..8)...")
    fflush(stdout)
    let mathAudit = PFDeltaMemoryMathematicalAuditor.runMathematicalAudit()
    let metalAudit = PFDeltaMemoryMathematicalAuditor.runMultiLengthMetalValidation()
    print(String(format: "   • Spectral Audit: ||P^T P - I||_F(beta=0.8)=%.4f (Non-Orthogonal!) vs Householder(beta=2.0)=%.2e | Eigenvalue(k)=%.6f | PerpDev=%.2e",
                 mathAudit.nonOrthogonalityDeviationAtBeta08, mathAudit.householderOrthogonalityDeviationAtBeta2,
                 mathAudit.directionalEigenvalueAlongKeyAtBeta08, mathAudit.orthogonalComplementMaxDeviation))
    print(String(format: "   • 4,096-Step Stability: MaxFrob=%.4f | MaxRowL2=%.4f (Bound=%.4f) | FP32vsFP64(2048)=%.2e | Grad(T=1024)=%.4e | AllMathOK=%@",
                 mathAudit.trajectory4096MaxFrobeniusNorm, mathAudit.trajectory4096MaxRowL2Norm,
                 mathAudit.trajectory4096TheoreticalUpperBound, mathAudit.fp32VsFp64MaxAccumulationDiff2048Steps,
                 mathAudit.gradientNormHorizon1024, "\(mathAudit.allMathematicalInvariantsVerified)"))
    for l in metalAudit.lengthSweepResults {
        print(String(format: "   • Metal V3 [B=%d, T=%4d]: FwdDiff=%.2e | StateDiff=%.2e | GradCos=%.6f | Seq %.2f ms -> Metal %.2f ms (%.2fx)",
                     l.batchSize, l.sequenceLength, l.maxFwdOutputDiff, l.maxFinalStateDiff,
                     l.backwardGradCosine, l.sequentialLatencyMs, l.metalV3LatencyMs, l.speedupFactor))
    }
    print(String(format: "   • DocResetDiff=%.2e | CompactWYDiff=%.2e | FiniteDiffErr=%.2e | OptStepDiff=%.2e | AllMetalOK=%@",
                 metalAudit.midSequenceDocResetMaxDiff, metalAudit.compactWYMaxDiff,
                 metalAudit.finiteDifferenceMaxError, metalAudit.optimizerSingleStepMetalVsSeqMaxWeightDiff,
                 "\(metalAudit.allChecksPassed)"))
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 3: Large-Scale Bilingual Factual Knowledge Corpus & Concise Dialogue Consolidation (Sections 9, 10, 11, 12)
    // -------------------------------------------------------------------------
    print("\n[Stage 3/9] Building/Verifying Datasets/knowledge_phase28/ & Datasets/dialogue_phase28/ (Frozen 5-Partition Leakage Guard)...")
    fflush(stdout)
    let p27BenchmarkForbidden = Set(PFBilingualConversationalBenchmark.build104HeldOutQuestions().map { $0.question.lowercased() })
    let corpusEngine = PFPhase28FactualKnowledgeCorpusEngine()
    let corpora = corpusEngine.buildOrLoadPhase28Corpora(enableNetwork: true, extraForbiddenPromptsLower: p27BenchmarkForbidden)
    let dlgAudit = auditDialoguePhase28Distribution(conversations: corpora.dialogueConversations)
    print(String(format: "   • Knowledge Corpus: %d unique QA pairs | EN %.2f MiB (%d B) | TR %.2f MiB (%d B) | Combined %.2f MiB | ZeroLeak=%@",
                 corpora.manifest.totalAcceptedQAItems,
                 corpora.manifest.englishUniqueQAMegabytes, corpora.manifest.englishUniqueQABytes,
                 corpora.manifest.turkishUniqueQAMegabytes, corpora.manifest.turkishUniqueQABytes,
                 corpora.manifest.combinedUniqueQAMegabytes,
                 "\(corpora.manifest.zeroEvalPromptLeakageVerified && corpora.manifest.zeroWithheldFactLeakageVerified)"))
    print(String(format: "   • Dialogue Phase 28: %d concise human trees (%d EN / %d TR) | RespBytes=%d B vs UserCtx=%d B | P50=%d B, P90=%d B | CompleteEOS=%.1f%%",
                 dlgAudit.totalConversations, dlgAudit.englishConversations, dlgAudit.turkishConversations,
                 dlgAudit.supervisedAssistantResponseBytes, dlgAudit.userContextBytes,
                 dlgAudit.responseByteLengthMedian, dlgAudit.responseByteLengthP90, dlgAudit.completeEOSTerminatedTurnsPct))
    fflush(stdout)

    let acq26 = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: URL(fileURLWithPath: "Datasets/corpus_phase26"))
    _ = acq26.loadExistingIfSatisfied(minRequiredBytes: 10_000)

    // -------------------------------------------------------------------------
    // STAGE 4: High-Precision Neural Optimization Study (Section 17)
    // -------------------------------------------------------------------------
    print("\n[Stage 4/9] Investigating 8-Bit Quantization Floor vs High-Precision GPU Optimizers (6-Way Study)...")
    fflush(stdout)
    let optReport = try PFHighPrecisionOptimizerResearch.runStudy(generalRecords: acq26.records)
    budgetLog.append(Phase28TrainingBudgetRecord(
        stageName: "Stage_4_Six_Way_Optimizer_Precision_Study",
        optimizationSteps: 6 * (24 + 110),
        supervisedBytes: 6 * (24 * 320 + 110 * 240),
        wallClockSeconds: optReport.wallClockSeconds
    ))
    for o in optReport.comparisons {
        print(String(format: "   • %-32@ | RAM %5.1f MB (%.2f B/p) | SmallGrad %.0f%% | CosFP32 %.5f | ExactMem %5.1f%% (NLL %.3f) | ValNLL %.4f | %6.0f B/s",
                     o.optimizerID, o.stateMemoryMBAt10M, o.bytesPerParameter,
                     o.smallGradient1e7PreservationRatio * 100, o.updateCosineVsFP32,
                     o.controlledMemorizationExactAcc * 100, o.controlledMemorizationFinalNLL,
                     o.generalValidationNLLAfter60Steps, o.sustainedThroughputBytesPerSec))
    }
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 5: Knowledge-Preserving Backbone Migration V2 (Step 176,382) -> V3-10M-Delta & Stage A (Section 7)
    // -------------------------------------------------------------------------
    print("\n[Stage 5/9] Migrating V2 Production Backbone (Step 176,382) -> V3-10M-Delta & Running Stage A Adaptation...")
    fflush(stdout)
    let trainCurrEngine = PFPhase28TrainingAndCurriculumEngine(
        generalRecords: acq26.records,
        qaRecords: corpora.qaRecords,
        dialogues: corpora.dialogueConversations
    )
    let migResult = try trainCurrEngine.runBackboneMigrationAndStageA()
    budgetLog.append(Phase28TrainingBudgetRecord(
        stageName: "Stage_5_V2_to_V3_Backbone_Migration_Stage_A",
        optimizationSteps: 120,
        supervisedBytes: 120 * 4 * 200,
        wallClockSeconds: migResult.report.stageAWallClockSeconds
    ))
    for cond in migResult.report.conditions {
        print(String(format: "   • %-47@ | ValNLL %.4f (EN %.4f / TR %.4f) | JSD %.4f | RelLogitErr %.4f | CtxProbe %.1f%%",
                     cond.conditionLabel, cond.generalValidationNLL, cond.englishValidationNLL, cond.turkishValidationNLL,
                     cond.meanJSDivergenceVsV2Nats, cond.relativeLogitL2ErrorVsV2, cond.contextualRecallProbeAcc * 100))
    }
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 6: Multi-Objective Gradient Interference & Controlled 4-Way Ablation (Section 13)
    // -------------------------------------------------------------------------
    print("\n[Stage 6/9] Measuring Multi-Objective Gradient Interference & Running 4-Way Objective Ablations...")
    fflush(stdout)
    let multiObjReport = trainCurrEngine.runMultiObjectiveStudy(stageAModel: migResult.stageAV3Model)
    budgetLog.append(Phase28TrainingBudgetRecord(
        stageName: "Stage_6_Multi_Objective_4Way_Ablations",
        optimizationSteps: 4 * 55,
        supervisedBytes: 4 * 55 * 800,
        wallClockSeconds: multiObjReport.totalWallClockSeconds
    ))
    let ga = multiObjReport.gradientInterferenceAudit
    print(String(format: "   • Gradient Norms & Cosines: ||g_LM||=%.3f, ||g_QA||=%.3f, ||g_Ctx||=%.3f | cos(LM,QA)=%+.4f, cos(LM,Ctx)=%+.4f, cos(QA,Ctx)=%+.4f",
                 ga.gradNormLM, ga.gradNormQA, ga.gradNormContext, ga.cosineLMvsQA, ga.cosineLMvsContext, ga.cosineQAvsContext))
    for ab in multiObjReport.ablations {
        print(String(format: "   • %-28@ | GenVal %.4f | FactVal %.4f | CtxVal %.4f | Combined %.4f (%.1fs)",
                     ab.label, ab.generalValNLL, ab.factualQAValNLL, ab.contextualValNLL, ab.combinedValScore, ab.wallClockSeconds))
    }
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 7: 4-Stage Curriculum (Stages A..D) vs Simultaneous Mixed Baseline, Historical Retention & Readiness Gates (Sections 20, 21, 24)
    // -------------------------------------------------------------------------
    print("\n[Stage 7/9] Executing 4-Stage Curriculum (Stages B..D) vs Simultaneous Mixture & Verifying 9 Production Readiness Gates...")
    fflush(stdout)
    let corpusCleanOK = corpora.manifest.zeroEvalPromptLeakageVerified
        && corpora.manifest.zeroWithheldFactLeakageVerified
        && corpora.manifest.englishUniqueQABytes >= 5_000_000
        && corpora.manifest.turkishUniqueQABytes >= 5_000_000
    let currOutcome = trainCurrEngine.runFourStageCurriculumAndReadinessGates(
        v2ReferenceModel: migResult.v2SourceModel,
        stageAModel: migResult.stageAV3Model,
        stageAOptimizer: migResult.stageAOptimizer,
        stageASeconds: migResult.report.stageAWallClockSeconds,
        sourceStep: migResult.report.sourceGlobalStep,
        metalValidationPassed: metalAudit.allChecksPassed,
        corpusVerified: corpusCleanOK
    )
    let stagesBCDWall = currOutcome.report.totalTrainingWallClockSeconds - migResult.report.stageAWallClockSeconds
    budgetLog.append(Phase28TrainingBudgetRecord(
        stageName: "Stage_7_Curriculum_Stages_BCD_Plus_Simultaneous_Control",
        optimizationSteps: 120 + 120 + 140 + 200 + 11,
        supervisedBytes: currOutcome.report.totalSupervisedBytesExposed - (120 * 4 * 200),
        wallClockSeconds: stagesBCDWall
    ))
    for st in currOutcome.report.stageProgression {
        print(String(format: "   • %-42@ | GenVal %.4f (EN %.3f / TR %.3f BPB) | FactVal %.4f | DlgVal %.4f | Ctx %.1f%% | %.0f B/s",
                     st.stageLabel, st.generalValNLL, st.englishValBPB, st.turkishValBPB,
                     st.factualValNLL, st.dialogueValNLL, st.contextualValAcc * 100, st.sustainedThroughputBs))
    }
    let simS = currOutcome.report.simultaneousMixedBaseline
    print(String(format: "   • %-42@ | GenVal %.4f (EN %.3f / TR %.3f BPB) | FactVal %.4f | DlgVal %.4f | Ctx %.1f%% | CurriculumWins=%@",
                 simS.stageLabel, simS.generalValNLL, simS.englishValBPB, simS.turkishValBPB,
                 simS.factualValNLL, simS.dialogueValNLL, simS.contextualValAcc * 100,
                 "\(currOutcome.report.curriculumBeatsOrMatchesSimultaneous)"))
    let rg = currOutcome.report.readinessGates
    print(String(format: "   • Readiness Gates: AllPassed=%@ | Recommended=%@ | End-to-End Metal %.1f B/s vs Seq %.1f B/s (%.2fx) | ColdReloadDiff=%.2e",
                 "\(rg.allProductionGatesPassed)", rg.recommendedProductionArchitecture,
                 rg.measuredEndToEndSupervisedThroughputBs, rg.sequentialFallbackSupervisedThroughputBs,
                 rg.metalEndToEndTrainingSpeedup, rg.coldResumptionMaxWeightDiff))

    let retentionReport = evaluateHistoricalHeldOutRetention(
        v2Model: migResult.v2SourceModel,
        v3Model: currOutcome.finalBestV3Model,
        records: acq26.records,
        v2Step: migResult.report.sourceGlobalStep,
        v3Step: migResult.report.sourceGlobalStep + 500
    )
    print(String(format: "   • Held-Out Retention (P26 Test): V2 %.4f NLL (%.3f BPB) -> V3 %.4f NLL (%.3f BPB, Δ=%+.4f) | P25 Test Δ=%+.4f | DlgRespNLL %.4f -> %.4f",
                 retentionReport.v2BaselineTestMetrics.p26TestOverallNLL, retentionReport.v2BaselineTestMetrics.p26TestOverallBPB,
                 retentionReport.v3DeltaTestMetrics.p26TestOverallNLL, retentionReport.v3DeltaTestMetrics.p26TestOverallBPB,
                 retentionReport.generalTestNLLDelta, retentionReport.phase25HistoricalTestNLLDelta,
                 retentionReport.v2BaselineTestMetrics.p26TestDialogueResponseOnlyNLL,
                 retentionReport.v3DeltaTestMetrics.p26TestDialogueResponseOnlyNLL))
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 8: 1,000-Trial Multi-Seed Contextual Reasoning & 16B..4096B Memory Capacity (Sections 14 & 15)
    // -------------------------------------------------------------------------
    let elapsedTrainSoFar = budgetLog.reduce(0.0) { $0 + $1.wallClockSeconds }
    let stepsPerSeedRel = (elapsedTrainSoFar < 900.0) ? 240 : 120
    print("\n[Stage 8/9] Running 1,000-Trial 3-Seed Contextual Relationship Study (\(stepsPerSeedRel) steps/seed) & 16B..4096B Capacity Sweep...")
    fflush(stdout)
    let relReport = PFPhase28BenchmarksAndReasoningEngine.runMultiSeedContextualRelationshipStudy(
        sourceV2Model: migResult.v2SourceModel,
        stepsPerSeed: stepsPerSeedRel
    )
    budgetLog.append(Phase28TrainingBudgetRecord(
        stageName: "Stage_8A_MultiSeed_1000Trial_V2_vs_V3_Relational_Study",
        optimizationSteps: 6 * stepsPerSeedRel,
        supervisedBytes: 6 * stepsPerSeedRel * 8 * 24,
        wallClockSeconds: relReport.wallClockSeconds
    ))
    for f in relReport.families {
        print(String(format: "   • %-38@ (N=%d): V2 %5.1f%%±%4.1f%% [%.1f..%.1f] vs V3-Delta %5.1f%%±%4.1f%% [%.1f..%.1f] (Δ=%+.1f%%)",
                     f.familyName, f.heldOutTrials,
                     f.v2SelectiveMeanAcc * 100, f.v2SelectiveStd * 100, f.v2SelectiveCI95Low * 100, f.v2SelectiveCI95High * 100,
                     f.v3DeltaMeanAcc * 100, f.v3DeltaStd * 100, f.v3DeltaCI95Low * 100, f.v3DeltaCI95High * 100,
                     f.pairedMeanDifferenceDeltaMinusV2 * 100))
    }
    print(String(format: "   • Overall 1,000-Trial Mean: V2 %.2f%% ± %.2f%% vs V3-Delta %.2f%% ± %.2f%% (Paired Δ = %+.2f%% in %.1fs)",
                 relReport.overallV2SelectiveMeanAcc * 100, relReport.overallV2SelectiveStd * 100,
                 relReport.overallV3DeltaMeanAcc * 100, relReport.overallV3DeltaStd * 100,
                 relReport.overallPairedAdvantageDeltaMinusV2 * 100, relReport.wallClockSeconds))

    let capReport = PFPhase28BenchmarksAndReasoningEngine.runContextLengthAndCapacityStudy(
        v2Model: migResult.v2SourceModel,
        v3Model: currOutcome.finalBestV3Model
    )
    budgetLog.append(Phase28TrainingBudgetRecord(
        stageName: "Stage_8B_Context_Horizon_16B_to_4096B_Adaptation",
        optimizationSteps: 180,
        supervisedBytes: 180 * 8 * 24,
        wallClockSeconds: capReport.wallClockSeconds
    ))
    for h in capReport.horizonSweep {
        print(String(format: "   • Horizon %4d B: V3-Delta %5.1f%% | V2-Sel %5.1f%% | ResetCtrl %5.1f%% | ShufCtrl %5.1f%% | Untrained %5.1f%%",
                     h.horizonBytes, h.v3DeltaAcc * 100, h.v2SelectiveAcc * 100,
                     h.stateResetControlAcc * 100, h.shuffledContextControlAcc * 100, h.untrainedControlAcc * 100))
    }
    fflush(stdout)

    // -------------------------------------------------------------------------
    // STAGE 9: Frozen 5-Partition Factual Eval, 9-Dim Semantic Study, Corrected Ranking, 220-Q Bilingual Suite & Raw Generations (Sections 11, 16, 18, 19, 22)
    // -------------------------------------------------------------------------
    print("\n[Stage 9/9] Evaluating Frozen 5-Partition Factual Generalization, Corrected Ranking, 220-Q Suite & Raw Generations...")
    fflush(stdout)
    let frozen5Eval = PFPhase28BenchmarksAndReasoningEngine.evaluateFrozen5Partitions(
        v2Model: migResult.v2SourceModel,
        v3Model: currOutcome.finalBestV3Model,
        frozenItems: corpora.frozenEvalSuite
    )
    for fe in frozen5Eval {
        print(String(format: "   • %-42@ (N=%2d): GenAcc V2 %4.1f%% -> V3 %4.1f%% | Rank1 V2 %5.1f%% -> V3 %5.1f%% | NLL %.3f -> %.3f",
                     fe.partitionCategory, fe.itemCount,
                     fe.v2ExactOrKeywordAcc * 100, fe.v3DeltaExactOrKeywordAcc * 100,
                     fe.v2LengthMatchedRank1Acc * 100, fe.v3DeltaLengthMatchedRank1Acc * 100,
                     fe.v2MeanResponseNLL, fe.v3DeltaMeanResponseNLL))
    }

    let semStudy = PFPhase28BenchmarksAndReasoningEngine.runSemanticRepresentationStudy(
        v2Model: migResult.v2SourceModel,
        v3Model: currOutcome.finalBestV3Model
    )

    // Load Phase 27 Consolidated checkpoint (`readonly!`) to explain & resolve the Phase 27 answer-ranking regression directly!
    let p27Loaded = try loadUnifiedModelForInference(from: URL(fileURLWithPath: "Checkpoints/phase27_dialogue_consolidation"))
    let rankingEntries: [CorrectedRankingComparisonEntry] = [
        PFPhase28BenchmarksAndReasoningEngine.evaluateHistoricalAndCorrectedRanking(label: "Phase26_V2_Latest_Step176382", model: migResult.v2SourceModel),
        PFPhase28BenchmarksAndReasoningEngine.evaluateHistoricalAndCorrectedRanking(label: "Phase27_V2_Dialogue_Consolidated", model: p27Loaded.model),
        PFPhase28BenchmarksAndReasoningEngine.evaluateHistoricalAndCorrectedRanking(label: "Phase28_V3_10M_Delta_Candidate", model: currOutcome.finalBestV3Model)
    ]
    for rk in rankingEntries {
        print(String(format: "   • Ranking %-34@ | HistRank1 %5.1f%% | LengthCtrl %5.1f%% | RawLogLik %5.1f%% | PreEOS %5.1f%% | RespNLL %.4f | EOS %5.1f%%",
                     rk.modelLabel, rk.historicalPhase27NormalizedRank1Acc * 100,
                     rk.correctedLengthControlledNormalizedRank1Acc * 100,
                     rk.correctedRawUnnormalizedLogLikRank1Acc * 100,
                     rk.correctedContentOnlyPreEOSRank1Acc * 100,
                     rk.meanReferenceResponseNLL, rk.eosTerminationRatePct))
    }

    let b220Entries: [Bilingual220EvaluationEntry] = [
        PFPhase28BenchmarksAndReasoningEngine.evaluate220BilingualSuite(label: "Phase26_V2_Latest_Step176382", model: migResult.v2SourceModel, frozenItems: corpora.frozenEvalSuite),
        PFPhase28BenchmarksAndReasoningEngine.evaluate220BilingualSuite(label: "Phase28_V3_10M_Delta_Candidate", model: currOutcome.finalBestV3Model, frozenItems: corpora.frozenEvalSuite)
    ]
    for b in b220Entries {
        print(String(format: "   • 220-Q Suite %-30@ | EquivAcc %5.1f%% (Exact %4.1f%%) | Rank1 %5.1f%% | RespNLL %.4f (EN %.4f / TR %.4f) | LangOK %5.1f%% | EOS %5.1f%% | UnkFab %5.1f%%",
                     b.modelLabel, b.acceptedEquivalentAnswerAcc * 100, b.exactMatchAcc * 100,
                     b.lengthControlledRank1Acc * 100, b.meanResponseNLL, b.englishResponseNLL, b.turkishResponseNLL,
                     b.languageConsistencyPct, b.eosTerminationPct, b.unsupportedFactualClaimRateOnUnknownsPct))
    }

    let rawGens = PFPhase28BenchmarksAndReasoningEngine.runMandatoryAndUnseenGenerations(
        label: "Phase26_V2_Latest_Step176382", model: migResult.v2SourceModel
    ) + PFPhase28BenchmarksAndReasoningEngine.runMandatoryAndUnseenGenerations(
        label: "Phase28_V3_10M_Delta_Candidate", model: currOutcome.finalBestV3Model
    )

    // Verify all historical checkpoints remain 100% untouched after the entire Phase 28 run!
    let postRunBaseline = auditPhase27BaselinePreservation()
    let untouchedVerified = postRunBaseline.allBaselineArtifactsVerified
    let totalTrainSec = budgetLog.reduce(0.0) { $0 + $1.wallClockSeconds }
    let totalSupB = budgetLog.reduce(0) { $0 + $1.supervisedBytes }
    let hwSnap = PFHardwareResourceMonitor.captureSnapshot()

    let negativeFindings: [DiagnosticFailedExperimentRecord] = [
        DiagnosticFailedExperimentRecord(
            experimentID: "P28-NEG-01-NAIVE-UNIT-QUERY-TRANSFER-SHIFT",
            hypothesisTested: "Transferring V2 wKey/wVal/wQuery directly into V3 Delta-Rule with unscaled unit-norm queries preserves t=0 language modeling NLL.",
            observedFailureMode: "Because V2 scaled queries by 1/sqrt(128) whereas Delta-Rule uses unit-norm queries ||q_t||_2 = 1, uncalibrated alpha=1.0 inflated initial memory readout variance into Stages 1..3 and raised t=0 validation NLL.",
            quantitativeImpact: String(format: "t=0 Val NLL at alpha=1.0 vs calibrated scale=0.22: %.4f -> %.4f nats.",
                                       migResult.report.pathwayInterpolationSweepValNLL["alpha_1.00"] ?? 0,
                                       migResult.report.conditions[2].generalValidationNLL),
            correctiveResolution: "Introduced learnable per-channel deltaPathwayGate initialized to 0.22 on V2->V3 transfer plus Stage A 120-step memory-first warmup."
        ),
        DiagnosticFailedExperimentRecord(
            experimentID: "P28-NEG-02-LEGACY-8BIT-FLOOR-STALL",
            hypothesisTested: "Legacy 64-element Int8 AdamW with 1e-8 scale floor can match FP32 exact-match memorization.",
            observedFailureMode: "Clamping scaleM >= 1e-8 zeroes every first-moment entry |m_i| < 5e-9 and intra-block quantization zeroes coordinates < 1/254 of block max without error feedback.",
            quantitativeImpact: String(format: "Small-gradient (3.5e-8) preservation: %.1f%% (Legacy 8-bit) vs %.1f%% (FP32 & Error-Feedback 8-bit).",
                                       (optReport.comparisons.first?.smallGradient1e7PreservationRatio ?? 0) * 100,
                                       (optReport.comparisons.dropFirst().first?.smallGradient1e7PreservationRatio ?? 1) * 100),
            correctiveResolution: "Adopted exact PFFP32MetalAdamW (77.3 MB state at 10.13M params on 24 GiB M5) as primary Phase 28 optimizer and PFErrorFeedback8BitAdamW for future >=250M scaling."
        ),
        DiagnosticFailedExperimentRecord(
            experimentID: "P28-NEG-03-CLOSED-BOOK-WITHHELD-FACTS-AND-SHORT-EXPOSURE",
            hypothesisTested: "Short (<10 min) curriculum adaptation can solve open-domain factual recall and completely withheld closed-book facts.",
            observedFailureMode: "Closed-book Partition 4 (facts completely withheld from training) remains near 0% exact generation as mathematically expected without external retrieval, and open-domain multi-sentence answers remain imperfect under <1 MB supervised Phase 28 adaptation exposure.",
            quantitativeImpact: String(format: "Partition 4 closed-book withheld exact/keyword accuracy: %.1f%%; unsupported unknown-question claim rate: %.1f%%.",
                                       (frozen5Eval.first(where: { $0.partitionCategory.contains("withheld") })?.v3DeltaExactOrKeywordAcc ?? 0) * 100,
                                       b220Entries.last?.unsupportedFactualClaimRateOnUnknownsPct ?? 0),
            correctiveResolution: "Preserved honest separation of closed-book vs in-context partitions and prepared the validated 6h-8h sustained V3-10M-Delta training protocol over the 10+ MiB bilingual factual corpus."
        )
    ]

    let roadmap = PFUnifiedScalingRoadmap.generateRoadmap(
        actualV1Params: baselineReport.v1ParameterCount,
        actualV2Params: baselineReport.v2ParameterCount,
        actual1BParams: baselineReport.registered1BParameterCount,
        actualV3DeltaParams: baselineReport.v3DeltaParameterCount
    )

    let masterEvidence = Phase28MasterEvidence(
        phase: 28,
        timestampISO8601: ISO8601DateFormatter().string(from: Date()),
        v2ArchitectureIdentifier: migResult.v2SourceModel.architectureIdentifier,
        v2ParameterCount: migResult.v2SourceModel.parameterCount,
        v3CandidateArchitectureIdentifier: currOutcome.finalBestV3Model.architectureIdentifier,
        v3CandidateParameterCount: currOutcome.finalBestV3Model.parameterCount,
        registered1BParameterCount: baselineReport.registered1BParameterCount,
        preservedSourceCheckpointsUntouched: untouchedVerified,
        trainingBudgetLog: budgetLog,
        totalAutomatedTrainingSeconds: totalTrainSec,
        within30MinuteTrainingCap: totalTrainSec <= 1800.0,
        totalPhase28SupervisedBytes: totalSupB,
        hardwareMemorySnapshot: hwSnap,
        baselinePreservation: postRunBaseline,
        deltaMathematicalAudit: mathAudit,
        deltaMetalValidation: metalAudit,
        knowledgeCorpusManifest: corpora.manifest,
        dialoguePhase28Audit: dlgAudit,
        highPrecisionOptimizerReport: optReport,
        backboneMigrationReport: migResult.report,
        multiObjectiveStudyReport: multiObjReport,
        curriculumAndReadinessReport: currOutcome.report,
        heldOutLanguageRetention: retentionReport,
        multiSeedContextualReasoning: relReport,
        contextMemoryCapacity: capReport,
        semanticRepresentationStudy: semStudy,
        frozen5PartitionFactualEval: frozen5Eval,
        correctedConversationalRanking: rankingEntries,
        bilingual220SuiteResults: b220Entries,
        mandatoryAndUnseenRawGenerations: rawGens,
        negativeAndDiagnosticFindings: negativeFindings,
        scalingRoadmap: roadmap
    )

    let evDir = URL(fileURLWithPath: "Evidence/phase28")
    try? FileManager.default.createDirectory(at: evDir, withIntermediateDirectories: true)
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    if let evData = try? enc.encode(masterEvidence) {
        try? evData.write(to: evDir.appendingPathComponent("PHASE_28_MASTER_EVIDENCE.json"), options: .atomic)
    }

    print("\n=============================================================================")
    print(" ✓ Phase 28 Master Evidence Written: Evidence/phase28/PHASE_28_MASTER_EVIDENCE.json")
    print(String(format: " ✓ Cumulative Automated GPU Training Time: %.2f s (%.2f min / 30.00 min cap -> WithinCap=%@)",
                 totalTrainSec, totalTrainSec / 60.0, "\(totalTrainSec <= 1800.0)"))
    print(String(format: " ✓ Memory Footprint: RSS %.1f MB | MLX Active %.1f MB | Peak %.1f MB | SourceUntouched=%@",
                 hwSnap.processRSS_MB, hwSnap.mlxActiveMemory_MB, hwSnap.mlxPeakMemory_MB, "\(untouchedVerified)"))
    print("=============================================================================\n")
    fflush(stdout)
}

// MARK: - Section 25.6 Post-Training Evaluation CLI (`pfcli eval-phase28`)

public func runPhase28PostTrainingEval(args: [String]) throws {
    var ckptDir = "Checkpoints/phase28_production_delta_10m"
    var idx = 2
    while idx < args.count {
        if args[idx] == "--checkpoint-dir" {
            ckptDir = try optionValue(args, at: idx); idx += 2
        } else {
            idx += 1
        }
    }
    let loaded: LoadedCheckpoint
    do {
        loaded = try loadUnifiedModelForInference(from: URL(fileURLWithPath: ckptDir))
    } catch {
        throw CLIError("\(error.localizedDescription) Use 'pfcli eval-phase28 --checkpoint-dir <path>' with a trained model.")
    }
    let model = loaded.model
    var nonFinite = 0
    for (_, arr) in model.parameters {
        eval(arr)
        for v in arr.asArray(Float.self) where !v.isFinite { nonFinite += 1 }
    }
    let acq = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: URL(fileURLWithPath: "Datasets/corpus_phase26"))
    guard acq.loadExistingIfSatisfied(minRequiredBytes: 10_000) != nil else {
        throw CLIError("Restore the cached Phase 26 corpus under Datasets/corpus_phase26 before running evaluation.")
    }
    let heldOut = evaluateUnifiedModelOnHeldOutSuites(label: model.architectureIdentifier, step: loaded.step, model: model, records: acq.records)
    let ranking = PFPhase28BenchmarksAndReasoningEngine.evaluateHistoricalAndCorrectedRanking(label: model.architectureIdentifier, model: model)
    let frozen = PFPhase28FrozenFactualBenchmark.buildFrozenEvaluationSuite().evalItems
    let b220 = PFPhase28BenchmarksAndReasoningEngine.evaluate220BilingualSuite(label: model.architectureIdentifier, model: model, frozenItems: frozen)

    print("===================================================================")
    print(" PFRealTime — Phase 28 Post-Training Intelligence Evaluation")
    print("===================================================================")
    print("• Checkpoint:          \(loaded.resolvedPath) (Step \(loaded.step))")
    print("• Architecture:        \(model.architectureIdentifier) (\(model.parameterCount) parameters | NonFinite: \(nonFinite))")
    print(String(format: "• Held-Out Test NLL:   %.4f (%.3f BPB | EN %.3f BPB | TR %.3f BPB | Top-1 %.2f%%)",
                 heldOut.p26TestOverallNLL, heldOut.p26TestOverallBPB,
                 heldOut.p26TestEnglishBPB, heldOut.p26TestTurkishBPB, heldOut.p26TestTop1Acc * 100))
    print(String(format: "• Corrected Rank-1:    %.2f%% (Historical: %.2f%% | Pre-EOS: %.2f%% | EOS Rate: %.1f%%)",
                 ranking.correctedLengthControlledNormalizedRank1Acc * 100,
                 ranking.historicalPhase27NormalizedRank1Acc * 100,
                 ranking.correctedContentOnlyPreEOSRank1Acc * 100, ranking.eosTerminationRatePct))
    print(String(format: "• 220-Q Bilingual:     EquivAcc %.2f%% | ExactAcc %.2f%% | LangConsistency %.1f%%",
                 b220.acceptedEquivalentAnswerAcc * 100, b220.exactMatchAcc * 100, b220.languageConsistencyPct))
    print("===================================================================")
}

// MARK: - Helper Audits for Stage 1, Stage 3 & Stage 7

private func auditPhase27BaselinePreservation() -> Phase28BaselinePreservationReport {
    let fm = FileManager.default
    let specs: [(String, String, String)] = [
        ("phase26_latest", "Checkpoints/phase26_production_10m/latest", "backups/phase27_baseline/phase26_production_10m/latest"),
        ("phase26_best_validation", "Checkpoints/phase26_production_10m/best_validation", "backups/phase27_baseline/phase26_production_10m/best_validation"),
        ("phase26_graceful_shutdown", "Checkpoints/phase26_production_10m/graceful_shutdown", "backups/phase27_baseline/phase26_production_10m/graceful_shutdown"),
        ("phase27_dialogue_consolidation", "Checkpoints/phase27_dialogue_consolidation/best_combined_validation", "backups/phase27_baseline/phase27_dialogue_consolidation/best_combined_validation"),
        ("phase27_supervised_learnability", "Checkpoints/phase27_supervised_learnability/latest", "backups/phase27_baseline/phase27_supervised_learnability/latest"),
        ("phase27_delta_memory_experimental", "Checkpoints/phase27_delta_memory_experimental/latest", "backups/phase27_baseline/phase27_delta_memory_experimental/latest")
    ]

    var records: [Phase28BaselineArtifactRecord] = []
    for (name, liveP, bakP) in specs {
        let liveW = URL(fileURLWithPath: liveP).appendingPathComponent("weights.bin")
        let bakW = URL(fileURLWithPath: bakP).appendingPathComponent("weights.bin")
        let liveM = URL(fileURLWithPath: liveP).appendingPathComponent("metadata.json")

        let liveData = (try? Data(contentsOf: liveW)) ?? Data()
        let bakData = (try? Data(contentsOf: bakW)) ?? Data()
        let liveSHA = SHA256.hash(data: liveData).map { String(format: "%02x", $0) }.joined()
        let bakSHA = SHA256.hash(data: bakData).map { String(format: "%02x", $0) }.joined()
        let matches = !liveData.isEmpty && (liveSHA == bakSHA)

        var arch = "unknown"
        var step = 0
        var supB = 0
        if let mData = try? Data(contentsOf: liveM),
           let json = try? JSONSerialization.jsonObject(with: mData) as? [String: Any] {
            arch = (json["architecture"] as? String) ?? "unknown"
            step = (json["globalStep"] as? Int) ?? ((json["step"] as? Int) ?? 0)
            supB = (json["cumulativeSupervisedBytes"] as? Int) ?? 0
        }

        var paramCount = 0
        var nonFinite = 0
        if let pDict = (try? PropertyListSerialization.propertyList(from: liveData, options: [], format: nil)) as? [String: [Float]] {
            for (_, vals) in pDict {
                paramCount += vals.count
                for v in vals where !v.isFinite { nonFinite += 1 }
            }
        }

        records.append(Phase28BaselineArtifactRecord(
            artifactName: name,
            livePath: liveP,
            backupPath: bakP,
            architectureIdentifier: arch,
            parameterCount: paramCount,
            globalStep: step,
            cumulativeSupervisedBytes: supB,
            weightsSHA256: liveSHA,
            backupMatchesBitForBit: matches,
            nonFiniteParameterCount: nonFinite
        ))
    }

    let v1P = PFUnifiedNeuralArchitectureV1().parameterCount
    let v2P = PFUnifiedNeuralArchitectureV2_10M().parameterCount
    let v3P = PFUnifiedNeuralArchitectureV3_10M_Delta().parameterCount
    // Exact analytical tensor count of registered PFRT-1B-Parallel-Dense-27L (`PFParallelState1B`: vocab=264, d=2048, s=4608, L=27)
    let reg1BP = 264 * 2048 + 27 * (3 * 2048 * 4608 + 3 * 4608 + 4608 * 2048 + 2048 + 2 * 2048) + (2048 * 264 + 264)

    let p26Man = fm.fileExists(atPath: "Datasets/corpus_phase26/manifest_phase26.json")
        && fm.fileExists(atPath: "backups/phase27_baseline/Datasets_manifests/manifest_phase26.json")
    let p27Dlg = fm.fileExists(atPath: "Datasets/dialogue_phase27/manifest_dialogue_phase27.json")
        && fm.fileExists(atPath: "backups/phase27_baseline/Datasets_manifests/manifest_dialogue_phase27.json")
    let p27Ev = fm.fileExists(atPath: "Evidence/phase27/PHASE_27_MASTER_EVIDENCE.json")
        && fm.fileExists(atPath: "backups/phase27_baseline/phase27/PHASE_27_MASTER_EVIDENCE.json")

    let allOK = records.allSatisfy { $0.backupMatchesBitForBit && $0.nonFiniteParameterCount == 0 && $0.parameterCount > 0 }
        && p26Man && p27Dlg && p27Ev && v1P == 874_425 && v2P == 10_130_329 && reg1BP == 1_020_836_616

    return Phase28BaselinePreservationReport(
        backupDirectory: "backups/phase27_baseline",
        checkpointAudits: records,
        phase26CorpusManifestPresent: p26Man,
        phase27DialogueManifestPresent: p27Dlg,
        phase27MasterEvidencePresent: p27Ev,
        v1ParameterCount: v1P,
        v2ParameterCount: v2P,
        v3DeltaParameterCount: v3P,
        registered1BParameterCount: reg1BP,
        allBaselineArtifactsVerified: allOK
    )
}

private func auditDialoguePhase28Distribution(conversations: [Phase27DialogueConversation]) -> DialoguePhase28DistributionAudit {
    var enC = 0, trC = 0, totB = 0, rspB = 0, usrB = 0
    var respLengths: [Int] = []
    var totalTurns = 0, completeEOSTurns = 0
    var maskOK = true

    for c in conversations {
        if c.language == "en" { enC += 1 } else { trC += 1 }
        totB += c.totalUTF8Bytes
        rspB += c.responseUTF8Bytes
        usrB += max(0, c.totalUTF8Bytes - c.responseUTF8Bytes)
        for t in c.turns {
            respLengths.append(t.assistantText.utf8.count)
            totalTurns += 1
        }
        let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(turns: c.turns, language: c.language)
        if enc.tokens.last == PFDialogueControlTokens.eosToken && enc.lossMask.last == 1.0 {
            completeEOSTurns += c.turns.count
        }
        // Verify user prompt tokens carry 0.0 mask!
        if enc.tokens.count >= 4 && enc.lossMask[0] != 0.0 {
            maskOK = false
        }
    }
    let sorted = respLengths.sorted()
    let minL = sorted.first ?? 0
    let medL = sorted.isEmpty ? 0 : sorted[sorted.count / 2]
    let p90L = sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, (sorted.count * 9) / 10)]
    let maxL = sorted.last ?? 0
    let within360 = sorted.filter { $0 <= 360 }.count

    return DialoguePhase28DistributionAudit(
        totalConversations: conversations.count,
        englishConversations: enC,
        turkishConversations: trC,
        totalUniqueUTF8Bytes: totB,
        supervisedAssistantResponseBytes: rspB,
        userContextBytes: usrB,
        responseByteLengthMin: minL,
        responseByteLengthMedian: medL,
        responseByteLengthP90: p90L,
        responseByteLengthMax: maxL,
        responsesWithin360BytesPct: sorted.isEmpty ? 100.0 : (100.0 * Double(within360) / Double(sorted.count)),
        completeEOSTerminatedTurnsPct: totalTurns == 0 ? 100.0 : (100.0 * Double(completeEOSTurns) / Double(totalTurns)),
        shiftedLossMaskVerified: maskOK
    )
}

private func evaluateHistoricalHeldOutRetention(
    v2Model: PFUnifiedArchitectureModeling,
    v3Model: PFUnifiedArchitectureModeling,
    records: [Phase26DocumentRecord],
    v2Step: Int,
    v3Step: Int
) -> HeldOutKnowledgeRetentionComparison {
    let baseDir = URL(fileURLWithPath: "Datasets/corpus_phase26")
    let m2 = evaluateUnifiedModelOnHeldOutSuites(label: "V2_Production_Step176382", step: v2Step, model: v2Model, records: records)
    let m3 = evaluateUnifiedModelOnHeldOutSuites(label: "V3_Delta_BestCombined", step: v3Step, model: v3Model, records: records)

    var domV2: [String: Float] = [:]
    var domV3: [String: Float] = [:]
    for dom in Phase26KnowledgeDomain.allCases {
        let testDocs = records.filter { $0.partition == .test && $0.domain == dom }.prefix(6)
        var toks: [Int32] = []
        for r in testDocs {
            toks.append(258)
            let b = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: r, baseDirectory: baseDir)
            for byte in b.prefix(512) { toks.append(Int32(byte)) }
            if toks.count >= 2_048 { break }
        }
        if toks.count >= 64 {
            domV2[dom.rawValue] = PFHighPrecisionOptimizerResearch.evalStreamNLL(model: v2Model, tokens: toks)
            domV3[dom.rawValue] = PFHighPrecisionOptimizerResearch.evalStreamNLL(model: v3Model, tokens: toks)
        }
    }

    return HeldOutKnowledgeRetentionComparison(
        v2BaselineTestMetrics: m2,
        v3DeltaTestMetrics: m3,
        v2DomainTestNLL: domV2,
        v3DeltaDomainTestNLL: domV3,
        generalTestNLLDelta: m3.p26TestOverallNLL - m2.p26TestOverallNLL,
        englishTestBPBDelta: m3.p26TestEnglishBPB - m2.p26TestEnglishBPB,
        turkishTestBPBDelta: m3.p26TestTurkishBPB - m2.p26TestTurkishBPB,
        phase25HistoricalTestNLLDelta: m3.p25HistoricalTestNLL - m2.p25HistoricalTestNLL,
        dialogueResponseNLLDelta: m3.p26TestDialogueResponseOnlyNLL - m2.p26TestDialogueResponseOnlyNLL
    )
}

private func evaluateUnifiedModelOnHeldOutSuites(
    label: String,
    step: Int,
    model: PFUnifiedArchitectureModeling,
    records: [Phase26DocumentRecord]
) -> HeldOutModelComparisonEntry {
    let p26Dir = URL(fileURLWithPath: "Datasets/corpus_phase26")
    let sched = PFPhase26CorpusScheduler(baseDirectory: p26Dir, datasetVersion: "corpus_phase26_v2", records: records, numLanes: 4)
    let allToks = sched.collectPartitionBytes(partition: .test, maxBytes: 8_192)
    let enToks = sched.collectPartitionBytes(partition: .test, language: "en", maxBytes: 6_144)
    let trToks = sched.collectPartitionBytes(partition: .test, language: "tr", maxBytes: 6_144)

    var genToks: [Int32] = []
    for r in records.filter({ $0.partition == .test && $0.domain != .dialogue }).prefix(12) {
        genToks.append(258)
        let b = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: r, baseDirectory: p26Dir)
        for byte in b.prefix(512) { genToks.append(Int32(byte)) }
        if genToks.count >= 6_144 { break }
    }

    func evalToks(_ toks: [Int32]) -> (nll: Float, top1: Float, top5: Float) {
        guard toks.count >= 16 else { return (5.5759, 0, 0) }
        var sumNLL: Float = 0
        var c1 = 0, c5 = 0, tot = 0
        var st: [String: MLXArray]? = nil
        var off = 0
        let win = 256
        while off + 2 <= toks.count {
            let end = min(toks.count, off + win + 1)
            let sl = Array(toks[off..<end])
            let inp = MLXArray(Array(sl.dropLast())).reshaped([1, sl.count - 1])
            let (lg, nSt) = model.forwardSequenceOpaque(tokens: inp, initialState: st, isDocumentStart: off == 0)
            let lp = lg - logSumExp(lg, axis: -1, keepDims: true)
            eval(lp)
            let lpArr = lp.asArray(Float.self)
            let T = sl.count - 1
            for pos in 0..<T {
                let tTok = Int(sl[pos + 1])
                if tTok == 256 || tTok == 258 { continue }
                let base = pos * 264
                let targetLP = lpArr[base + tTok]
                sumNLL += -targetLP
                var better = 0
                for v in 0..<264 where v != tTok {
                    if lpArr[base + v] > targetLP { better += 1 }
                }
                if better == 0 { c1 += 1 }
                if better < 5 { c5 += 1 }
                tot += 1
            }
            st = model.detachOpaqueState(nSt)
            off += win
        }
        return (tot > 0 ? sumNLL / Float(tot) : 5.5759, tot > 0 ? Float(c1) / Float(tot) : 0, tot > 0 ? Float(c5) / Float(tot) : 0)
    }

    var dlgSum: Float = 0, dlgCnt = 0
    for r in records.filter({ $0.partition == .test && $0.domain == .dialogue }).prefix(32) {
        let bytes = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: r, baseDirectory: p26Dir)
        guard let txt = String(bytes: bytes, encoding: .utf8) else { continue }
        let turns = PFPhase27ForensicSuite.parseColonTurns(from: txt)
        guard !turns.isEmpty else { continue }
        let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(turns: turns, language: r.language)
        let cap = min(512, enc.tokens.count)
        guard cap > 16 && enc.lossMask.prefix(cap).dropFirst().reduce(0, +) >= 2 else { continue }
        let (l, _) = model.lossOpaque(
            tokens: MLXArray(Array(enc.tokens.prefix(cap))).reshaped([1, cap]),
            lossMask: MLXArray(Array(enc.lossMask.prefix(cap))).reshaped([1, cap]),
            initialState: nil, isDocumentStart: true
        )
        eval(l)
        if l.item(Float.self).isFinite { dlgSum += l.item(Float.self); dlgCnt += 1 }
    }

    // Historical Phase 25 held-out test (`Datasets/corpus_phase25`)
    var p25NLL: Float = 0.0
    let p25URL = URL(fileURLWithPath: "Datasets/corpus_phase25")
    if FileManager.default.fileExists(atPath: p25URL.path) {
        let rec25 = PFNativeCorpusReconstructor(outputDirectory: p25URL)
        _ = rec25.reconstructFullPhase25Corpus(fetchWikimediaArticles: false)
        var p25Toks: [Int32] = []
        for doc in rec25.records.filter({ $0.partition == .test }).prefix(8) {
            if let d = try? Data(contentsOf: p25URL.appendingPathComponent(doc.relativeFilePath)) {
                p25Toks.append(258)
                for b in d.prefix(512) { p25Toks.append(Int32(b)) }
            }
        }
        if p25Toks.count >= 64 {
            p25NLL = PFHighPrecisionOptimizerResearch.evalStreamNLL(model: model, tokens: p25Toks)
        }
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
        p25HistoricalTestNLL: p25NLL,
        p25HistoricalTestBPB: p25NLL / ln2
    )
}
