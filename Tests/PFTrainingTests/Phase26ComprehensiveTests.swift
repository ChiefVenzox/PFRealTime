import XCTest
import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

final class Phase26ComprehensiveTests: XCTestCase {

    // 1, 2, 3, 4, 5, 6: Corpus acquisition, resumable download handling, license metadata,
    // document deterministic cleaning/integrity, SHA-256 + MinHash deduplication, and zero-leakage guard.
    func testCorpusAcquisitionQualityControlDeduplicationAndZeroLeakage() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("pf_p26_test_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let engine = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: tmpDir, targetUniqueBytes: 250_000, maxStorageBytes: 5_000_000)

        // Deterministic roff/HTML/Gutenberg cleaning preserving math, code, and Turkish UTF-8
        let dirtySample = """
        *** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***
        .TH TEST 1
        \\fBLinear Algebra\\fP and <b>Türkçe Morfoloji</b>: det(M - xI) = 0, ğüşıöçĞÜŞİÖÇ.
        func computeNorm(v: [Float]) -> Float { return v.reduce(0, +) }
        Clear scientific prose explains how cells convert energy across membranes reliably every single day in nature.
        Clear scientific prose explains how cells convert energy across membranes reliably every single day in nature.
        Clear scientific prose explains how cells convert energy across membranes reliably every single day in nature.
        == External links ==
        http://spam.example.com
        *** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***
        """
        let (cleaned, stripped) = PFCorpusQualityController.cleanTextDeterministically(dirtySample)
        XCTAssertGreaterThan(stripped, 3)
        XCTAssertFalse(cleaned.contains("\\fB"))
        XCTAssertFalse(cleaned.contains("<b>"))
        XCTAssertFalse(cleaned.contains("PROJECT GUTENBERG"))
        XCTAssertFalse(cleaned.contains("spam.example.com"))
        XCTAssertTrue(cleaned.contains("ğüşıöçĞÜŞİÖÇ"))
        XCTAssertTrue(cleaned.contains("det(M - xI) = 0"))
        XCTAssertTrue(cleaned.contains("func computeNorm"))

        // Ingest clean EN & TR documents + verify exact & MinHash near-duplicate rejection + license tracking
        let enDoc = """
         Photosynthesis and Cellular Energy Transfer
        Green plants absorb photons through chlorophyll molecules inside specialized chloroplasts, splitting water molecules and converting carbon dioxide into glucose while releasing molecular oxygen into the surrounding atmosphere.
        """
        let trDoc = """
         Matematiksel Analiz ve Sürekli Fonksiyonlar
        Matematikte sürekli bir fonksiyon, tanım kümesindeki küçük değişimlerin değer kümesinde ani sıçramalara yol açmadığı temel bir dönüşüm yapısıdır ve türev ile integral hesabının omurgasını oluşturur.
        """
        let ok1 = engine.ingestCandidate(
            sourceID: "unit_wiki_en", sourceURL: "https://en.wikipedia.org/wiki/Photosynthesis",
            originalID: "en_1", title: "Photosynthesis", expectedLanguage: "en",
            license: "CC-BY-SA-4.0", attribution: "Wikipedia contributors", rawText: enDoc, acquisitionDate: "2026-11-29"
        )
        let okDupExact = engine.ingestCandidate(
            sourceID: "unit_wiki_en", sourceURL: "https://en.wikipedia.org/wiki/Photosynthesis",
            originalID: "en_1_dup", title: "Photosynthesis Copy", expectedLanguage: "en",
            license: "CC-BY-SA-4.0", attribution: "Wikipedia contributors", rawText: enDoc, acquisitionDate: "2026-11-29"
        )
        let ok2 = engine.ingestCandidate(
            sourceID: "unit_wiki_tr", sourceURL: "https://tr.wikipedia.org/wiki/Matematik",
            originalID: "tr_1", title: "Matematiksel Analiz", expectedLanguage: "tr",
            license: "CC-BY-SA-4.0", attribution: "Vikipedi katılımcıları", rawText: trDoc, acquisitionDate: "2026-11-29"
        )
        // Guarded leakage phrase must be rejected
        let leakedDoc = "In linear algebra, matrix eigenvalues satisfy det(a - lambda i) = 0 when the matrix is singular across every basis vector in space and time."
        let okLeaked = engine.ingestCandidate(
            sourceID: "leak_test", sourceURL: "local://leak", originalID: "lk_1", title: "Leak",
            expectedLanguage: "en", license: "CC0-1.0", attribution: "Test", rawText: leakedDoc, acquisitionDate: "2026-11-29"
        )

        XCTAssertTrue(ok1)
        XCTAssertFalse(okDupExact, "Exact SHA-256 duplicate must be rejected")
        XCTAssertTrue(ok2)
        XCTAssertFalse(okLeaked, "Guarded evaluation fingerprint must be blocked from corpus ingestion")
        XCTAssertEqual(engine.records.count, 2)
        XCTAssertEqual(engine.records[0].license, "CC-BY-SA-4.0")

        // Verify indexed O(1) shard byte retrieval matches exact cleaned UTF-8 byte count
        let readBack = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: engine.records[1], baseDirectory: tmpDir)
        XCTAssertEqual(readBack.count, engine.records[1].cleanedByteCount)
        XCTAssertTrue(String(bytes: readBack, encoding: .utf8)?.contains("sürekli bir fonksiyon") ?? false)

        // Resumable file cap check when local file already meets byte cap
        let localPartial = tmpDir.appendingPathComponent("downloads/resumable_test.bin")
        try FileManager.default.createDirectory(at: localPartial.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 0x41, count: 512).write(to: localPartial)
        let resDl = engine.downloadResumableFile(url: URL(string: "https://invalid.local/test.bin")!, destinationURL: localPartial, maxBytes: 512, timeoutSec: 1.0)
        XCTAssertTrue(resDl.success)
        XCTAssertEqual(resDl.bytesOnDisk, 512)

        // Verify zero overlap between Stage C contextual training symbols and held-out 10-task evaluation
        let trainDocsJoined = PFPhase26ContextualReasoningSuite.generateCurriculumTrainingDocs().map { $0.text }.joined(separator: "\n")
        for forbiddenKey in ["OMEGA=velvet", "SIGMA=quartz", "K79=pluto", "LUNA=orbit", "PIN=795", "5 + 3 = 8"] {
            XCTAssertFalse(trainDocsJoined.contains(forbiddenKey), "Disjoint reasoning training docs must never contain held-out test answers")
        }
    }

    // 7, 8, 9, 17: Language classification, balanced anti-oversampling scheduler, dialogue control symbols,
    // and <SYSTEM_CONTEXT> inference/training language conditioning.
    func testLanguageConditioningBalancedSchedulerAndDialogueMasking() throws {
        // Language detection & code-switching diagnostics
        XCTAssertEqual(PFLanguageConditioningEngine.inferPromptLanguage("Merhaba, bugün nasılsın?"), "tr")
        XCTAssertEqual(PFLanguageConditioningEngine.inferPromptLanguage("Explain how humans learn."), "en")
        XCTAssertEqual(PFLanguageConditioningEngine.englishPrefixTokens.first, 263)
        XCTAssertEqual(PFLanguageConditioningEngine.turkishPrefixTokens.first, 263)
        XCTAssertTrue(PFLanguageConditioningEngine.englishPrefixTokens.allSatisfy { $0 >= 0 && $0 < 264 })
        XCTAssertTrue(PFLanguageConditioningEngine.turkishPrefixTokens.allSatisfy { $0 >= 0 && $0 < 264 })

        let pureTR = PFLanguageConditioningEngine.analyzeOutputLanguage(
            text: "Bitkiler güneş ışığı ve su kullanarak besin üretirler ve doğadaki yaşamı desteklerler.",
            expectedLanguage: "tr"
        )
        let mixedCodeSwitch = PFLanguageConditioningEngine.analyzeOutputLanguage(
            text: "Bitkiler için su önemlidir the system and of the kernel in memory daha sonra.",
            expectedLanguage: "tr"
        )
        XCTAssertTrue(pureTR.isConsistent)
        XCTAssertEqual(pureTR.codeSwitchEvents, 0)
        XCTAssertGreaterThan(mixedCodeSwitch.codeSwitchEvents, 0)

        // Build mini Phase 26 corpus with general + dialogue docs and verify response-only loss masking & anti-oversampling
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("pf_p26_sched_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        let acq = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: tmpDir)
        for i in 0..<8 {
            acq.ingestCandidate(
                sourceID: "gen_en", sourceURL: "local://gen/\(i)", originalID: "g_\(i)", title: "General Science Topic \(i)",
                expectedLanguage: "en", domainOverride: .general, license: "CC-BY-SA-4.0", attribution: "Test",
                rawText: "Observation number \(i): Careful scientific experiments measure temperature, pressure, and volume across controlled laboratory intervals to establish reproducible physical laws.",
                acquisitionDate: "2026-11-29"
            )
        }
        acq.ingestCandidate(
            sourceID: "dlg_tr", sourceURL: "local://dlg/1", originalID: "d_1", title: "Dialogue Turkish Seed",
            expectedLanguage: "tr", domainOverride: .dialogue, dialogueOrigin: .naturalHumanCrowdsourced,
            license: "Apache-2.0", attribution: "Test",
            rawText: """
            Kullanıcı: Merhaba, su neden canlılar için bu kadar önemlidir?
            Asistan: Merhaba! Su, hücre içi biyokimyasal tepkimelerin gerçekleştiği temel çözücüdür ve vücut ısısının dengelenmesini sağlar.
            Kullanıcı: Günde ne kadar su tüketilmelidir?
            Asistan: İklim ve fiziksel etkinliğe bağlı olarak yetişkinlerin günde ortalama iki litre su içmesi önerilir.
            """,
            acquisitionDate: "2026-11-29"
        )

        // Force all records to .train for deterministic scheduler batch test
        let trainRecs = acq.records.map { r in
            Phase26DocumentRecord(
                id: r.id, sourceID: r.sourceID, sourceURL: r.sourceURL, originalDocIdentifier: r.originalDocIdentifier,
                acquisitionDate: r.acquisitionDate, title: r.title, language: r.language, domain: r.domain,
                dialogueOrigin: r.dialogueOrigin, license: r.license, attribution: r.attribution,
                partition: .train, rawByteCount: r.rawByteCount, cleanedByteCount: r.cleanedByteCount,
                rawSHA256: r.rawSHA256, cleanedSHA256: r.cleanedSHA256, minHash64: r.minHash64,
                qualityScore: r.qualityScore, shardRelativePath: r.shardRelativePath, byteOffsetInShard: r.byteOffsetInShard
            )
        }
        let mix = Phase26MixtureConfiguration(maxOversamplingMultiplier: 2.0, languagePrefixProbability: 1.0, randomSeed: 42)
        let sched = PFPhase26CorpusScheduler(baseDirectory: tmpDir, records: trainRecs, mixture: mix, numLanes: 2)

        var sawSystemContext = false
        var sawDialogueControl = false
        for _ in 0..<8 {
            let b = sched.nextSupervisedBatch(batchSize: 2, sequenceLength: 96)
            eval(b.tokens, b.lossMask)
            let tVals = b.tokens.asArray(Int32.self)
            let mVals = b.lossMask.asArray(Float.self)
            for (idx, tok) in tVals.enumerated() {
                if tok == 263 {
                    sawSystemContext = true
                    XCTAssertEqual(mVals[idx], 0.0, "<SYSTEM_CONTEXT> token must never receive supervised loss")
                }
                if tok == 261 {
                    sawDialogueControl = true
                    XCTAssertEqual(mVals[idx], 0.0, "<USER_TURN> token must have lossMask == 0")
                }
                if tok == 258 {
                    XCTAssertEqual(mVals[idx], 0.0, "<DOC_RESET> token must have lossMask == 0")
                }
            }
        }
        XCTAssertTrue(sawSystemContext)
        XCTAssertTrue(sawDialogueControl)
    }

    // 10, 11, 12, 13: Metal parallel recurrence equivalence, exact backward VJP, <DOC_RESET>, and numerical extremes.
    func testMetalAssociativeScanAndExactBackwardVJP() {
        let report = PFMetalAssociativeScan.runComprehensiveValidation()
        for c in report.affineScanCases {
            XCTAssertTrue(c.passed, "Failed affine scan equivalence case: \(c.label)")
        }
        XCTAssertTrue(report.allValidationsPassed, "Full PFUnifiedNeuralArchitectureV2_10M Metal scan forward/backward validation must pass")
        XCTAssertLessThan(report.memoryV6FullBlockForwardMaxDiff, 1e-3)
        XCTAssertGreaterThan(report.memoryV6FullBlockGradCosineSim, 0.9995)
    }

    // 14, 15, 16: Dataset-version migration, cold checkpoint recovery, and graceful shutdown controller.
    func testDatasetMigrationColdCheckpointRecoveryAndGracefulShutdown() throws {
        let tmpRoot = FileManager.default.temporaryDirectory.appendingPathComponent("pf_p26_ckpt_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpRoot) }

        let corpusDir = tmpRoot.appendingPathComponent("corpus")
        let acq = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpusDir)
        let distinctDocs: [(lang: String, text: String)] = [
            ("en", "Thermodynamics describes how thermal energy transforms into mechanical work across physical systems while entropy measures microscopic disorder under conservation laws."),
            ("tr", "Güneş sistemindeki gezegenler kütleçekim kuvvetinin etkisi altında eliptik yörüngelerde dolanır ve mevsimsel döngüler eksen eğikliği sonucunda ortaya çıkar."),
            ("en", "Cellular respiration converts glucose and oxygen into adenosine triphosphate inside mitochondria, supplying biochemical energy for muscular contraction and neural signaling."),
            ("tr", "Anadolu coğrafyası tarih boyunca farklı uygarlıkların ticaret yollarını birleştirmiş, tarım, mimari ve yazılı kültürün gelişiminde önemli bir köprü görevi üstlenmiştir.")
        ]
        for (i, item) in distinctDocs.enumerated() {
            acq.ingestCandidate(
                sourceID: "test", sourceURL: "local://t/\(i)", originalID: "t_\(i)", title: "Doc \(i)",
                expectedLanguage: item.lang, domainOverride: .general, license: "CC0-1.0", attribution: "Test",
                rawText: item.text,
                acquisitionDate: "2026-11-29"
            )
        }
        XCTAssertEqual(acq.records.count, 4)
        let allTrain = acq.records.map { r in
            Phase26DocumentRecord(
                id: r.id, sourceID: r.sourceID, sourceURL: r.sourceURL, originalDocIdentifier: r.originalDocIdentifier,
                acquisitionDate: r.acquisitionDate, title: r.title, language: r.language, domain: r.domain,
                dialogueOrigin: r.dialogueOrigin, license: r.license, attribution: r.attribution,
                partition: .train, rawByteCount: r.rawByteCount, cleanedByteCount: r.cleanedByteCount,
                rawSHA256: r.rawSHA256, cleanedSHA256: r.cleanedSHA256, minHash64: r.minHash64,
                qualityScore: r.qualityScore, shardRelativePath: r.shardRelativePath, byteOffsetInShard: r.byteOffsetInShard
            )
        }

        // 1. Test migrating from real Checkpoints/phase25_unified_10m/best_validation if present on workspace
        let p25BestURL = URL(fileURLWithPath: "Checkpoints/phase25_unified_10m/best_validation")
        if FileManager.default.fileExists(atPath: p25BestURL.appendingPathComponent("weights.bin").path) {
            let migModel = PFUnifiedNeuralArchitectureV2_10M()
            let migSched = PFPhase26CorpusScheduler(baseDirectory: corpusDir, datasetVersion: "corpus_phase26_v1", records: allTrain, numLanes: 2)
            let migEng = PFSustainedLearningEngineV4(model: migModel, scheduler: migSched, batchSize: 2, chunkSize: 64)
            let mode = try migEng.migrateOrRestore(from: p25BestURL, preserveOptimizerState: false)
            XCTAssertEqual(mode, .datasetAdaptationWeightsOnly)
            XCTAssertEqual(migEng.sourceDatasetVersion, "corpus_phase25")
            XCTAssertTrue(migEng.recurrentResetOnMigration)
            XCTAssertNil(migEng.recurrentState, "Recurrent state must reset cleanly across incompatible dataset versions")
            XCTAssertGreaterThan(migEng.globalStep, 40_000)
        }

        // 2. Test Same-Dataset Cold Recovery + Full-State Migration + Graceful Shutdown Checkpoint
        func makeCompactV2() -> PFUnifiedNeuralArchitectureV2_10M {
            PFUnifiedNeuralArchitectureV2_10M(
                vocabSize: 264, embeddingDim: 64, stage1Dim: 96, stage2Dim: 128, stage3Dim: 160, ctxBottleneckDim: 32
            )
        }
        MLXRandom.seed(909)
        let m1 = makeCompactV2()
        let sc1 = PFPhase26CorpusScheduler(baseDirectory: corpusDir, datasetVersion: "corpus_phase26_unit_v1", records: allTrain, numLanes: 2)
        let shutdown = PFGracefulShutdownController()
        let ckptDir = tmpRoot.appendingPathComponent("ckpt_v1")
        let eng1 = PFSustainedLearningEngineV4(
            model: m1, scheduler: sc1, batchSize: 2, chunkSize: 64,
            baseLR: 2e-4, minLR: 2e-4, warmupSteps: 0, maxSessionSteps: 2, maxDurationSeconds: 30,
            validationEverySteps: 99, checkpointEverySteps: 99, historicalEverySteps: 99, logEverySteps: 1,
            shutdownController: shutdown
        )
        _ = eng1.runTrainingSession(checkpointRootDir: ckptDir, installSignals: false)
        XCTAssertTrue(FileManager.default.fileExists(atPath: ckptDir.appendingPathComponent("latest/weights.bin").path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: ckptDir.appendingPathComponent("production_telemetry.jsonl").path))

        // Cold restore on same datasetVersion -> must yield exactSameDatasetContinuation!
        let m2 = makeCompactV2()
        let sc2 = PFPhase26CorpusScheduler(baseDirectory: corpusDir, datasetVersion: "corpus_phase26_unit_v1", records: allTrain, numLanes: 2)
        let eng2 = PFSustainedLearningEngineV4(
            model: m2, scheduler: sc2, batchSize: 2, chunkSize: 64,
            maxSessionSteps: 2, maxDurationSeconds: 10, shutdownController: shutdown
        )
        let contMode = try eng2.migrateOrRestore(from: ckptDir.appendingPathComponent("latest"), preserveOptimizerState: true)
        XCTAssertEqual(contMode, .exactSameDatasetContinuation)
        XCTAssertEqual(eng2.globalStep, 2)
        XCTAssertNotNil(eng2.recurrentState)

        // Restore on DIFFERENT datasetVersion -> must reject cursor and return fullStateCompatibleOptimizerMigration!
        let m3 = makeCompactV2()
        let sc3 = PFPhase26CorpusScheduler(baseDirectory: corpusDir, datasetVersion: "corpus_phase26_unit_v2_new", records: allTrain, numLanes: 2)
        let eng3 = PFSustainedLearningEngineV4(model: m3, scheduler: sc3, batchSize: 2, chunkSize: 64)
        let diffDatasetMode = try eng3.migrateOrRestore(from: ckptDir.appendingPathComponent("latest"), preserveOptimizerState: true)
        XCTAssertEqual(diffDatasetMode, .fullStateCompatibleOptimizerMigration)
        XCTAssertNil(eng3.recurrentState)

        // Trigger simulated graceful shutdown and verify graceful_shutdown/ bundle is written
        shutdown.requestShutdown(signal: SIGINT)
        let shutRes = eng2.runTrainingSession(checkpointRootDir: ckptDir, installSignals: false)
        XCTAssertTrue(shutRes.gracefulShutdownTriggered)
        XCTAssertTrue(FileManager.default.fileExists(atPath: ckptDir.appendingPathComponent("graceful_shutdown/metadata.json").path))
    }

    // 18: Incremental byte-by-byte UTF-8 streaming without dropping multi-byte Turkish characters.
    func testIncrementalUTF8StreamingTurkishCharacters() {
        let original = "Türkiye'nin başkenti Ankara'dır; çağdaş bilim ve öğrenme ışığında ğüşıöçĞÜŞİÖÇ!"
        let decoder = StreamingByteDecoder()
        var reconstructed = ""
        for b in original.utf8 {
            if let str = decoder.feed(b) {
                reconstructed += str
            }
        }
        reconstructed += decoder.flush()
        XCTAssertEqual(reconstructed, original)
        XCTAssertFalse(reconstructed.contains("\u{FFFD}"))
    }
}
