import XCTest
import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

final class GenerationIntegrityTests: XCTestCase {
    func testPhase14ClaimsInvalidationStatus() {
        let (isInvalidated, rationale) = EvidenceLogger.checkPhase14InvalidationStatus()
        XCTAssertTrue(isInvalidated, "Phase 14 EN-10..EN-20 claims must be formally invalidated.")
        XCTAssertTrue(rationale.contains("Phase 14 samples EN-10 through EN-20 were identified as accidental duplicates"))
    }

    func testStructuredEvidenceSerialization() {
        let record = ExperimentalEvidenceRecord(
            architectureID: PFRTConfigID.pfrt1M_parallel_wide.rawValue,
            verifiedParameterCount: 1_034_248,
            checkpointFingerprint: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            datasetFingerprint: "d41d8cd98f00b204e9800998ecf8427e",
            randomSeed: 42,
            batchSize: 1,
            sequenceLength: 64,
            learningRate: 1e-3,
            optimizerType: "PFMemoryOptimizer-8Bit",
            uniqueCorpusBytes: 1048576,
            processedInputBytes: 128000,
            supervisedTargetBytes: 128000,
            totalOptimizerSteps: 100,
            completedEpochs: 0.12,
            initialLoss: 5.56,
            finalLoss: 3.42,
            validationLoss: 3.85,
            validationBPC: 5.55,
            top1ByteAccuracy: 0.355,
            peakMLXMemoryBytes: 250_000_000,
            physicalProcessMemoryBytes: 450_000_000,
            swapUsedBytes: 0,
            throughputBytesPerSec: 12500.0,
            totalDurationSeconds: 10.24,
            generationSamples: [
                GenerationEvidenceSample(
                    sampleID: "GEN-TR-01",
                    promptText: "Yapay zeka",
                    promptBytes: Array("Yapay zeka".utf8),
                    generatedBytes: Array(" araştırmaları devam ediyor.".utf8),
                    decodedText: "Yapay zeka araştırmaları devam ediyor.",
                    samplingStrategy: "temperature-0.7",
                    meanLogitEntropy: 2.15,
                    meanSelectedProbability: 0.68,
                    latencyMs: 14.5,
                    isAuthenticGeneration: true
                )
            ]
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        guard let data = try? encoder.encode(record) else {
            XCTFail("Failed to encode ExperimentalEvidenceRecord")
            return
        }

        guard let decoded = try? JSONDecoder().decode(ExperimentalEvidenceRecord.self, from: data) else {
            XCTFail("Failed to decode ExperimentalEvidenceRecord")
            return
        }

        XCTAssertEqual(decoded.architectureID, PFRTConfigID.pfrt1M_parallel_wide.rawValue)
        XCTAssertEqual(decoded.verifiedParameterCount, 1_034_248)
        XCTAssertEqual(decoded.generationSamples.count, 1)
        XCTAssertEqual(decoded.generationSamples[0].sampleID, "GEN-TR-01")
    }

    func testHardcodedResponseDetection() {
        let model = PFParallelState(vocabSize: 264, embeddingDim: 64, stateDim: 96)
        let promptA = Array("Merhabalar".utf8)
        let promptB = Array("Kuantum".utf8)

        let inA = MLXArray(promptA.map { Int32($0) }).reshaped([1, promptA.count])
        let inB = MLXArray(promptB.map { Int32($0) }).reshaped([1, promptB.count])

        let (outA, _) = model.forwardParallelScan(tokens: inA)
        let (outB, _) = model.forwardParallelScan(tokens: inB)

        eval(outA, outB)
        let lastA = outA[0..., -1, 0...].asArray(Float.self)
        let lastB = outB[0..., -1, 0...].asArray(Float.self)

        // Ensure neural logits are dynamic functions of input tokens rather than fixed hardcoded constants
        XCTAssertNotEqual(lastA, lastB, "Model logits must depend causally on inputs, not hardcoded constants.")
    }
}
