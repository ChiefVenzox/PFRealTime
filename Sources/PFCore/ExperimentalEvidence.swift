import Foundation
import CryptoKit

/// Structured experimental evidence record ensuring scientific reproducibility and integrity.
/// Reports must import actual machine-generated experimental records instead of manually constructing model outputs.
public struct ExperimentalEvidenceRecord: Codable, Sendable {
    public let recordID: String
    public let timestamp: String
    public let phase: String
    public let architectureID: String
    public let verifiedParameterCount: Int
    public let checkpointFingerprint: String
    public let datasetFingerprint: String
    public let randomSeed: UInt64
    
    // Hyperparameters and Configuration
    public let batchSize: Int
    public let sequenceLength: Int
    public let learningRate: Float
    public let optimizerType: String
    
    // Training Exposure Metrics
    public let uniqueCorpusBytes: Int
    public let processedInputBytes: Int
    public let supervisedTargetBytes: Int
    public let totalOptimizerSteps: Int
    public let completedEpochs: Double
    
    // Training & Validation Results
    public let initialLoss: Float
    public let finalLoss: Float
    public let validationLoss: Float
    public let validationBPC: Float
    public let top1ByteAccuracy: Float
    
    // Hardware & Performance Telemetry
    public let hardwarePlatform: String
    public let peakMLXMemoryBytes: Int64
    public let physicalProcessMemoryBytes: Int64
    public let swapUsedBytes: Int64
    public let throughputBytesPerSec: Double
    public let totalDurationSeconds: Double
    
    // Raw Output Generations (if applicable)
    public let generationSamples: [GenerationEvidenceSample]
    
    // Integrity & Validation Flags
    public let isReferenceAnswerLeakageDetected: Bool
    public let isHardcodedOutputDetected: Bool
    public let isExecutionSuccessful: Bool
    public let statusMessage: String

    public init(
        recordID: String = UUID().uuidString,
        timestamp: String = ISO8601DateFormatter().string(from: Date()),
        phase: String = "Phase-16",
        architectureID: String,
        verifiedParameterCount: Int,
        checkpointFingerprint: String,
        datasetFingerprint: String,
        randomSeed: UInt64,
        batchSize: Int,
        sequenceLength: Int,
        learningRate: Float,
        optimizerType: String,
        uniqueCorpusBytes: Int,
        processedInputBytes: Int,
        supervisedTargetBytes: Int,
        totalOptimizerSteps: Int,
        completedEpochs: Double,
        initialLoss: Float,
        finalLoss: Float,
        validationLoss: Float,
        validationBPC: Float,
        top1ByteAccuracy: Float,
        hardwarePlatform: String = "Apple Silicon M5 (24 GiB Unified Memory)",
        peakMLXMemoryBytes: Int64,
        physicalProcessMemoryBytes: Int64,
        swapUsedBytes: Int64,
        throughputBytesPerSec: Double,
        totalDurationSeconds: Double,
        generationSamples: [GenerationEvidenceSample] = [],
        isReferenceAnswerLeakageDetected: Bool = false,
        isHardcodedOutputDetected: Bool = false,
        isExecutionSuccessful: Bool = true,
        statusMessage: String = "SUCCESS"
    ) {
        self.recordID = recordID
        self.timestamp = timestamp
        self.phase = phase
        self.architectureID = architectureID
        self.verifiedParameterCount = verifiedParameterCount
        self.checkpointFingerprint = checkpointFingerprint
        self.datasetFingerprint = datasetFingerprint
        self.randomSeed = randomSeed
        self.batchSize = batchSize
        self.sequenceLength = sequenceLength
        self.learningRate = learningRate
        self.optimizerType = optimizerType
        self.uniqueCorpusBytes = uniqueCorpusBytes
        self.processedInputBytes = processedInputBytes
        self.supervisedTargetBytes = supervisedTargetBytes
        self.totalOptimizerSteps = totalOptimizerSteps
        self.completedEpochs = completedEpochs
        self.initialLoss = initialLoss
        self.finalLoss = finalLoss
        self.validationLoss = validationLoss
        self.validationBPC = validationBPC
        self.top1ByteAccuracy = top1ByteAccuracy
        self.hardwarePlatform = hardwarePlatform
        self.peakMLXMemoryBytes = peakMLXMemoryBytes
        self.physicalProcessMemoryBytes = physicalProcessMemoryBytes
        self.swapUsedBytes = swapUsedBytes
        self.throughputBytesPerSec = throughputBytesPerSec
        self.totalDurationSeconds = totalDurationSeconds
        self.generationSamples = generationSamples
        self.isReferenceAnswerLeakageDetected = isReferenceAnswerLeakageDetected
        self.isHardcodedOutputDetected = isHardcodedOutputDetected
        self.isExecutionSuccessful = isExecutionSuccessful
        self.statusMessage = statusMessage
    }
}

/// Individual generation sample recorded with byte-level precision.
public struct GenerationEvidenceSample: Codable, Sendable {
    public let sampleID: String
    public let promptText: String
    public let promptBytes: [UInt8]
    public let generatedBytes: [UInt8]
    public let decodedText: String
    public let samplingStrategy: String
    public let temperature: Float
    public let topK: Int
    public let topP: Float
    public let meanLogitEntropy: Float
    public let meanSelectedProbability: Float
    public let latencyMs: Double
    public let isAuthenticGeneration: Bool
    public let notes: String

    public init(
        sampleID: String,
        promptText: String,
        promptBytes: [UInt8],
        generatedBytes: [UInt8],
        decodedText: String,
        samplingStrategy: String,
        temperature: Float = 0.7,
        topK: Int = 40,
        topP: Float = 0.9,
        meanLogitEntropy: Float,
        meanSelectedProbability: Float,
        latencyMs: Double,
        isAuthenticGeneration: Bool = true,
        notes: String = ""
    ) {
        self.sampleID = sampleID
        self.promptText = promptText
        self.promptBytes = promptBytes
        self.generatedBytes = generatedBytes
        self.decodedText = decodedText
        self.samplingStrategy = samplingStrategy
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.meanLogitEntropy = meanLogitEntropy
        self.meanSelectedProbability = meanSelectedProbability
        self.latencyMs = latencyMs
        self.isAuthenticGeneration = isAuthenticGeneration
        self.notes = notes
    }
}

/// Central evidence manager enforcing scientific integrity across experiments.
public final class EvidenceLogger: @unchecked Sendable {
    public static let shared = EvidenceLogger()
    private let outputDirectory: URL
    private let lock = NSLock()

    public init(outputDirectory: URL = URL(fileURLWithPath: "Evidence/phase16")) {
        self.outputDirectory = outputDirectory
        try? FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
    }

    /// Compute SHA-256 fingerprint for data or file path.
    public static func computeFingerprint(data: Data) -> String {
        let hash = SHA256.hash(data: data)
        return hash.compactMap { String(format: "%02x", $0) }.joined()
    }

    public static func computeFingerprint(filePath: String) -> String {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: filePath)) else {
            return "FILE_NOT_FOUND"
        }
        return computeFingerprint(data: data)
    }

    /// Record experiment atomically to JSON and JSONL.
    public func recordExperiment(_ record: ExperimentalEvidenceRecord) {
        lock.lock()
        defer { lock.unlock() }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]

        if let data = try? encoder.encode(record) {
            let jsonPath = outputDirectory.appendingPathComponent("\(record.recordID).json")
            try? data.write(to: jsonPath, options: .atomic)
        }

        let jsonlEncoder = JSONEncoder()
        if let lineData = try? jsonlEncoder.encode(record),
           let lineStr = String(data: lineData, encoding: .utf8) {
            let jsonlPath = outputDirectory.appendingPathComponent("experiments_evidence.jsonl")
            if FileManager.default.fileExists(atPath: jsonlPath.path) {
                if let fileHandle = try? FileHandle(forWritingTo: jsonlPath) {
                    fileHandle.seekToEndOfFile()
                    if let dataToWrite = (lineStr + "\n").data(using: .utf8) {
                        fileHandle.write(dataToWrite)
                    }
                    try? fileHandle.close()
                }
            } else {
                try? (lineStr + "\n").write(to: jsonlPath, atomically: true, encoding: .utf8)
            }
        }
    }

    /// Audit Phase 14 historical claim invalidation.
    public static func checkPhase14InvalidationStatus() -> (isInvalidated: Bool, rationale: String) {
        return (
            isInvalidated: true,
            rationale: "Phase 14 samples EN-10 through EN-20 were identified as accidental duplicates of the reference prompt benchmark table rather than genuine model generation. These claims are formally invalidated per Phase 16 Scientific Integrity protocol."
        )
    }
}
