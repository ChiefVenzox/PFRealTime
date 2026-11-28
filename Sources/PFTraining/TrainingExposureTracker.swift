import Foundation

/// Explicit tracking of physical training exposure to ensure scientific rigor in byte accounting.
/// Guarantees that corpus size is never confused with actual processed input/target tokens.
public struct TrainingExposureTracker: Codable, Sendable {
    /// Number of unique bytes in the underlying training corpus.
    public var uniqueCorpusBytes: Int
    /// Total count of actual input bytes fed into the model forward passes.
    public var processedInputBytes: Int
    /// Total count of actual target bytes evaluated in the loss function (supervised).
    public var supervisedTargetBytes: Int
    /// Number of padding bytes passed into sequences (if any).
    public var paddingBytes: Int
    /// Number of special control symbols / boundaries processed.
    public var controlSymbolBytes: Int
    /// Total number of optimizer weight updates applied.
    public var optimizerUpdates: Int
    /// Total number of gradient accumulation micro-steps performed.
    public var gradientAccumulationSteps: Int
    /// Number of completed epochs (or fractional epochs: processedInputBytes / uniqueCorpusBytes).
    public var completedEpochs: Double
    /// Cumulative training exposure across all resumed checkpoints.
    public var totalTrainingExposureBytes: Int
    /// Total wall-clock time spent in training computation (in seconds).
    public var wallClockSeconds: Double

    public init(
        uniqueCorpusBytes: Int = 0,
        processedInputBytes: Int = 0,
        supervisedTargetBytes: Int = 0,
        paddingBytes: Int = 0,
        controlSymbolBytes: Int = 0,
        optimizerUpdates: Int = 0,
        gradientAccumulationSteps: Int = 0,
        completedEpochs: Double = 0.0,
        totalTrainingExposureBytes: Int = 0,
        wallClockSeconds: Double = 0.0
    ) {
        self.uniqueCorpusBytes = uniqueCorpusBytes
        self.processedInputBytes = processedInputBytes
        self.supervisedTargetBytes = supervisedTargetBytes
        self.paddingBytes = paddingBytes
        self.controlSymbolBytes = controlSymbolBytes
        self.optimizerUpdates = optimizerUpdates
        self.gradientAccumulationSteps = gradientAccumulationSteps
        self.completedEpochs = completedEpochs
        self.totalTrainingExposureBytes = totalTrainingExposureBytes
        self.wallClockSeconds = wallClockSeconds
    }

    /// Records a single training step.
    public mutating func recordStep(
        inputBytes: Int,
        targetBytes: Int,
        padding: Int = 0,
        controlSymbols: Int = 0,
        isOptimizerUpdate: Bool = true,
        durationSeconds: Double = 0.0
    ) {
        self.processedInputBytes += inputBytes
        self.supervisedTargetBytes += targetBytes
        self.paddingBytes += padding
        self.controlSymbolBytes += controlSymbols
        self.gradientAccumulationSteps += 1
        if isOptimizerUpdate {
            self.optimizerUpdates += 1
        }
        self.totalTrainingExposureBytes += inputBytes
        self.wallClockSeconds += durationSeconds

        if uniqueCorpusBytes > 0 {
            self.completedEpochs = Double(self.processedInputBytes) / Double(self.uniqueCorpusBytes)
        }
    }

    /// Generates a structured multi-line report of actual training exposure.
    public func formattedReport() -> String {
        let avgThroughput = wallClockSeconds > 0 ? Double(processedInputBytes) / wallClockSeconds : 0.0
        return """
        --- Training Exposure Audit ---
        • Unique Corpus Bytes:           \(uniqueCorpusBytes) bytes (\(String(format: "%.2f", Double(uniqueCorpusBytes) / 1024.0)) KB)
        • Actual Processed Input Bytes:  \(processedInputBytes) bytes (\(String(format: "%.2f", Double(processedInputBytes) / 1024.0)) KB)
        • Actual Supervised Target Bytes:\(supervisedTargetBytes) bytes (\(String(format: "%.2f", Double(supervisedTargetBytes) / 1024.0)) KB)
        • Padding Bytes:                 \(paddingBytes) bytes
        • Control Symbols:               \(controlSymbolBytes) symbols
        • Optimizer Updates:             \(optimizerUpdates) steps
        • Gradient Accumulation Steps:   \(gradientAccumulationSteps) steps
        • Completed Epochs:              \(String(format: "%.3f", completedEpochs)) epochs
        • Cumulative Training Exposure:  \(totalTrainingExposureBytes) bytes (\(String(format: "%.2f", Double(totalTrainingExposureBytes) / 1024.0)) KB)
        • Total Active Training Time:    \(String(format: "%.2f", wallClockSeconds)) s
        • End-to-End Effective TP:       \(String(format: "%.1f", avgThroughput)) B/s
        -------------------------------
        """
    }
}
