import Foundation
import MLX
import PFCore

/// Numerically stable Cross-Entropy loss for next-byte prediction.
public struct CrossEntropyLoss: Sendable {
    public init() {}

    /// Computes cross-entropy loss between logits [Batch, SequenceLength, VocabSize]
    /// and target token IDs [Batch, SequenceLength].
    /// - Parameters:
    ///   - logits: Model unnormalized output logits of shape [B, T, V]
    ///   - targets: True target token IDs of shape [B, T] (integer)
    /// - Returns: Scalar loss tensor
    public func callAsFunction(logits: MLXArray, targets: MLXArray) -> MLXArray {
        // Numerically stable Log-Softmax: log(softmax(x)) = x - logSumExp(x, axis: -1)
        let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true) // [B, T, V]

        // Extract log probability corresponding to true targets
        // targets must be expanded along last dim: [B, T, 1]
        let targetsExpanded = expandedDimensions(targets, axis: -1)
        let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1) // [B, T]

        // Negative log-likelihood mean
        let loss = -mean(targetLogProbs)
        return loss
    }
}
