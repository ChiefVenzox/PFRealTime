import Foundation
import MLX

/// Utilities for gradient processing, clipping, and parameter update verification.
public struct GradientEngine: Sendable {
    public init() {}

    /// Computes the global L2 norm across all gradient tensors.
    public static func computeGlobalNorm(_ gradients: [String: MLXArray]) -> Float {
        var totalNormSq: Float = 0.0
        for (_, grad) in gradients {
            let norm = sum(grad * grad).item(Float.self)
            totalNormSq += norm
        }
        return sqrt(totalNormSq)
    }

    /// Computes individual L2 norms per parameter tensor to verify gradient propagation across every layer.
    public static func computePerLayerNorms(_ gradients: [String: MLXArray]) -> [String: Float] {
        var norms = [String: Float]()
        for (name, grad) in gradients {
            let normSq = sum(grad * grad).item(Float.self)
            norms[name] = sqrt(normSq)
        }
        return norms
    }

    /// Clips gradients in-place or returns scaled dictionary such that the global L2 norm
    /// does not exceed maxNorm.
    public static func clipGradients(
        _ gradients: [String: MLXArray],
        maxNorm: Float
    ) -> [String: MLXArray] {
        guard maxNorm > 0 else { return gradients }

        let globalNorm = computeGlobalNorm(gradients)
        if globalNorm > maxNorm && globalNorm > 0 {
            let scale = MLXArray(maxNorm / globalNorm)
            var clipped = [String: MLXArray]()
            for (k, grad) in gradients {
                clipped[k] = grad * scale
            }
            return clipped
        }
        return gradients
    }

    /// Computes the L2 norm of the difference between new and old parameters to verify updates.
    public static func computeUpdateNorm(
        oldParams: [String: MLXArray],
        newParams: [String: MLXArray]
    ) -> Float {
        var totalDiffSq: Float = 0.0
        for (k, oldTensor) in oldParams {
            if let newTensor = newParams[k] {
                let diff = newTensor - oldTensor
                let normSq = sum(diff * diff).item(Float.self)
                totalDiffSq += normSq
            }
        }
        return sqrt(totalDiffSq)
    }
}
