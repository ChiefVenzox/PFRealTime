import Foundation
import MLX
import PFCore
import PFNeural

/// Utilities for gradient processing, clipping, and parameter update verification.
public struct GradientEngine: Sendable {
    public init() {}

    /// Computes the global L2 norm across all gradient tensors.
    public static func computeGlobalNorm(_ gradients: [String: MLXArray]) -> Float {
        guard !gradients.isEmpty else { return 0.0 }
        var sumSqList: [MLXArray] = []
        sumSqList.reserveCapacity(gradients.count)
        for (_, grad) in gradients {
            sumSqList.append((grad * grad).sum())
        }
        let totalNormSq = sumSqList.dropFirst().reduce(sumSqList[0]) { $0 + $1 }
        return sqrt(totalNormSq).item(Float.self)
    }

    /// Computes individual L2 norms per parameter tensor to verify gradient propagation across every layer.
    public static func computePerLayerNorms(_ gradients: [String: MLXArray]) -> [String: Float] {
        guard !gradients.isEmpty else { return [:] }
        var names: [String] = []
        names.reserveCapacity(gradients.count)
        var normTensors: [MLXArray] = []
        normTensors.reserveCapacity(gradients.count)
        for (name, grad) in gradients {
            names.append(name)
            normTensors.append(sqrt((grad * grad).sum()))
        }
        let stackedNorms = stacked(normTensors, axis: 0)
        eval(stackedNorms)
        let values = stackedNorms.asArray(Float.self)
        var norms = [String: Float](minimumCapacity: names.count)
        for (i, name) in names.enumerated() {
            norms[name] = values[i]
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
        return clipGradientsGPU(gradients, maxNorm: maxNorm).clipped
    }

    /// 100% GPU-resident global norm computation and gradient clipping.
    /// Eliminates per-step `.item(Float.self)` host-GPU pipeline synchronization stalls.
    public static func clipGradientsGPU(
        _ gradients: [String: MLXArray],
        maxNorm: Float
    ) -> (clipped: [String: MLXArray], globalNormTensor: MLXArray) {
        var sumSqList: [MLXArray] = []
        sumSqList.reserveCapacity(gradients.count)
        for (_, g) in gradients {
            sumSqList.append((g * g).sum())
        }
        guard !sumSqList.isEmpty else {
            return (gradients, MLXArray(Float(0.0)))
        }
        let totalSq = sumSqList.dropFirst().reduce(sumSqList[0]) { $0 + $1 }
        let globalNorm = sqrt(totalSq)
        guard maxNorm > 0 else {
            return (gradients, globalNorm)
        }
        let finiteNorm = isFinite(globalNorm)
        let clipScale = minimum(MLXArray(Float(1.0)), MLXArray(maxNorm) / (globalNorm + MLXArray(Float(1e-8))))
        var clipped: [String: MLXArray] = [:]
        clipped.reserveCapacity(gradients.count)
        for (k, g) in gradients {
            clipped[k] = MLX.where(finiteNorm, g * clipScale, MLXArray.zeros(g.shape))
        }
        return (clipped, globalNorm)
    }

    /// Computes the L2 norm of the difference between new and old parameters on the GPU
    /// without forcing a host synchronization barrier.
    public static func computeUpdateNormGPU(
        oldParams: [String: MLXArray],
        newParams: [String: MLXArray]
    ) -> MLXArray {
        var diffSqList: [MLXArray] = []
        diffSqList.reserveCapacity(oldParams.count)
        for (k, oldTensor) in oldParams {
            if let newTensor = newParams[k] {
                let diff = newTensor - oldTensor
                diffSqList.append((diff * diff).sum())
            }
        }
        guard !diffSqList.isEmpty else {
            return MLXArray(Float(0.0))
        }
        let totalDiffSq = diffSqList.dropFirst().reduce(diffSqList[0]) { $0 + $1 }
        return sqrt(totalDiffSq)
    }

    /// Computes the L2 norm of the difference between new and old parameters to verify updates.
    public static func computeUpdateNorm(
        oldParams: [String: MLXArray],
        newParams: [String: MLXArray]
    ) -> Float {
        return computeUpdateNormGPU(oldParams: oldParams, newParams: newParams).item(Float.self)
    }

    /// Directly measures the gradient of the loss at step k with respect to the initial recurrent state S_0:
    /// || dL_k / dS_0 ||, measuring the exact Jacobian chain product through the recurrent transitions.
    public static func measureDirectStateGradient(
        model: PFRealTimeModel,
        truncationLength: Int,
        tokens: [Int]
    ) -> Float {
        var seq = tokens
        while seq.count < (truncationLength + 1) {
            seq.append(contentsOf: tokens)
        }
        let inputSlice = Array(seq[0..<truncationLength].map { Int32($0) })
        let targetSlice = Array(seq[1..<(truncationLength + 1)].map { Int32($0) })

        let inputTokens = MLXArray(inputSlice).reshaped([1, truncationLength])
        let targetId = Int(targetSlice[truncationLength - 1])

        let gradFunc = grad { (s0Tensor: MLXArray) -> MLXArray in
            let s0 = NeuralState(state: s0Tensor)
            let (logits, _) = model.forwardSequence(tokens: inputTokens, timestamps: nil, initialState: s0)
            let lastLogits = logits[0..., truncationLength - 1, 0...]
            let logProbs = lastLogits - logSumExp(lastLogits, axis: -1, keepDims: true)
            let loss = -logProbs[0, targetId]
            return loss
        }

        let s0Init = model.createInitialState(batchSize: 1).state
        let dLoss_dS0 = gradFunc(s0Init)
        eval(dLoss_dS0)
        let normSq = sum(dLoss_dS0 * dLoss_dS0).item(Float.self)
        return sqrt(normSq)
    }
}
