import Foundation
import MLX
import PFCore
import PFNeural

/// Utilities for gradient processing, clipping, and parameter update verification.
public struct GradientEngine: Sendable {
    public init() {}

    /// Returns a scalar boolean GPU mask that is `true` iff `value` is finite (not NaN and not ±Inf).
    /// Executes 100% on GPU with zero host synchronization.
    public static func isFiniteScalar(_ value: MLXArray) -> MLXArray {
        return abs(value) .< MLXArray(Float.infinity)
    }

    /// Returns a scalar boolean GPU mask that is `true` iff both `loss` and `globalNorm` are finite.
    /// Executes 100% on GPU with zero host synchronization.
    public static func finiteMask(loss: MLXArray, globalNorm: MLXArray) -> MLXArray {
        let lossFinite = isFiniteScalar(loss)
        let normFinite = isFiniteScalar(globalNorm)
        return MLX.where(lossFinite, normFinite, MLXArray(false))
    }

    /// 100% GPU-resident global L2 norm across all gradient tensors (zero host syncs).
    public static func computeGlobalNormGPU(_ gradients: [String: MLXArray]) -> MLXArray {
        var sumSqList: [MLXArray] = []
        sumSqList.reserveCapacity(gradients.count)
        for (_, grad) in gradients {
            sumSqList.append((grad * grad).sum())
        }
        guard !sumSqList.isEmpty else {
            return MLXArray(Float(0.0))
        }
        let totalSq = sumSqList.dropFirst().reduce(sumSqList[0]) { $0 + $1 }
        return sqrt(totalSq)
    }

    /// Computes the global L2 norm across all gradient tensors using a single batched GPU reduction.
    public static func computeGlobalNorm(_ gradients: [String: MLXArray]) -> Float {
        guard !gradients.isEmpty else { return 0.0 }
        let globalNorm = computeGlobalNormGPU(gradients)
        eval(globalNorm)
        return globalNorm.item(Float.self)
    }

    /// Computes individual L2 norms per parameter tensor using a single batched GPU eval.
    public static func computePerLayerNorms(_ gradients: [String: MLXArray]) -> [String: Float] {
        guard !gradients.isEmpty else { return [:] }
        var normTensors: [String: MLXArray] = [:]
        normTensors.reserveCapacity(gradients.count)
        for (name, grad) in gradients {
            normTensors[name] = sqrt((grad * grad).sum())
        }
        eval(Array(normTensors.values))
        var norms: [String: Float] = [:]
        norms.reserveCapacity(normTensors.count)
        for (name, normTensor) in normTensors {
            norms[name] = normTensor.item(Float.self)
        }
        return norms
    }

    /// Clips gradients such that the global L2 norm does not exceed `maxNorm`,
    /// replacing non-finite gradients with zeros on GPU without host synchronization.
    public static func clipGradients(
        _ gradients: [String: MLXArray],
        maxNorm: Float
    ) -> [String: MLXArray] {
        guard maxNorm > 0 else { return gradients }
        let (clipped, _) = clipGradientsGPU(gradients, maxNorm: maxNorm, finiteGuard: true)
        return clipped
    }

    /// 100% GPU-resident global norm computation and gradient clipping.
    /// Eliminates per-step `.item(Float.self)` host-GPU pipeline synchronization stalls.
    /// When `finiteGuard` is `true`, non-finite gradient norms select zeroed gradients on GPU via `MLX.where`.
    public static func clipGradientsGPU(
        _ gradients: [String: MLXArray],
        maxNorm: Float,
        finiteGuard: Bool = false
    ) -> (clipped: [String: MLXArray], globalNormTensor: MLXArray) {
        let globalNorm = computeGlobalNormGPU(gradients)
        guard !gradients.isEmpty else {
            return (gradients, globalNorm)
        }

        if maxNorm <= 0 {
            guard finiteGuard else {
                return (gradients, globalNorm)
            }
            let normFinite = isFiniteScalar(globalNorm)
            var guarded: [String: MLXArray] = [:]
            guarded.reserveCapacity(gradients.count)
            for (k, g) in gradients {
                guarded[k] = MLX.where(normFinite, g, MLXArray.zeros(g.shape))
            }
            return (guarded, globalNorm)
        }

        let clipScale = minimum(MLXArray(Float(1.0)), MLXArray(maxNorm) / (globalNorm + MLXArray(Float(1e-8))))
        let normFinite = finiteGuard ? isFiniteScalar(globalNorm) : nil
        var clipped: [String: MLXArray] = [:]
        clipped.reserveCapacity(gradients.count)
        for (k, g) in gradients {
            let scaled = g * clipScale
            if let finite = normFinite {
                clipped[k] = MLX.where(finite, scaled, MLXArray.zeros(g.shape))
            } else {
                clipped[k] = scaled
            }
        }
        return (clipped, globalNorm)
    }

    /// 100% GPU-resident L2 norm of the parameter delta between `oldParams` and `newParams` (zero host syncs).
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

    /// Computes the L2 norm of the difference between new and old parameters using a single batched GPU reduction.
    public static func computeUpdateNorm(
        oldParams: [String: MLXArray],
        newParams: [String: MLXArray]
    ) -> Float {
        guard !oldParams.isEmpty else { return 0.0 }
        let updateNorm = computeUpdateNormGPU(oldParams: oldParams, newParams: newParams)
        eval(updateNorm)
        return updateNorm.item(Float.self)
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
