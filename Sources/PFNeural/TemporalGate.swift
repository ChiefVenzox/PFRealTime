import Foundation
import MLX
import MLXRandom
import PFCore

/// Trainable bounded temporal gate implementing time-dependent state decay.
///
/// Formulation:
///   delta = currentTimestamp - previousTimestamp
///   tau   = log(1.0 + delta / timeScale)
///   alpha = exp(-softplus(lambda) * tau)
///   decayedState = previousState * alpha
public final class TemporalGate: @unchecked Sendable {
    public let hiddenDim: Int
    public let config: TemporalConfiguration

    /// Trainable decay parameter lambda [hiddenDim]
    public var lambda: MLXArray

    public init(hiddenDim: Int, config: TemporalConfiguration = TemporalConfiguration()) {
        self.hiddenDim = hiddenDim
        self.config = config

        // Initialize lambda with constant value (e.g. -2.0)
        // softplus(-2.0) = log(1 + exp(-2)) ≈ 0.126, producing gentle decay initially.
        self.lambda = MLXArray([Float](repeating: config.initialLambda, count: hiddenDim))
    }

    /// Parameter mapping for optimization.
    public var parameters: [String: MLXArray] {
        get {
            config.enabled ? ["lambda": lambda] : [:]
        }
        set {
            if config.enabled, let l = newValue["lambda"] {
                lambda = l
            }
        }
    }

    /// Computes normalized delta time tau from raw microsecond delta:
    ///   tau = log(1.0 + delta / timeScale)
    public func normalizeDeltaTime(_ deltaMicroseconds: Float) -> Float {
        guard config.enabled && deltaMicroseconds > 0 else { return 0.0 }
        let scaled = deltaMicroseconds / config.timeScaleMicroseconds
        return log(1.0 + scaled)
    }

    /// Computes normalized delta time tensor from raw timestamps tensor [Batch, SequenceLength].
    public func normalizeTimestamps(_ timestamps: MLXArray) -> MLXArray {
        guard config.enabled else {
            return MLXArray.zeros(timestamps.shape)
        }

        let B = timestamps.dim(0)
        let T = timestamps.dim(1)
        if T <= 1 {
            return MLXArray.zeros([B, T, 1])
        }

        // Shift timestamps to compute deltas: delta[t] = t[t] - t[t-1]
        let current = timestamps[0..., 1...]
        let prev = timestamps[0..., 0..<(T - 1)]
        let deltas = maximum(current - prev, MLXArray(Float(0.0)))

        let timeScale = MLXArray(config.timeScaleMicroseconds)
        let scaled = deltas / timeScale
        let tau = log(MLXArray(Float(1.0)) + scaled)

        // Pad first time-step with zero delta: [B, 1]
        let zeroFirst = MLXArray.zeros([B, 1])
        let fullTau = concatenated([zeroFirst, tau], axis: 1)
        return expandedDimensions(fullTau, axis: -1) // [B, T, 1]
    }

    /// Applies temporal decay to a state tensor S(t-1) of shape [Batch, hiddenDim].
    /// - Parameters:
    ///   - state: Hidden state of shape [Batch, hiddenDim]
    ///   - normalizedDelta: Scaled elapsed time tau (Float or MLXArray [Batch, 1])
    /// - Returns: Decayed state of shape [Batch, hiddenDim]
    public func decay(state: MLXArray, normalizedDelta: MLXArray?) -> MLXArray {
        guard config.enabled, let tau = normalizedDelta else {
            return state
        }

        // rate = softplus(lambda) = log(1 + exp(lambda)) >= 0
        let rate = log(MLXArray(Float(1.0)) + exp(lambda)) // [hiddenDim]
        // decayFactor = exp(-rate * tau) in (0, 1]
        let decayFactor = exp(-(rate * tau))
        return state * decayFactor
    }
}
