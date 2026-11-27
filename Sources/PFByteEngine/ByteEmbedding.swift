import Foundation
import MLX
import MLXRandom
import PFCore

/// Trainable byte embedding layer that maps discrete token IDs to dense continuous vectors,
/// with optional temporal feature injection.
public final class ByteEmbedding: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let includeTemporal: Bool

    /// Trainable embedding matrix [vocabSize, embeddingDim]
    public var weight: MLXArray

    /// Trainable temporal projection vector [1, embeddingDim]
    public var timeWeight: MLXArray?

    /// Initializes byte embedding with scratch random parameters.
    public init(
        vocabSize: Int = ByteEncoder.vocabSize,
        embeddingDim: Int,
        includeTemporal: Bool = true
    ) {
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.includeTemporal = includeTemporal

        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif

        // Xavier/He-style normal initialization: scale = 1.0 / sqrt(embeddingDim)
        let scale = Float(1.0 / sqrt(Double(embeddingDim)))
        self.weight = MLXRandom.normal([vocabSize, embeddingDim]) * scale

        if includeTemporal {
            self.timeWeight = MLXRandom.normal([1, embeddingDim]) * Float(0.02)
        } else {
            self.timeWeight = nil
        }
    }

    /// Parameter mapping for optimization and inspection.
    public var parameters: [String: MLXArray] {
        get {
            var params: [String: MLXArray] = ["weight": weight]
            if let tw = timeWeight {
                params["timeWeight"] = tw
            }
            return params
        }
        set {
            if let w = newValue["weight"] {
                weight = w
            }
            if let tw = newValue["timeWeight"] {
                timeWeight = tw
            }
        }
    }

    /// Forward pass:
    /// - Parameters:
    ///   - tokens: MLXArray of shape [Batch, SequenceLength] or [Batch] containing integer token IDs.
    ///   - normalizedDeltaTime: Optional MLXArray of shape [Batch, SequenceLength, 1] or broadcastable.
    /// - Returns: Continuous representations of shape [Batch, SequenceLength, embeddingDim].
    public func callAsFunction(tokens: MLXArray, normalizedDeltaTime: MLXArray? = nil) -> MLXArray {
        // Embed discrete tokens: take rows along axis 0
        var embedded = take(weight, tokens, axis: 0)

        // Inject temporal feature if provided and enabled
        if let dt = normalizedDeltaTime, let tw = timeWeight {
            let temporalInjection = dt * tw
            embedded = embedded + temporalInjection
        }

        return embedded
    }
}
