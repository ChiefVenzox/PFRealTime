import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Main neural engine coordinating embeddings, recurrent state transitions, and output projection.
public final class PFRealTimeModel: @unchecked Sendable {
    public let config: ModelConfiguration

    public let embedding: ByteEmbedding
    public let temporalGate: TemporalGate
    public let memoryCell: MemoryCell
    public let outputProjection: OutputProjection

    public init(config: ModelConfiguration) {
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
        self.config = config

        self.embedding = ByteEmbedding(
            vocabSize: config.vocabSize,
            embeddingDim: config.embeddingDim,
            includeTemporal: config.temporal.enabled
        )

        self.temporalGate = TemporalGate(
            hiddenDim: config.hiddenDim,
            config: config.temporal
        )

        self.memoryCell = MemoryCell(
            numLayers: config.layers,
            inputDim: config.embeddingDim,
            hiddenDim: config.hiddenDim,
            temporalConfig: config.temporal
        )

        self.outputProjection = OutputProjection(
            hiddenDim: config.hiddenDim,
            vocabSize: config.vocabSize
        )
    }

    /// Convenience initializer using a predefined profile.
    public convenience init(profile: ModelProfile = .micro, temporalEnabled: Bool = true) {
        let conf = ModelConfiguration(
            profile: profile,
            temporal: TemporalConfiguration(enabled: temporalEnabled)
        )
        self.init(config: conf)
    }

    /// Creates a fresh zero-initialized persistent state for this model profile.
    public func createInitialState(batchSize: Int = 1) -> NeuralState {
        NeuralState(numLayers: config.layers, batchSize: batchSize, hiddenDim: config.hiddenDim)
    }

    /// Dictionary of all trainable parameters registered across the model.
    public var parameters: [String: MLXArray] {
        get {
            var all = [String: MLXArray]()
            for (k, v) in embedding.parameters {
                all["embedding.\(k)"] = v
            }
            for (k, v) in memoryCell.parameters {
                all["memoryCell.\(k)"] = v
            }
            for (k, v) in outputProjection.parameters {
                all["output.\(k)"] = v
            }
            return all
        }
        set {
            var embParams = [String: MLXArray]()
            var memParams = [String: MLXArray]()
            var outParams = [String: MLXArray]()

            for (k, v) in newValue {
                if k.hasPrefix("embedding.") {
                    embParams[String(k.dropFirst("embedding.".count))] = v
                } else if k.hasPrefix("memoryCell.") {
                    memParams[String(k.dropFirst("memoryCell.".count))] = v
                } else if k.hasPrefix("output.") {
                    outParams[String(k.dropFirst("output.".count))] = v
                }
            }

            if !embParams.isEmpty { embedding.parameters = embParams }
            if !memParams.isEmpty { memoryCell.parameters = memParams }
            if !outParams.isEmpty { outputProjection.parameters = outParams }
        }
    }

    /// Actual count of trainable scalar parameters computed directly from registered tensors.
    public var trainableParameterCount: Int {
        var count = 0
        for (_, tensor) in parameters {
            count += tensor.size
        }
        return count
    }

    /// Total memory footprint of registered parameter tensors in bytes.
    public var parameterMemoryFootprintBytes: Int {
        trainableParameterCount * MemoryLayout<Float>.size
    }

    /// Incremental real-time single-step execution:
    /// Ingests a single token and physical arrival timestamp, updates the persistent state,
    /// and immediately produces output logits over the vocabulary.
    ///
    /// - Parameters:
    ///   - token: Integer token ID (0...255 byte or control ID)
    ///   - timestamp: Monotonic timestamp of the incoming event in microseconds
    ///   - state: In-out persistent NeuralState
    /// - Returns: Logits vector of shape [1, vocabSize]
    public func forwardStep(
        token: Int,
        timestamp: UInt64,
        state: inout NeuralState
    ) -> MLXArray {
        // 1. Calculate and normalize elapsed time delta
        let deltaMicroseconds: Float
        if let prevTs = state.lastTimestamp, timestamp >= prevTs {
            deltaMicroseconds = Float(timestamp - prevTs)
        } else {
            deltaMicroseconds = 0.0
        }
        state.lastTimestamp = timestamp

        let tau = temporalGate.normalizeDeltaTime(deltaMicroseconds)
        let tauArray: MLXArray? = config.temporal.enabled ? MLXArray([tau]).reshaped([1, 1]) : nil

        // 2. Embed token
        let tokenArray = MLXArray([Int32(token)]).reshaped([1, 1])
        let embedded = embedding(tokens: tokenArray, normalizedDeltaTime: tauArray) // [1, 1, embDim]
        let xStep = embedded.squeezed(axis: 1) // [1, embDim]

        // 3. Update persistent state across all stacked memory layers
        let hidden = memoryCell.step(
            x: xStep,
            state: &state,
            normalizedDeltaTime: tauArray
        ) // [1, hiddenDim]

        // 4. Output projection to vocabulary logits
        let logits = outputProjection(hidden) // [1, vocabSize]
        return logits
    }

    /// Full-sequence forward pass over a batch of token sequences:
    ///
    /// - Parameters:
    ///   - tokens: MLXArray of shape [Batch, SequenceLength] (Int32 or Int)
    ///   - timestamps: Optional MLXArray of shape [Batch, SequenceLength]
    ///   - initialState: Optional initial NeuralState; if nil, initialized to zeros.
    /// - Returns: Tuple of logits [Batch, SequenceLength, vocabSize] and final updated NeuralState.
    public func forwardSequence(
        tokens: MLXArray,
        timestamps: MLXArray? = nil,
        initialState: NeuralState? = nil
    ) -> (logits: MLXArray, finalState: NeuralState) {
        let B = tokens.dim(0)
        _ = tokens.dim(1)

        let state = initialState ?? createInitialState(batchSize: B)

        // 1. Normalize sequence timestamps if provided
        let normDeltaTimes: MLXArray?
        if let ts = timestamps, config.temporal.enabled {
            normDeltaTimes = temporalGate.normalizeTimestamps(ts) // [B, T, 1]
        } else {
            normDeltaTimes = nil
        }

        // 2. Continuous learned representation
        let embedded = embedding(tokens: tokens, normalizedDeltaTime: normDeltaTimes) // [B, T, embDim]

        // 3. Multi-layer recurrent state transitions
        let (hiddenSeq, finalState) = memoryCell.forwardSequence(
            xSequence: embedded,
            initialState: state,
            normalizedDeltaTimes: normDeltaTimes
        ) // [B, T, hiddenDim]

        // 4. Output projection
        let logits = outputProjection(hiddenSeq) // [B, T, vocabSize]

        return (logits, finalState)
    }
}
