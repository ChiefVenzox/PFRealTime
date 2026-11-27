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
    public let memoryCell: MemoryCell?
    public let twoScaleCell: TwoTimescaleMemoryCell?
    public let threeScaleCell: ThreeTimescaleMemoryCell?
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

        switch config.memoryArchitecture {
        case .standardMicro:
            self.memoryCell = MemoryCell(
                numLayers: config.layers,
                inputDim: config.embeddingDim,
                hiddenDim: config.hiddenDim,
                temporalConfig: config.temporal
            )
            self.twoScaleCell = nil
            self.threeScaleCell = nil
        case .twoTimescale:
            self.memoryCell = nil
            let fDim = (config.profile == .pfrt1M) ? 358 : 90
            let lDim = (config.profile == .pfrt1M) ? 358 : 90
            let fuseDim = (config.profile == .pfrt1M) ? 240 : 96
            self.twoScaleCell = TwoTimescaleMemoryCell(
                inputDim: config.embeddingDim,
                fastDim: fDim,
                longDim: lDim,
                fusedDim: fuseDim
            )
            self.threeScaleCell = nil
        case .threeTimescale:
            self.memoryCell = nil
            self.twoScaleCell = nil
            let fDim = (config.profile == .pfrt1M) ? 276 : 68
            let mDim = (config.profile == .pfrt1M) ? 276 : 68
            let lDim = (config.profile == .pfrt1M) ? 276 : 68
            let fuseDim = (config.profile == .pfrt1M) ? 240 : 96
            self.threeScaleCell = ThreeTimescaleMemoryCell(
                inputDim: config.embeddingDim,
                fastDim: fDim,
                mediumDim: mDim,
                longDim: lDim,
                fusedDim: fuseDim
            )
        }

        self.outputProjection = OutputProjection(
            hiddenDim: config.hiddenDim,
            vocabSize: config.vocabSize
        )
    }

    /// Convenience initializer using a predefined profile and architecture.
    public convenience init(
        profile: ModelProfile = .micro,
        temporalEnabled: Bool = true,
        memoryArchitecture: MemoryArchitecture = .standardMicro
    ) {
        let conf = ModelConfiguration(
            profile: profile,
            temporal: TemporalConfiguration(enabled: temporalEnabled),
            memoryArchitecture: memoryArchitecture
        )
        self.init(config: conf)
    }

    /// Creates a fresh zero-initialized persistent state for this model profile and memory architecture.
    public func createInitialState(batchSize: Int = 1) -> NeuralState {
        switch config.memoryArchitecture {
        case .standardMicro:
            return NeuralState(numLayers: config.layers, batchSize: batchSize, hiddenDim: config.hiddenDim)
        case .twoTimescale:
            let dim = (config.profile == .pfrt1M) ? 358 : 90
            return NeuralState(numLayers: 2, batchSize: batchSize, hiddenDim: dim)
        case .threeTimescale:
            let dim = (config.profile == .pfrt1M) ? 276 : 68
            return NeuralState(numLayers: 3, batchSize: batchSize, hiddenDim: dim)
        }
    }

    /// Dictionary of all trainable parameters registered across the model.
    public var parameters: [String: MLXArray] {
        get {
            var all = [String: MLXArray]()
            for (k, v) in embedding.parameters {
                all["embedding.\(k)"] = v
            }
            if let cell = memoryCell {
                for (k, v) in cell.parameters {
                    all["memoryCell.\(k)"] = v
                }
            } else if let cell2 = twoScaleCell {
                for (k, v) in cell2.parameters {
                    all["memoryCell.\(k)"] = v
                }
            } else if let cell3 = threeScaleCell {
                for (k, v) in cell3.parameters {
                    all["memoryCell.\(k)"] = v
                }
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
            if !memParams.isEmpty {
                if let cell = memoryCell {
                    cell.parameters = memParams
                } else if let cell2 = twoScaleCell {
                    cell2.parameters = memParams
                } else if let cell3 = threeScaleCell {
                    cell3.parameters = memParams
                }
            }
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

        // 3. Update persistent state across memory cell
        let hidden: MLXArray
        if let cell = memoryCell {
            hidden = cell.step(
                x: xStep,
                state: &state,
                normalizedDeltaTime: tauArray
            ) // [1, hiddenDim]
        } else if let cell2 = twoScaleCell {
            hidden = cell2.step(x: xStep, state: &state) // [1, fusedDim]
        } else if let cell3 = threeScaleCell {
            hidden = cell3.step(x: xStep, state: &state) // [1, fusedDim]
        } else {
            fatalError("No memory cell initialized")
        }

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
        let (hiddenSeq, finalState): (MLXArray, NeuralState)
        if let cell = memoryCell {
            (hiddenSeq, finalState) = cell.forwardSequence(
                xSequence: embedded,
                initialState: state,
                normalizedDeltaTimes: normDeltaTimes
            )
        } else if let cell2 = twoScaleCell {
            (hiddenSeq, finalState) = cell2.forwardSequence(
                xSequence: embedded,
                initialState: state
            )
        } else if let cell3 = threeScaleCell {
            (hiddenSeq, finalState) = cell3.forwardSequence(
                xSequence: embedded,
                initialState: state
            )
        } else {
            fatalError("No memory cell initialized")
        }

        // 4. Output projection
        let logits = outputProjection(hiddenSeq) // [B, T, vocabSize]

        return (logits, finalState)
    }

    /// Fast forward pass over prompt sequence computing only final step output logits and final state.
    public func forwardPrompt(
        tokens: MLXArray,
        initialState: NeuralState? = nil
    ) -> (lastLogits: MLXArray, finalState: NeuralState) {
        let B = tokens.dim(0)
        let state = initialState ?? createInitialState(batchSize: B)
        let embedded = embedding(tokens: tokens, normalizedDeltaTime: nil) // [B, T, embDim]

        let (lastHidden, finalState): (MLXArray, NeuralState)
        if let cell = memoryCell {
            (lastHidden, finalState) = cell.forwardPrompt(
                xSequence: embedded,
                initialState: state
            )
        } else if let cell2 = twoScaleCell {
            (lastHidden, finalState) = cell2.forwardPrompt(
                xSequence: embedded,
                initialState: state
            )
        } else if let cell3 = threeScaleCell {
            (lastHidden, finalState) = cell3.forwardPrompt(
                xSequence: embedded,
                initialState: state
            )
        } else {
            fatalError("No memory cell initialized")
        }

        let lastLogits = outputProjection(lastHidden) // [B, vocabSize]
        return (lastLogits, finalState)
    }
}
