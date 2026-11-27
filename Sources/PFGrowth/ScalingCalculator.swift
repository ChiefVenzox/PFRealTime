import Foundation
import PFCore

/// Comprehensive scaling and computational resource profile for PFRealTime models.
public struct ModelResourceProfile: Sendable, Codable {
    public let profileName: String
    public let layers: Int
    public let hiddenDim: Int
    public let embeddingDim: Int
    public let vocabSize: Int
    public let totalParameters: Int
    public let parameterMemoryBytes: Int
    public let gradientMemoryBytes: Int
    public let adamwOptimizerMemoryBytes: Int
    public let persistentStateBytes: Int
    public let rollbackSnapshotBytes: Int
    public let activationMemoryBytes: Int
    public let temporaryBufferBytes: Int
    public let peakUnifiedMemoryBytes: Int
    public let forwardFlopsPerToken: Int64
    public let trainingFlopsPerToken: Int64
    public let tflopsPer1MBDataset: Double

    public var parameterMemoryMB: Double {
        Double(parameterMemoryBytes) / (1024.0 * 1024.0)
    }

    public var adamwOptimizerMB: Double {
        Double(adamwOptimizerMemoryBytes) / (1024.0 * 1024.0)
    }

    public var activationMemoryMB: Double {
        Double(activationMemoryBytes) / (1024.0 * 1024.0)
    }

    public var rollbackSnapshotKB: Double {
        Double(rollbackSnapshotBytes) / 1024.0
    }

    public var persistentStateKB: Double {
        Double(persistentStateBytes) / 1024.0
    }

    public var peakUnifiedMemoryMB: Double {
        Double(peakUnifiedMemoryBytes) / (1024.0 * 1024.0)
    }
}

/// Precise theoretical calculator for model parameter counts, FLOPs, and unified memory.
public struct ScalingCalculator: Sendable {
    public init() {}

    /// Computes the exact parameter count for a specific configuration.
    public static func calculateExactParameters(
        layers: Int,
        hiddenDim: Int,
        embeddingDim: Int,
        vocabSize: Int = 264,
        temporalEnabled: Bool = false
    ) -> Int {
        // 1. Embedding
        var embParams = vocabSize * embeddingDim
        if temporalEnabled {
            embParams += embeddingDim // timeWeight [1, embeddingDim]
        }

        // 2. Layer 0 (inputDim = embeddingDim, hiddenDim = hiddenDim)
        var layer0Params = (embeddingDim * hiddenDim) // wInput
                         + (hiddenDim * hiddenDim)    // wState
                         + hiddenDim                  // bState
                         + (embeddingDim * hiddenDim) // wGate
                         + (hiddenDim * hiddenDim)    // uGate
                         + hiddenDim                  // bGate
                         + (2 * hiddenDim)            // lnGamma, lnBeta

        if embeddingDim != hiddenDim {
            layer0Params += (embeddingDim * hiddenDim) // wResidual
        }
        if temporalEnabled {
            layer0Params += hiddenDim // temporal_lambda [hiddenDim]
        }

        // 3. Layers 1..<layers (inputDim = hiddenDim, hiddenDim = hiddenDim)
        let otherLayerParams: Int
        if layers > 1 {
            var perLayer = (hiddenDim * hiddenDim) // wInput
                         + (hiddenDim * hiddenDim) // wState
                         + hiddenDim               // bState
                         + (hiddenDim * hiddenDim) // wGate
                         + (hiddenDim * hiddenDim) // uGate
                         + hiddenDim               // bGate
                         + (2 * hiddenDim)         // lnGamma, lnBeta
            if temporalEnabled {
                perLayer += hiddenDim // temporal_lambda [hiddenDim]
            }
            otherLayerParams = (layers - 1) * perLayer
        } else {
            otherLayerParams = 0
        }

        // 4. Output Projection (LayerNorm + Linear)
        let outParams = (hiddenDim * vocabSize) + vocabSize + (2 * hiddenDim)

        return embParams + layer0Params + otherLayerParams + outParams
    }

    /// Computes FLOPs per token (forward and backward training pass).
    public static func calculateFlopsPerToken(
        layers: Int,
        hiddenDim: Int,
        embeddingDim: Int,
        vocabSize: Int = 264
    ) -> (forward: Int64, training: Int64) {
        let h = Int64(hiddenDim)
        let e = Int64(embeddingDim)
        let v = Int64(vocabSize)
        let l = Int64(layers)

        // Matmul FLOPs = 2 * M * K * N (for vector-matrix: 2 * in * out)
        var forwardFlops: Int64 = 0

        // Layer 0 matmuls
        var l0Matmuls: Int64 = (2 * e * h) // wInput
                             + (2 * h * h) // wState
                             + (2 * e * h) // wGate
                             + (2 * h * h) // uGate
        if embeddingDim != hiddenDim {
            l0Matmuls += (2 * e * h) // wResidual
        }
        forwardFlops += l0Matmuls + (10 * h)

        // Remaining layers
        if layers > 1 {
            let perLayerMatmuls: Int64 = (2 * h * h) // wInput
                                       + (2 * h * h) // wState
                                       + (2 * h * h) // wGate
                                       + (2 * h * h) // uGate
            forwardFlops += (l - 1) * (perLayerMatmuls + (10 * h))
        }

        // Output projection
        forwardFlops += (2 * h * v)

        // Backward pass FLOPs is approximately 2x forward pass -> 3x total training FLOPs
        let trainingFlops = forwardFlops * 3

        return (forwardFlops, trainingFlops)
    }

    /// Produces a detailed resource profile for a given model profile.
    public static func profileFor(
        _ profile: ModelProfile,
        temporalEnabled: Bool = false,
        chunkLength: Int = 64,
        snapshotCapacity: Int = 256
    ) -> ModelResourceProfile {
        let params = calculateExactParameters(
            layers: profile.layers,
            hiddenDim: profile.hiddenDim,
            embeddingDim: profile.embeddingDim,
            vocabSize: 264,
            temporalEnabled: temporalEnabled
        )

        let flops = calculateFlopsPerToken(
            layers: profile.layers,
            hiddenDim: profile.hiddenDim,
            embeddingDim: profile.embeddingDim,
            vocabSize: 264
        )

        // Model weights in FP32 (4 bytes per parameter)
        let paramBytes = params * 4
        // Gradient tensors in FP32 (4 bytes per parameter)
        let gradBytes = params * 4
        // AdamW optimizer state: 1st and 2nd moments (m, v) in FP32 (8 bytes per parameter)
        let adamwBytes = params * 8

        // Live persistent hidden state: layers * 1 * hiddenDim * 4 bytes
        let stateBytes = profile.layers * profile.hiddenDim * 4

        // Rollback snapshots: snapshotCapacity * stateBytes
        let rollbackBytes = snapshotCapacity * stateBytes

        // Activation memory retained for TBPTT backprop:
        // For chunkLength K and layers L, intermediate activations:
        // (u, r, candidate, gate, sDecayed, preNorm, norm) ≈ 7 vectors * hiddenDim * 4 bytes per step
        let activationBytes = profile.layers * chunkLength * profile.hiddenDim * 7 * 4

        // Temporary buffers: logits [1, K, V] + logProbs [1, K, V] + reduction buffers
        let tempBufferBytes = 2 * chunkLength * 264 * 4 + (chunkLength * 264 * 4)

        // Peak unified memory required for training
        let peakMemory = paramBytes + gradBytes + adamwBytes + stateBytes + rollbackBytes + activationBytes + tempBufferBytes

        // 1 MB dataset = 1,000,000 tokens
        let flopsPer1MB = Double(flops.training) * 1_000_000.0 / 1e12

        return ModelResourceProfile(
            profileName: profile.rawValue,
            layers: profile.layers,
            hiddenDim: profile.hiddenDim,
            embeddingDim: profile.embeddingDim,
            vocabSize: 264,
            totalParameters: params,
            parameterMemoryBytes: paramBytes,
            gradientMemoryBytes: gradBytes,
            adamwOptimizerMemoryBytes: adamwBytes,
            persistentStateBytes: stateBytes,
            rollbackSnapshotBytes: rollbackBytes,
            activationMemoryBytes: activationBytes,
            temporaryBufferBytes: tempBufferBytes,
            peakUnifiedMemoryBytes: peakMemory,
            forwardFlopsPerToken: flops.forward,
            trainingFlopsPerToken: flops.training,
            tflopsPer1MBDataset: flopsPer1MB
        )
    }

    /// Generates full comparative scaling report across all planned profiles.
    public static func generateFullReport(
        temporalEnabled: Bool = false,
        chunkLength: Int = 64,
        snapshotCapacity: Int = 256
    ) -> [ModelResourceProfile] {
        ModelProfile.allCases.map {
            profileFor(
                $0,
                temporalEnabled: temporalEnabled,
                chunkLength: chunkLength,
                snapshotCapacity: snapshotCapacity
            )
        }
    }
}
