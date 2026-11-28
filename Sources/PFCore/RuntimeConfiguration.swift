import Foundation

/// Predefined model profiles targeting progressive parameter scales.
public enum ModelProfile: String, Sendable, CaseIterable, Codable {
    case micro     = "PFRT-Micro"   // ~100K
    case pfrt1M    = "PFRT-1M"      // ~1.1M
    case pfrt10M   = "PFRT-10M"     // ~10.2M
    case pfrt50M   = "PFRT-50M"     // ~52M
    case pfrt124M  = "PFRT-124M"    // ~125M
    case pfrt500M  = "PFRT-500M"    // ~500M
    case pfrt1B    = "PFRT-1B"      // ~1.03B

    public var layers: Int {
        switch self {
        case .micro:    return 2
        case .pfrt1M:   return 4
        case .pfrt10M:  return 8
        case .pfrt50M:  return 14
        case .pfrt124M: return 20
        case .pfrt500M: return 28
        case .pfrt1B:   return 36
        }
    }

    public var hiddenDim: Int {
        switch self {
        case .micro:    return 96
        case .pfrt1M:   return 240
        case .pfrt10M:  return 560
        case .pfrt50M:  return 944
        case .pfrt124M: return 1240
        case .pfrt500M: return 2112
        case .pfrt1B:   return 2640
        }
    }

    public var embeddingDim: Int {
        switch self {
        case .micro:    return 64
        case .pfrt1M:   return 160
        case .pfrt10M:  return 384
        case .pfrt50M:  return 640
        case .pfrt124M: return 832
        case .pfrt500M: return 1408
        case .pfrt1B:   return 1760
        }
    }

    /// Approximate total parameter count estimate.
    public var estimatedParameters: Int {
        let vocab = 264
        let embParams = vocab * embeddingDim
        let outParams = hiddenDim * vocab + vocab
        // Per layer:
        // W_in (emb -> hid), W_state (hid -> hid), W_gate (emb -> hid), U_gate (hid -> hid),
        // biases (2 * hid), LayerNorm (2 * hid)
        let perLayer = (embeddingDim * hiddenDim) + (hiddenDim * hiddenDim) // u, r
                     + (embeddingDim * hiddenDim) + (hiddenDim * hiddenDim) // gate
                     + (3 * hiddenDim) // biases
                     + (2 * hiddenDim) // layer norm (weight + bias)
        return embParams + (layers * perLayer) + outParams
    }
}

/// Configuration for physical time delta processing.
public struct TemporalConfiguration: Sendable, Codable, Equatable {
    public var enabled: Bool
    /// Reference time scale (in microseconds) for normalisation: tau = log(1 + delta / timeScale).
    public var timeScaleMicroseconds: Float
    /// Initial value for the learnable decay parameter lambda.
    public var initialLambda: Float

    public init(
        enabled: Bool = true,
        timeScaleMicroseconds: Float = 100_000.0, // 100 ms
        initialLambda: Float = -2.0
    ) {
        self.enabled = enabled
        self.timeScaleMicroseconds = timeScaleMicroseconds
        self.initialLambda = initialLambda
    }

    public static let disabled = TemporalConfiguration(enabled: false)
}

/// Memory architecture type for multi-timescale recurrent neural processing.
public enum MemoryArchitecture: String, Sendable, Codable, CaseIterable {
    case standardMicro   = "PFRT-Micro-1Scale" // Baseline single-timescale (2 stacked layers, hidden 96, 117,192 params)
    case twoTimescale    = "PFRT-Micro-2Scale" // Fast (90) + Long (90) with MemoryProtection & Fusion (116,322 params)
    case threeTimescale  = "PFRT-Micro-3Scale" // Fast (68) + Medium (68) + Long (68) with MemoryProtection & Fusion (117,184 params)
}

/// Complete configuration for a PFRealTime neural engine instance.
public struct ModelConfiguration: Sendable, Codable, Equatable {
    public var profile: ModelProfile
    public var layers: Int
    public var hiddenDim: Int
    public var embeddingDim: Int
    public var vocabSize: Int
    public var temporal: TemporalConfiguration
    public var memoryArchitecture: MemoryArchitecture

    public init(
        profile: ModelProfile = .micro,
        customLayers: Int? = nil,
        customHiddenDim: Int? = nil,
        customEmbeddingDim: Int? = nil,
        vocabSize: Int = 264,
        temporal: TemporalConfiguration = TemporalConfiguration(),
        memoryArchitecture: MemoryArchitecture = .standardMicro
    ) {
        self.profile = profile
        self.layers = customLayers ?? profile.layers
        self.hiddenDim = customHiddenDim ?? profile.hiddenDim
        self.embeddingDim = customEmbeddingDim ?? profile.embeddingDim
        self.vocabSize = vocabSize
        self.temporal = temporal
        self.memoryArchitecture = memoryArchitecture
    }
}

/// Configuration for model training.
public struct TrainingConfiguration: Sendable, Codable {
    public var learningRate: Float
    public var weightDecay: Float
    public var gradientClipNorm: Float
    public var chunkLength: Int
    public var batchSize: Int
    public var seed: UInt64
    public var warmupSteps: Int
    public var labelSmoothing: Float

    public init(
        learningRate: Float = 1e-3,
        weightDecay: Float = 1e-4,
        gradientClipNorm: Float = 1.0,
        chunkLength: Int = 64,
        batchSize: Int = 1,
        seed: UInt64 = 42,
        warmupSteps: Int = 100,
        labelSmoothing: Float = 0.0
    ) {
        self.learningRate = learningRate
        self.weightDecay = weightDecay
        self.gradientClipNorm = gradientClipNorm
        self.chunkLength = chunkLength
        self.batchSize = batchSize
        self.seed = seed
        self.warmupSteps = warmupSteps
        self.labelSmoothing = labelSmoothing
    }
}

/// Configuration for real-time inference and token sampling.
public struct InferenceConfiguration: Sendable, Codable {
    public var temperature: Float
    public var topK: Int
    public var topP: Float
    public var maxOutputBytes: Int
    public var eosTokenId: Int

    public init(
        temperature: Float = 0.8,
        topK: Int = 40,
        topP: Float = 0.9,
        maxOutputBytes: Int = 512,
        eosTokenId: Int = 257
    ) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.maxOutputBytes = maxOutputBytes
        self.eosTokenId = eosTokenId
    }

    public static let greedy = InferenceConfiguration(temperature: 0.0, topK: 1, topP: 1.0)
}
