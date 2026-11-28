import Foundation
import MLX
import PFCore
import PFNeural

public struct CheckpointMetadata: Codable, Sendable {
    public let profileName: String
    public let step: Int
    public let epoch: Int
    public let trainLoss: Float
    public let valLoss: Float?
    public let timestamp: Date
    public let datasetPosition: Int?
    public let exposureTracker: TrainingExposureTracker?
    public let isExactTrainingState: Bool?

    public init(
        profileName: String,
        step: Int,
        epoch: Int,
        trainLoss: Float,
        valLoss: Float? = nil,
        timestamp: Date = Date(),
        datasetPosition: Int? = nil,
        exposureTracker: TrainingExposureTracker? = nil,
        isExactTrainingState: Bool? = nil
    ) {
        self.profileName = profileName
        self.step = step
        self.epoch = epoch
        self.trainLoss = trainLoss
        self.valLoss = valLoss
        self.timestamp = timestamp
        self.datasetPosition = datasetPosition
        self.exposureTracker = exposureTracker
        self.isExactTrainingState = isExactTrainingState
    }
}

/// Manages serialization and restoration of model parameters and metadata.
public final class CheckpointManager: @unchecked Sendable {
    public let directoryURL: URL

    public init(directoryPath: String = "Checkpoints") {
        self.directoryURL = URL(fileURLWithPath: directoryPath)
        try? FileManager.default.createDirectory(at: directoryURL, withIntermediateDirectories: true)
    }

    /// Saves model parameters and training metadata.
    public func saveCheckpoint(
        model: PFRealTimeModel,
        metadata: CheckpointMetadata,
        filename: String
    ) throws {
        try saveParameters(parameters: model.parameters, metadata: metadata, filename: filename)
    }

    /// Generic checkpoint saver accepting any parameter dictionary.
    public func saveParameters(
        parameters: [String: MLXArray],
        metadata: CheckpointMetadata,
        filename: String
    ) throws {
        let checkpointDir = directoryURL.appendingPathComponent(filename)
        try FileManager.default.createDirectory(at: checkpointDir, withIntermediateDirectories: true)

        // 1. Save metadata JSON
        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        let metaData = try encoder.encode(metadata)
        try metaData.write(to: checkpointDir.appendingPathComponent("metadata.json"))

        // 2. Save all parameter tensors
        for (name, tensor) in parameters {
            eval(tensor)
            let tensorURL = checkpointDir.appendingPathComponent("\(name).bin")
            let floatArray = tensor.asArray(Float.self)
            let rawData = floatArray.withUnsafeBufferPointer { Data(buffer: $0) }
            try rawData.write(to: tensorURL)
        }
    }

    /// Loads model parameters from a saved checkpoint directory.
    public func loadCheckpoint(
        into model: PFRealTimeModel,
        filename: String
    ) throws -> CheckpointMetadata {
        var currentParams = model.parameters
        let metadata = try loadParameters(into: &currentParams, filename: filename)
        model.parameters = currentParams
        return metadata
    }

    /// Generic checkpoint loader populating a mutable parameter dictionary.
    @discardableResult
    public func loadParameters(
        into parameters: inout [String: MLXArray],
        filename: String
    ) throws -> CheckpointMetadata {
        let checkpointDir = directoryURL.appendingPathComponent(filename)

        // 1. Load metadata JSON
        let metaURL = checkpointDir.appendingPathComponent("metadata.json")
        let metaData = try Data(contentsOf: metaURL)
        let metadata = try JSONDecoder().decode(CheckpointMetadata.self, from: metaData)

        // 2. Load and verify tensors
        var loadedParams = [String: MLXArray]()

        for (name, tensor) in parameters {
            let tensorURL = checkpointDir.appendingPathComponent("\(name).bin")
            guard FileManager.default.fileExists(atPath: tensorURL.path) else {
                continue
            }
            let data = try Data(contentsOf: tensorURL)
            let floatArray = data.withUnsafeBytes { ptr in
                Array(ptr.bindMemory(to: Float.self))
            }
            guard floatArray.count == tensor.size else {
                throw NSError(
                    domain: "CheckpointManager",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "Tensor size mismatch for \(name): expected \(tensor.size), got \(floatArray.count)"]
                )
            }
            let loadedTensor = MLXArray(floatArray).reshaped(tensor.shape)
            loadedParams[name] = loadedTensor
        }

        for (k, v) in loadedParams {
            parameters[k] = v
        }
        return metadata
    }

    /// Saves complete training state including model weights, optimizer moments (m_t, v_t), and exposure tracker.
    public func saveFullCheckpoint(
        parameters: [String: MLXArray],
        optimizer: AdamWOptimizer?,
        metadata: CheckpointMetadata,
        filename: String
    ) throws {
        let checkpointDir = directoryURL.appendingPathComponent(filename)
        try FileManager.default.createDirectory(at: checkpointDir, withIntermediateDirectories: true)

        // 1. Save metadata JSON
        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        let metaData = try encoder.encode(metadata)
        try metaData.write(to: checkpointDir.appendingPathComponent("metadata.json"))

        // 2. Save all model parameter tensors
        for (name, tensor) in parameters {
            eval(tensor)
            let tensorURL = checkpointDir.appendingPathComponent("\(name).bin")
            let floatArray = tensor.asArray(Float.self)
            let rawData = floatArray.withUnsafeBufferPointer { Data(buffer: $0) }
            try rawData.write(to: tensorURL)
        }

        // 3. Save optimizer state if available
        if let opt = optimizer {
            let optDir = checkpointDir.appendingPathComponent("optimizer")
            try FileManager.default.createDirectory(at: optDir, withIntermediateDirectories: true)
            for (name, mTensor) in opt.firstMoments {
                eval(mTensor)
                let mURL = optDir.appendingPathComponent("\(name).m.bin")
                let rawData = mTensor.asArray(Float.self).withUnsafeBufferPointer { Data(buffer: $0) }
                try rawData.write(to: mURL)
            }
            for (name, vTensor) in opt.secondMoments {
                eval(vTensor)
                let vURL = optDir.appendingPathComponent("\(name).v.bin")
                let rawData = vTensor.asArray(Float.self).withUnsafeBufferPointer { Data(buffer: $0) }
                try rawData.write(to: vURL)
            }
            let optMeta: [String: Int] = ["stepCount": opt.stepCount]
            let optMetaData = try JSONEncoder().encode(optMeta)
            try optMetaData.write(to: optDir.appendingPathComponent("opt_metadata.json"))
        }
    }

    /// Loads model parameters and optionally restores exact optimizer state.
    @discardableResult
    public func loadFullCheckpoint(
        into parameters: inout [String: MLXArray],
        optimizer: AdamWOptimizer? = nil,
        filename: String
    ) throws -> (metadata: CheckpointMetadata, isExactResumption: Bool) {
        let checkpointDir = directoryURL.appendingPathComponent(filename)
        let metadata = try loadParameters(into: &parameters, filename: filename)

        var isExact = false
        if let opt = optimizer {
            let optDir = checkpointDir.appendingPathComponent("optimizer")
            let optMetaURL = optDir.appendingPathComponent("opt_metadata.json")
            if FileManager.default.fileExists(atPath: optMetaURL.path) {
                var loadedM = [String: MLXArray]()
                var loadedV = [String: MLXArray]()
                for (name, tensor) in parameters {
                    let mURL = optDir.appendingPathComponent("\(name).m.bin")
                    let vURL = optDir.appendingPathComponent("\(name).v.bin")
                    if FileManager.default.fileExists(atPath: mURL.path) && FileManager.default.fileExists(atPath: vURL.path) {
                        let mData = try Data(contentsOf: mURL)
                        let vData = try Data(contentsOf: vURL)
                        let mArr = mData.withUnsafeBytes { ptr in Array(ptr.bindMemory(to: Float.self)) }
                        let vArr = vData.withUnsafeBytes { ptr in Array(ptr.bindMemory(to: Float.self)) }
                        if mArr.count == tensor.size && vArr.count == tensor.size {
                            loadedM[name] = MLXArray(mArr).reshaped(tensor.shape)
                            loadedV[name] = MLXArray(vArr).reshaped(tensor.shape)
                        }
                    }
                }
                if !loadedM.isEmpty && loadedM.count == parameters.count && loadedV.count == parameters.count {
                    opt.firstMoments = loadedM
                    opt.secondMoments = loadedV
                    if let optMeta = try? JSONDecoder().decode([String: Int].self, from: Data(contentsOf: optMetaURL)),
                       let sc = optMeta["stepCount"] {
                        opt.setStepCount(sc)
                    }
                    isExact = true
                }
            }
        }
        return (metadata, isExact)
    }
}
