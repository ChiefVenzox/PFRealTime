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
        let checkpointDir = directoryURL.appendingPathComponent(filename)
        try FileManager.default.createDirectory(at: checkpointDir, withIntermediateDirectories: true)

        // 1. Save metadata JSON
        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        let metaData = try encoder.encode(metadata)
        try metaData.write(to: checkpointDir.appendingPathComponent("metadata.json"))

        // 2. Save all parameter tensors
        let params = model.parameters
        for (name, tensor) in params {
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
        let checkpointDir = directoryURL.appendingPathComponent(filename)

        // 1. Load metadata JSON
        let metaURL = checkpointDir.appendingPathComponent("metadata.json")
        let metaData = try Data(contentsOf: metaURL)
        let metadata = try JSONDecoder().decode(CheckpointMetadata.self, from: metaData)

        // 2. Load and verify tensors
        var loadedParams = [String: MLXArray]()
        let currentParams = model.parameters

        for (name, tensor) in currentParams {
            let tensorURL = checkpointDir.appendingPathComponent("\(name).bin")
            guard FileManager.default.fileExists(atPath: tensorURL.path) else {
                continue
            }
            let data = try Data(contentsOf: tensorURL)
            let floatCount = data.count / MemoryLayout<Float>.size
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

        model.parameters = loadedParams
        return metadata
    }
}
