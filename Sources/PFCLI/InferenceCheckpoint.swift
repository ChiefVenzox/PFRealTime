import Foundation
import CryptoKit
import MLX
import PFNeural

// Phase 21–24 use step/processedBytes, Phase 25 uses step/cumulativeSupervisedBytes,
// and subsequent bundles use globalStep/cumulativeSupervisedBytes.
struct CheckpointHeader: Decodable {
    let architecture: String?
    let step: Int?
    let globalStep: Int?
    let processedBytes: Int?
    let cumulativeSupervisedBytes: Int?
    let weightsSHA256: String?

    static func read(_ url: URL) throws -> Self {
        do {
            return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
        } catch {
            throw CLIError("Cannot read checkpoint metadata '\(url.path)': \(error.localizedDescription)")
        }
    }
}

/// Validate the entire parameter set before replacing any model weights.
@discardableResult
func loadInferenceWeights(from url: URL, into model: PFUnifiedArchitectureModeling, expectedSHA: String? = nil) throws -> String {
    do {
        let data = try Data(contentsOf: url)
        let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        if let expectedSHA, digest.caseInsensitiveCompare(expectedSHA) != .orderedSame {
            throw CLIError("Weights checksum does not match metadata.")
        }
        guard let weights = try PropertyListSerialization.propertyList(from: data, format: nil) as? [String: [Float]] else {
            throw CLIError("Expected a property list of named tensors.")
        }
        var parameters = model.parameters
        for (key, tensor) in parameters {
            guard let values = weights[key], values.count == tensor.size, values.allSatisfy(\.isFinite) else {
                throw CLIError("Missing, incorrectly sized or non-finite tensor '\(key)'.")
            }
            parameters[key] = MLXArray(values).reshaped(tensor.shape)
        }
        eval(Array(parameters.values))
        model.parameters = parameters
        return digest
    } catch {
        throw CLIError("Cannot load checkpoint weights '\(url.path)': \(error.localizedDescription)")
    }
}

let phase24ProductionDir = URL(fileURLWithPath: "Checkpoints/phase24_sustained_production")

func loadPhase24Production() throws -> (model: PFUnifiedNeuralArchitectureV1, step: Int, bytes: Int, sha256: String) {
    do {
        let meta = try CheckpointHeader.read(phase24ProductionDir.appendingPathComponent("phase24_metadata.json"))
        guard meta.architecture == "PFUnifiedNeuralArchitectureV1",
              let step = meta.step, step >= 0, let bytes = meta.processedBytes, bytes >= 0 else {
            throw CLIError("Invalid Phase 24 architecture, step or processedBytes.")
        }
        let weights = phase24ProductionDir.appendingPathComponent("phase24_weights.bin")
        guard FileManager.default.isReadableFile(atPath: weights.path) else {
            throw CLIError("Missing or unreadable checkpoint weights '\(weights.path)'.")
        }
        let model = PFUnifiedNeuralArchitectureV1()
        let sha = try loadInferenceWeights(from: weights, into: model, expectedSHA: meta.weightsSHA256)
        return (model, step, bytes, sha)
    } catch {
        throw CLIError("""
        \(error.localizedDescription)
        Restore phase24_metadata.json and phase24_weights.bin under '\(phase24ProductionDir.path)'.
        These local research checkpoints are excluded from Git. For a standalone demo, see README section 6.1.
        """)
    }
}

typealias LoadedCheckpoint = (model: PFUnifiedArchitectureModeling, resolvedPath: String, step: Int, supervisedBytes: Int)

func loadUnifiedModelForInference(from dir: URL) throws -> LoadedCheckpoint {
    let categories = ["best_combined_validation", "best_factual_validation", "best_dialogue_validation",
                      "best_validation", "best_general_validation", "latest", "graceful_shutdown"]
    let candidates = categories.map { (dir.appendingPathComponent($0), "") } + [(dir, "")]
        + ["phase24_", "phase23_", "phase22_", "phase21_"].map { (dir, $0) }
    var firstFailure: String?
    for (candidate, prefix) in candidates {
        let metadataURL = candidate.appendingPathComponent("\(prefix)metadata.json")
        let weightsURL = candidate.appendingPathComponent("\(prefix)weights.bin")
        guard FileManager.default.fileExists(atPath: metadataURL.path)
                || FileManager.default.fileExists(atPath: weightsURL.path) else { continue }
        do {
            let meta = try CheckpointHeader.read(metadataURL)
            guard FileManager.default.isReadableFile(atPath: weightsURL.path) else {
                throw CLIError("Missing or unreadable checkpoint weights '\(weightsURL.path)'.")
            }
            let model: PFUnifiedArchitectureModeling
            switch meta.architecture {
            case "PFUnifiedNeuralArchitectureV3-10M-Delta":
                let delta = PFUnifiedNeuralArchitectureV3_10M_Delta()
                guard let loaded = delta.loadCheckpointBundle(from: candidate) else {
                    throw CLIError("Invalid V3 weights, shapes or checksum in '\(candidate.path)'.")
                }
                return (delta, candidate.path, loaded.step, loaded.cumulativeBytes)
            case "PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental":
                model = PFUnifiedNeuralArchitectureV2_DeltaExperimental()
            case "PFUnifiedNeuralArchitectureV2-10M":
                model = PFUnifiedNeuralArchitectureV2_10M()
            case "PFUnifiedNeuralArchitectureV1":
                model = PFUnifiedNeuralArchitectureV1()
            case nil where !prefix.isEmpty:
                model = PFUnifiedNeuralArchitectureV1()
            default:
                throw CLIError("Unknown architecture in '\(metadataURL.path)'.")
            }
            try loadInferenceWeights(from: weightsURL, into: model, expectedSHA: meta.weightsSHA256)
            return (model, candidate.path, meta.globalStep ?? meta.step ?? 0, meta.cumulativeSupervisedBytes ?? meta.processedBytes ?? 0)
        } catch {
            firstFailure = firstFailure ?? error.localizedDescription
        }
    }
    let detail = firstFailure ?? "Expected metadata.json and weights.bin in the directory or a checkpoint subdirectory."
    throw CLIError("No valid unified checkpoint at '\(dir.path)'. \(detail) Restore a complete local checkpoint.")
}

func loadChatCheckpoint(directory: String?) throws -> LoadedCheckpoint {
    let defaults = [
        "Checkpoints/phase28_production_delta_10m",
        "Checkpoints/phase27_dialogue_consolidation",
        "Checkpoints/phase26_production_10m",
        "Checkpoints/phase25_unified_10m",
        "Checkpoints/phase25_improved_874k",
        "Checkpoints/phase24_sustained_production",
        "Checkpoints/local_quickstart"
    ]
    let paths = directory.map { [$0] } ?? defaults.filter { FileManager.default.fileExists(atPath: $0) }
    var failure: String?
    for path in paths {
        do {
            return try loadUnifiedModelForInference(from: URL(fileURLWithPath: path))
        } catch {
            failure = failure ?? error.localizedDescription
        }
    }
    throw CLIError("""
    \(failure ?? "No unified checkpoint found under Checkpoints/.")
    Trained checkpoints are excluded from Git. Use 'pfcli chat --checkpoint-dir <path>' with your local model.
    For an offline demo, run these commands from the repository root (README section 6.1):
      swift run -c release pfcli train-sustained --model PFUnifiedNeuralArchitectureV1 --max-steps 30 --duration-seconds 30 --corpus-dir Datasets/local_quickstart_corpus --checkpoint-dir Checkpoints/local_quickstart --offline
      swift run -c release pfcli chat --checkpoint-dir Checkpoints/local_quickstart/latest
    """)
}
