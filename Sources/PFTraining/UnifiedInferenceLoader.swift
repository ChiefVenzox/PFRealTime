import Foundation
import MLX
import PFNeural

public func loadUnifiedModelForInference(from dir: URL) -> (model: PFUnifiedArchitectureModeling, resolvedPath: String, step: Int, supervisedBytes: Int) {
    let fm = FileManager.default
    let candidates = [
        dir.appendingPathComponent("best_combined_validation"),
        dir.appendingPathComponent("best_factual_validation"),
        dir.appendingPathComponent("best_dialogue_validation"),
        dir.appendingPathComponent("best_validation"),
        dir.appendingPathComponent("best_general_validation"),
        dir.appendingPathComponent("latest"),
        dir.appendingPathComponent("graceful_shutdown"),
        dir
    ]

    for c in candidates {
        let mURL = c.appendingPathComponent("metadata.json")
        let wURL = c.appendingPathComponent("weights.bin")
        if fm.fileExists(atPath: mURL.path) && fm.fileExists(atPath: wURL.path),
           let mData = try? Data(contentsOf: mURL),
           let jsonMeta = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
           let archStr = jsonMeta["architecture"] as? String,
           archStr == "PFUnifiedNeuralArchitectureV3-10M-Delta" {
            let v3 = PFUnifiedNeuralArchitectureV3_10M_Delta()
            if let loaded = v3.loadCheckpointBundle(from: c) {
                return (v3, c.path, loaded.step, loaded.cumulativeBytes)
            }
        }
        if fm.fileExists(atPath: mURL.path) && fm.fileExists(atPath: wURL.path),
           let mData = try? Data(contentsOf: mURL),
           let wData = try? Data(contentsOf: wURL),
           let pDict = try? PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] {
            if let meta26 = try? JSONDecoder().decode(Phase26CheckpointMetadata.self, from: mData) {
                let model: PFUnifiedArchitectureModeling = (meta26.architecture == "PFUnifiedNeuralArchitectureV2-10M")
                    ? PFUnifiedNeuralArchitectureV2_10M()
                    : PFUnifiedNeuralArchitectureV1()
                var newP = model.parameters
                for (k, arr) in pDict {
                    if let ex = newP[k], ex.size == arr.count {
                        newP[k] = MLXArray(arr).reshaped(ex.shape)
                    }
                }
                eval(Array(newP.values))
                model.parameters = newP
                return (model, c.path, meta26.globalStep, meta26.cumulativeSupervisedBytes)
            }
            if let json27 = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
               let arch = json27["architecture"] as? String {
                let model: PFUnifiedArchitectureModeling
                if arch == "PFUnifiedNeuralArchitectureV2-10M-DeltaExperimental" {
                    model = PFUnifiedNeuralArchitectureV2_DeltaExperimental()
                } else if arch == "PFUnifiedNeuralArchitectureV2-10M" {
                    model = PFUnifiedNeuralArchitectureV2_10M()
                } else {
                    model = PFUnifiedNeuralArchitectureV1()
                }
                var newP = model.parameters
                for (k, arr) in pDict {
                    if let ex = newP[k], ex.size == arr.count {
                        newP[k] = MLXArray(arr).reshaped(ex.shape)
                    }
                }
                eval(Array(newP.values))
                model.parameters = newP
                let step = json27["globalStep"] as? Int ?? (json27["step"] as? Int ?? 0)
                let supB = json27["cumulativeSupervisedBytes"] as? Int ?? 0
                return (model, c.path, step, supB)
            }
            if let meta25 = try? JSONDecoder().decode(Phase25CompleteCheckpointMetadata.self, from: mData) {
                let model: PFUnifiedArchitectureModeling = (meta25.architecture == "PFUnifiedNeuralArchitectureV2-10M")
                    ? PFUnifiedNeuralArchitectureV2_10M()
                    : PFUnifiedNeuralArchitectureV1()
                var newP = model.parameters
                for (k, arr) in pDict {
                    if let ex = newP[k], ex.size == arr.count {
                        newP[k] = MLXArray(arr).reshaped(ex.shape)
                    }
                }
                eval(Array(newP.values))
                model.parameters = newP
                return (model, c.path, meta25.step, meta25.cumulativeSupervisedBytes)
            }
        }
    }

    // Legacy Phase 24 checkpoint fallback
    for pfx in ["phase24", "phase23", "phase22", "phase21"] {
        let mURL = dir.appendingPathComponent("\(pfx)_metadata.json")
        let wURL = dir.appendingPathComponent("\(pfx)_weights.bin")
        if fm.fileExists(atPath: mURL.path) && fm.fileExists(atPath: wURL.path),
           let mData = try? Data(contentsOf: mURL),
           let json = try? JSONSerialization.jsonObject(with: mData) as? [String: Any],
           let wData = try? Data(contentsOf: wURL),
           let pDict = try? PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] {
            let model = PFUnifiedNeuralArchitectureV1()
            var newP = model.parameters
            for (k, arr) in pDict {
                if let ex = newP[k], ex.size == arr.count {
                    newP[k] = MLXArray(arr).reshaped(ex.shape)
                }
            }
            eval(Array(newP.values))
            model.parameters = newP
            let step = json["step"] as? Int ?? 0
            let bytes = json["processedBytes"] as? Int ?? 0
            return (model, dir.path, step, bytes)
        }
    }

    print("FATAL ERROR: Could not find valid unified checkpoint at \(dir.path)")
    exit(1)
}
