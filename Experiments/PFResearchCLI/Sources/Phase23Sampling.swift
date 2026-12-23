import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

public func runPhase23Sampling() {
    print("===================================================================")
    print(" PFRealTime — Phase 23: Emergent Linguistic Sampling Battery")
    print(" 20 Prompt Targets (10 English + 10 Turkish) | Checkpoint Evaluation")
    print("===================================================================\n")

    let model = PFUnifiedNeuralArchitectureV1()
    var ckptDir = URL(fileURLWithPath: "Checkpoints/phase23_checkpoint")
    if !FileManager.default.fileExists(atPath: ckptDir.appendingPathComponent("phase23_weights.bin").path) {
        ckptDir = URL(fileURLWithPath: "Checkpoints/phase22_checkpoint")
    }

    let weightsPath = ckptDir.appendingPathComponent("phase23_weights.bin").path
    let fallbackWeightsPath = ckptDir.appendingPathComponent("phase22_weights.bin").path
    let finalPath = FileManager.default.fileExists(atPath: weightsPath) ? weightsPath : fallbackWeightsPath

    if let wData = try? Data(contentsOf: URL(fileURLWithPath: finalPath)),
       let pDict = try? PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]] {
        var newP = model.parameters
        for (k, arr) in pDict {
            if let ex = newP[k] { newP[k] = MLXArray(arr).reshaped(ex.shape) }
        }
        model.parameters = newP
        print("Restored weights from: \(finalPath)\n")
    } else {
        print("Notice: No saved checkpoint found at \(ckptDir.path). Sampling with initialized weights.\n")
    }

    let bench = PFLinguisticEmergenceBenchmark()
    let report = bench.evaluateModel(model: model, checkpointPath: ckptDir.path, generationLength: 48)

    print(report.summary)
    print("\nDetailed Generations:")
    for eval in report.evaluations {
        print("-------------------------------------------------------------------")
        print("[\(eval.id)] [\(eval.language)] Prompt: \"\(eval.promptText)\"")
        print("  • Greedy:     \"\(eval.greedyGeneration.replacingOccurrences(of: "\n", with: " "))\"")
        print("  • Stochastic: \"\(eval.stochasticGeneration.replacingOccurrences(of: "\n", with: " "))\"")
        print("  • Printable: \(String(format: "%.1f%%", eval.printableRatio * 100)) | Nulls: \(eval.nullByteCount) | UTF-8: \(eval.utf8Valid ? "Clean" : "Invalid")")
        print("  • Subword Fragments: [\(eval.wordFragmentsFound.joined(separator: ", "))]")
        print("  • Complete Words:    [\(eval.completeWordsFound.joined(separator: ", "))]")
    }
}
