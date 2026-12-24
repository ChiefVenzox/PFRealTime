import Foundation
import PFTraining

extension DatasetEngine {
    func loadCLIDataset(atPath path: String, valSplit: Float, customPath: Bool = false) throws {
        do {
            try loadFile(atPath: path, valSplit: valSplit)
            guard !documents.isEmpty else { throw CLIError("No non-empty UTF-8 documents found.") }
        } catch {
            let hint = customPath
                ? "Use --dataset <readable UTF-8 file>, e.g. --dataset Datasets/controlled_10kb.txt."
                : "Run from the repository root and prepare the file as described in Datasets/README.md."
            throw CLIError("Cannot load dataset '\(path)': \(error.localizedDescription) \(hint)")
        }
    }
}
