import Foundation

let fm = FileManager.default
let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let manifest = root.appendingPathComponent("Experiments/Phase28AR1/semantic_manifest.json")
for arm in ["A", "B", "C", "D"] {
    let reportURL = root.appendingPathComponent("Experiments/Phase29/training_\(arm).json")
    let report = try JSONSerialization.jsonObject(with: Data(contentsOf: reportURL)) as! [String: Any]
    let directory = root.appendingPathComponent("Checkpoints/phase29_research/\(arm)/latest")
    let destination = directory.appendingPathComponent("dataset_manifest.json")
    if !fm.fileExists(atPath: destination.path) { try fm.copyItem(at: manifest, to: destination) }
    let config: [String: Any] = [
        "arm": arm, "seed": report["seed"]!, "steps": report["steps"]!,
        "optimizer": report["optimizer"]!, "learningRate": report["learningRate"]!,
        "clipNorm": report["clipNorm"]!, "lambdaContext": report["lambdaContext"]!,
        "lambdaRobustness": report["lambdaRobustness"]!, "lambdaRetention": report["lambdaRetention"]!
    ]
    let data = try JSONSerialization.data(withJSONObject: config, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: directory.appendingPathComponent("experiment_config.json"), options: .atomic)
    print("Sealed research metadata: \(arm)")
}
