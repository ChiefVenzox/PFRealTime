import Foundation
import CryptoKit
import Metal
import MLX
import MLXRandom
import PFByteEngine
import PFCore
import PFNeural
import PFTraining

let auditDirectory = URL(fileURLWithPath: "Experiments/IntegrationRegressionAudit")

struct AuditError: Error, CustomStringConvertible {
    let description: String
    init(_ value: String) { description = value }
}

func auditWrite(_ object: [String: Any], to name: String) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: auditDirectory.appendingPathComponent(name), options: .atomic)
}

func auditSHA(_ data: Data) -> String {
    CryptoKit.SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func floatData(_ values: [Float]) -> Data {
    values.withUnsafeBufferPointer { Data(buffer: $0) }
}

func tensorSHA(_ tensor: MLXArray) -> String {
    eval(tensor)
    return auditSHA(floatData(tensor.asArray(Float.self)))
}

func auditMemory() -> [String: Any] {
    var result: [String: Any] = ["peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
                                 "physicalMemoryBytes": ProcessInfo.processInfo.physicalMemory]
    if let device = MTLCreateSystemDefaultDevice() {
        result["metalAllocatedBytes"] = device.currentAllocatedSize
        result["metalRecommendedWorkingSetBytes"] = device.recommendedMaxWorkingSetSize
    }
    return result
}

func auditLoadModel(_ directory: URL, seed: UInt64) throws -> (PFUnifiedNeuralArchitectureV3_10M_Delta,
                                                             (step: Int, cumulativeBytes: Int, weightsSHA256: String, optimizerData: Data?)) {
    MLXRandom.seed(seed)
    let model = PFUnifiedNeuralArchitectureV3_10M_Delta()
    guard let loaded = model.loadCheckpointBundle(from: directory) else {
        throw AuditError("V3 loader rejected \(directory.path)")
    }
    return (model, loaded)
}

func auditArray(_ values: [Int32]) -> MLXArray {
    MLXArray(values).reshaped([1, values.count])
}

func auditMax(_ a: [Float], _ b: [Float]) -> Double {
    zip(a,b).map { abs(Double($0)-Double($1)) }.max() ?? 0
}
