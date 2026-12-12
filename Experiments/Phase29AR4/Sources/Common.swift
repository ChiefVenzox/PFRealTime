import Foundation
import CryptoKit
import Darwin
import Metal
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

let r4Directory = URL(fileURLWithPath: "Experiments/Phase29AR4")
let r4V2Source = URL(fileURLWithPath: "Checkpoints/phase26_fp32_completion_20261207/latest")

struct R4Error: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

func r4Write(_ object: [String: Any], _ filename: String) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: r4Directory.appendingPathComponent(filename), options: .atomic)
}

func r4Read(_ filename: String) throws -> [String: Any] {
    let data = try Data(contentsOf: r4Directory.appendingPathComponent(filename))
    guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        throw R4Error("Invalid JSON: \(filename)")
    }
    return value
}

func r4Norm(_ x: MLXArray) -> Double {
    eval(x)
    return sqrt(x.asArray(Float.self).reduce(0.0) { $0 + Double($1) * Double($1) })
}

func r4SHA(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

func r4Wilson(_ hits: Int, _ total: Int) -> [String: Double] {
    guard total > 0 else { return ["lower": 0, "upper": 1] }
    let z = 1.959963984540054, n = Double(total), p = Double(hits) / Double(total)
    let denom = 1 + z*z/n
    let center = (p + z*z/(2*n))/denom
    let radius = z * sqrt(p*(1-p)/n + z*z/(4*n*n))/denom
    return ["lower": max(0, center-radius), "upper": min(1, center+radius)]
}

struct R4Random {
    private var state: UInt64
    init(_ seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
    mutating func pick(_ n: Int) -> Int { Int(next() % UInt64(n)) }
}

final class R4StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func request() { lock.lock(); value = true; lock.unlock() }
    var requested: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

func r4Memory() -> [String: Any] {
    var value: [String: Any] = ["peakRSSBytes": MemoryTracker.peakResidentMemoryBytes(),
                               "physicalMemoryBytes": ProcessInfo.processInfo.physicalMemory]
    if let device = MTLCreateSystemDefaultDevice() {
        value["metalCurrentAllocatedBytes"] = device.currentAllocatedSize
        value["metalRecommendedWorkingSetBytes"] = device.recommendedMaxWorkingSetSize
    }
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/memory_pressure")
    process.arguments = ["-Q"]
    let pipe = Pipe()
    process.standardOutput = pipe
    if (try? process.run()) != nil {
        process.waitUntilExit()
        let output = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        if let line = output.components(separatedBy: .newlines).first(where: { $0.contains("System-wide memory free percentage:") }),
           let raw = line.split(separator: ":").last,
           let percent = Double(raw.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "%", with: "")) {
            value["systemFreePercent"] = percent
        }
    }
    return value
}
