import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFRuntime

public struct BenchmarkResults: Sendable {
    public let eventCodecMicros: Float
    public let stateUpdateP50Ms: Float
    public let stateUpdateP95Ms: Float
    public let stateUpdateP99Ms: Float
    public let ttfbMs: Float
    public let throughputBytesPerSec: Float
    public let persistentStateBytes: Int
    public let modelParameterCount: Int
    public let modelMemoryBytes: Int
}

public final class BenchmarkRunner: @unchecked Sendable {
    public init() {}

    /// Runs all latency, throughput, and memory benchmarks for a given model profile.
    public func runBenchmarks(
        profile: ModelProfile = .micro,
        iterations: Int = 100
    ) -> BenchmarkResults {
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif

        // 1. Binary Event Codec benchmark
        let event = InputEvent(timestamp: 123456789, inputType: .rawByte, inputValue: 65)
        let codecStart = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<10_000 {
            let bytes = event.serialize()
            _ = InputEvent.deserialize(from: bytes)
        }
        let codecEnd = DispatchTime.now().uptimeNanoseconds
        let codecMicros = Float(codecEnd - codecStart) / (10_000.0 * 1000.0)

        // 2. State transition latency benchmark
        let model = PFRealTimeModel(profile: profile, temporalEnabled: true)
        var state = model.createInitialState()

        // Warm up
        for i in 0..<10 {
            let out = model.forwardStep(token: 65 + i, timestamp: UInt64(i * 1000), state: &state)
            eval(out, state.state)
        }

        var latenciesMs = [Float]()
        latenciesMs.reserveCapacity(iterations)

        for i in 0..<iterations {
            let start = DispatchTime.now().uptimeNanoseconds
            let out = model.forwardStep(token: 65 + (i % 26), timestamp: UInt64((i + 10) * 1000), state: &state)
            eval(out, state.state)
            let end = DispatchTime.now().uptimeNanoseconds
            let ms = Float(end - start) / 1_000_000.0
            latenciesMs.append(ms)
        }

        latenciesMs.sort()
        let p50 = latenciesMs[Int(Float(iterations) * 0.50)]
        let p95 = latenciesMs[Int(Float(iterations) * 0.95)]
        let p99 = latenciesMs[Int(Float(iterations) * 0.99)]

        // 3. Time to First Byte (TTFB) benchmark
        let engine = InferenceEngine(model: model)
        engine.ingest(text: "Hello, prompt for benchmark!")

        let ttfbStart = DispatchTime.now().uptimeNanoseconds
        var ttfbRecorded: Float = 0.0
        var firstByteEmitted = false

        _ = engine.generate(config: InferenceConfiguration(maxOutputBytes: 1)) { _ in
            if !firstByteEmitted {
                let now = DispatchTime.now().uptimeNanoseconds
                ttfbRecorded = Float(now - ttfbStart) / 1_000_000.0
                firstByteEmitted = true
            }
            return false // Stop after 1st byte
        }

        // 4. Autoregressive throughput benchmark (bytes / sec)
        let genCount = 50
        let genStart = DispatchTime.now().uptimeNanoseconds
        _ = engine.generate(config: InferenceConfiguration(maxOutputBytes: genCount, eosTokenId: 9999))
        let genEnd = DispatchTime.now().uptimeNanoseconds
        let genTotalSec = Float(genEnd - genStart) / 1_000_000_000.0
        let throughput = Float(genCount) / max(genTotalSec, 0.0001)

        return BenchmarkResults(
            eventCodecMicros: codecMicros,
            stateUpdateP50Ms: p50,
            stateUpdateP95Ms: p95,
            stateUpdateP99Ms: p99,
            ttfbMs: ttfbRecorded,
            throughputBytesPerSec: throughput,
            persistentStateBytes: state.memoryFootprintBytes,
            modelParameterCount: model.trainableParameterCount,
            modelMemoryBytes: model.parameterMemoryFootprintBytes
        )
    }
}
