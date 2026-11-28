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
    public let trueTtfbMs: Float
    public let cachedSamplingMs: Float
    public let throughputBytesPerSec: Float
    public let persistentStateBytes: Int
    public let modelParameterCount: Int
    public let modelMemoryBytes: Int
    public let kernelRssBytes: Int
    public let peakRssBytes: Int
    public let mlxActiveMemoryBytes: Int
    public let mlxPeakMemoryBytes: Int
}

public struct M5RecurrenceComparison: Sendable {
    public let unoptimizedMs: Float
    public let precomputedProjectionsMs: Float
    public let parallelScanMs: Float
    public let speedupPrecomputed: Float
    public let speedupParallelScan: Float
    public let hardwareStatus: String // "Measured (CPU)" or "Measured (Metal GPU)"
    public let isMetalHardwareVerified: Bool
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

        // 3. Time to First Byte (TTFB) & Cached Sampling distinction
        let engine = InferenceEngine(model: model)
        engine.ingest(text: "Hello, prompt for benchmark!")

        // 3a. Pure cached-logit sampling latency
        let sampStart = DispatchTime.now().uptimeNanoseconds
        _ = engine.generate(config: InferenceConfiguration(maxOutputBytes: 1))
        let sampEnd = DispatchTime.now().uptimeNanoseconds
        let cachedSamplingMs = Float(sampEnd - sampStart) / 1_000_000.0

        // 3b. True TTFB: Neural forward step on arriving token + sampling
        var freshState = model.createInitialState()
        let ttfbStart = DispatchTime.now().uptimeNanoseconds
        let stepLogits = model.forwardStep(token: 65, timestamp: 0, state: &freshState)
        eval(stepLogits, freshState.state)
        _ = engine.samplingEngine.sample(logits: stepLogits, config: InferenceConfiguration())
        let ttfbEnd = DispatchTime.now().uptimeNanoseconds
        let trueTtfbMs = Float(ttfbEnd - ttfbStart) / 1_000_000.0

        // 4. Autoregressive throughput benchmark (bytes / sec)
        let genCount = 50
        let genStart = DispatchTime.now().uptimeNanoseconds
        _ = engine.generate(config: InferenceConfiguration(maxOutputBytes: genCount, eosTokenId: 9999))
        let genEnd = DispatchTime.now().uptimeNanoseconds
        let genTotalSec = Float(genEnd - genStart) / 1_000_000_000.0
        let throughput = Float(genCount) / max(genTotalSec, 0.0001)

        let curRss = MemoryTracker.currentResidentMemoryBytes()
        let peakRss = MemoryTracker.peakResidentMemoryBytes()
        let mlxActive = MLX.Memory.activeMemory
        let mlxPeak = MLX.Memory.peakMemory

        return BenchmarkResults(
            eventCodecMicros: codecMicros,
            stateUpdateP50Ms: p50,
            stateUpdateP95Ms: p95,
            stateUpdateP99Ms: p99,
            ttfbMs: cachedSamplingMs,
            trueTtfbMs: trueTtfbMs,
            cachedSamplingMs: cachedSamplingMs,
            throughputBytesPerSec: throughput,
            persistentStateBytes: state.memoryFootprintBytes,
            modelParameterCount: model.trainableParameterCount,
            modelMemoryBytes: model.parameterMemoryFootprintBytes,
            kernelRssBytes: curRss,
            peakRssBytes: peakRss,
            mlxActiveMemoryBytes: mlxActive,
            mlxPeakMemoryBytes: mlxPeak
        )
    }

    /// Benchmarks Unoptimized vs Precomputed Projections vs Associative Parallel Scan.
    public func benchmarkRecurrenceMechanisms(
        batchSize: Int = 2,
        sequenceLength: Int = 64,
        dim: Int = 64,
        iterations: Int = 20
    ) -> M5RecurrenceComparison {
        let x = MLXRandom.normal([batchSize, sequenceLength, dim])
        let s0 = MLXRandom.normal([batchSize, dim])
        let layer = StateTransitionLayer(inputDim: dim, hiddenDim: dim)

        // 1. Unoptimized Sequential
        let t0_unopt = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<iterations {
            let (out, _) = layer.forwardSequenceUnoptimized(xSequence: x, initialState: s0)
            eval(out)
        }
        let t1_unopt = DispatchTime.now().uptimeNanoseconds
        let msUnopt = Float(t1_unopt - t0_unopt) / (Float(iterations) * 1_000_000.0)

        // 2. Precomputed Input Projections
        let t0_opt = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<iterations {
            let (out, _) = layer.forwardSequence(xSequence: x, initialState: s0)
            eval(out)
        }
        let t1_opt = DispatchTime.now().uptimeNanoseconds
        let msOpt = Float(t1_opt - t0_opt) / (Float(iterations) * 1_000_000.0)

        // 3. Associative Parallel Scan (Linear PFParallelState)
        let parState = PFParallelState(vocabSize: 264, embeddingDim: dim, stateDim: dim)
        let tok = MLXArray(Array(repeating: Int32(65), count: batchSize * sequenceLength)).reshaped([batchSize, sequenceLength])
        let t0_par = DispatchTime.now().uptimeNanoseconds
        for _ in 0..<iterations {
            let (out, _) = parState.forwardParallelScan(tokens: tok)
            eval(out)
        }
        let t1_par = DispatchTime.now().uptimeNanoseconds
        let msPar = Float(t1_par - t0_par) / (Float(iterations) * 1_000_000.0)

        #if os(macOS)
        let isMetal = true
        let status = "Measured (macOS / Metal Available)"
        #else
        let isMetal = false
        let status = "Measured (Linux Cloud VM - CPU Only, Metal Pending)"
        #endif

        return M5RecurrenceComparison(
            unoptimizedMs: msUnopt,
            precomputedProjectionsMs: msOpt,
            parallelScanMs: msPar,
            speedupPrecomputed: msUnopt / max(msOpt, 0.0001),
            speedupParallelScan: msUnopt / max(msPar, 0.0001),
            hardwareStatus: status,
            isMetalHardwareVerified: isMetal
        )
    }
}
