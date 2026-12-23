import Foundation
import MLX
import PFCore
import PFNeural

/// GPU-resident scalar metrics captured at the end of a fused training step.
/// All `MLXArray` fields are evaluated during the step's single batched `eval(...)`
/// without triggering any `.item(Float.self)` host readback until explicitly flushed.
public struct DeferredStepMetrics: @unchecked Sendable {
    public let step: Int
    public let learningRate: Float
    public let processedBytes: Int
    public let lossTensor: MLXArray
    public let gradNormTensor: MLXArray
    public let updateNormTensor: MLXArray?
    public let finiteMaskTensor: MLXArray
    public let stepDurationMs: Double

    public init(
        step: Int,
        learningRate: Float,
        processedBytes: Int,
        lossTensor: MLXArray,
        gradNormTensor: MLXArray,
        updateNormTensor: MLXArray? = nil,
        finiteMaskTensor: MLXArray,
        stepDurationMs: Double = 0.0
    ) {
        self.step = step
        self.learningRate = learningRate
        self.processedBytes = processedBytes
        self.lossTensor = lossTensor
        self.gradNormTensor = gradNormTensor
        self.updateNormTensor = updateNormTensor
        self.finiteMaskTensor = finiteMaskTensor
        self.stepDurationMs = stepDurationMs
    }

    /// Synchronously materializes scalar telemetry on the host.
    public func readHostScalars() -> HostStepTelemetry {
        let lossVal = lossTensor.item(Float.self)
        let gradNormVal = gradNormTensor.item(Float.self)
        let updateNormVal = updateNormTensor?.item(Float.self)
        let isFiniteVal = finiteMaskTensor.item(Bool.self)
        return HostStepTelemetry(
            step: step,
            loss: lossVal,
            gradNorm: gradNormVal,
            updateNorm: updateNormVal,
            learningRate: learningRate,
            processedBytes: processedBytes,
            isFinite: isFiniteVal,
            stepDurationMs: stepDurationMs
        )
    }
}

/// Host-materialized scalar telemetry produced by flushing `DeferredStepMetrics`.
public struct HostStepTelemetry: Sendable {
    public let step: Int
    public let loss: Float
    public let gradNorm: Float
    public let updateNorm: Float?
    public let learningRate: Float
    public let processedBytes: Int
    public let isFinite: Bool
    public let stepDurationMs: Double

    public init(
        step: Int,
        loss: Float,
        gradNorm: Float,
        updateNorm: Float?,
        learningRate: Float,
        processedBytes: Int,
        isFinite: Bool,
        stepDurationMs: Double
    ) {
        self.step = step
        self.loss = loss
        self.gradNorm = gradNorm
        self.updateNorm = updateNorm
        self.learningRate = learningRate
        self.processedBytes = processedBytes
        self.isFinite = isFinite
        self.stepDurationMs = stepDurationMs
    }
}

/// Bounded accumulator of GPU-resident `DeferredStepMetrics` that defers `.item(Float.self)`
/// host readbacks until a logging, validation, checkpoint, or capacity-bound flush occurs.
public final class DeferredTelemetryBuffer: @unchecked Sendable {
    /// Hard upper bound on buffered scalar entries to prevent unbounded MLX graph/tensor retention.
    public static let hardMaxBufferedSteps: Int = 32

    public let maxBufferedSteps: Int
    private var pending: [DeferredStepMetrics] = []
    public private(set) var totalFlushCount: Int = 0
    public private(set) var totalHostReadbackCount: Int = 0

    public init(maxBufferedSteps: Int = 32) {
        self.maxBufferedSteps = max(1, min(Self.hardMaxBufferedSteps, maxBufferedSteps))
        self.pending.reserveCapacity(self.maxBufferedSteps)
    }

    public var pendingCount: Int {
        pending.count
    }

    public var isFull: Bool {
        pending.count >= maxBufferedSteps
    }

    /// Appends an evaluated GPU metric record without triggering any host readback.
    public func append(_ metrics: DeferredStepMetrics) {
        pending.append(metrics)
    }

    /// Flushes all buffered metrics in one batched host transfer and clears the buffer.
    @discardableResult
    public func flush() -> [HostStepTelemetry] {
        guard !pending.isEmpty else { return [] }

        // Ensure all buffered scalar tensors are evaluated in one batch before host transfer.
        var scalarsToEval: [MLXArray] = []
        scalarsToEval.reserveCapacity(pending.count * 4)
        for item in pending {
            scalarsToEval.append(item.lossTensor)
            scalarsToEval.append(item.gradNormTensor)
            scalarsToEval.append(item.finiteMaskTensor)
            if let u = item.updateNormTensor {
                scalarsToEval.append(u)
            }
        }
        eval(scalarsToEval)

        var results: [HostStepTelemetry] = []
        results.reserveCapacity(pending.count)
        for item in pending {
            let host = item.readHostScalars()
            totalHostReadbackCount += (item.updateNormTensor != nil ? 4 : 3)
            results.append(host)
        }
        totalFlushCount += 1
        pending.removeAll(keepingCapacity: true)
        return results
    }
}

/// Optimizer backend supported by `TrainingStepPipeline`.
public enum FusedStepOptimizer: @unchecked Sendable {
    case adamW(AdamWOptimizer)
    case metalV2(PFMetalOptimizerV2)
}

/// Output of a single fused GPU training step executed by `TrainingStepPipeline`.
public struct FusedStepOutput: @unchecked Sendable {
    public let updatedParameters: [String: MLXArray]
    public let evaluatedStates: [MLXArray]
    public let metrics: DeferredStepMetrics
    public let evalCallCount: Int
    public let hostReadbackCount: Int
}

/// Shared lazy-graph training step pipeline that fuses:
/// 1. GPU-resident gradient norm + clipping (`GradientEngine.clipGradientsGPU`),
/// 2. GPU-resident finiteness mask (`isFinite(loss) && isFinite(globalNorm)`),
/// 3. Lazy optimizer update graph (`AdamWOptimizer` or `PFMetalOptimizerV2`) guarded by `MLX.where`,
/// 4. Optional GPU-resident parameter update norm (`GradientEngine.computeUpdateNormGPU`),
/// 5. Optional recurrent state detachment & finite-mask guarding, and
/// 6. A single batched step-end `eval(...)` with zero `.item(Float.self)` host readbacks.
public struct TrainingStepPipeline: Sendable {
    public init() {}

    /// Executes one fused lazy training step with exactly one step-end `eval(...)` and zero host readbacks.
    public static func executeStep(
        parameters: [String: MLXArray],
        gradients: [String: MLXArray],
        lossTensor: MLXArray,
        optimizer: FusedStepOptimizer,
        maxGradNorm: Float,
        stepIndex: Int,
        learningRate: Float,
        processedBytes: Int = 0,
        computeUpdateNorm: Bool = false,
        nextStates: [MLXArray] = [],
        previousStates: [MLXArray]? = nil
    ) -> FusedStepOutput {
        let t0 = DispatchTime.now().uptimeNanoseconds

        // 1. GPU-resident gradient norm & clipping (zero host syncs)
        let (clippedGrads, globalNormTensor) = GradientEngine.clipGradientsGPU(
            gradients,
            maxNorm: maxGradNorm,
            finiteGuard: true
        )

        // 2. GPU-resident finite guard mask: isFinite(loss) && isFinite(globalNorm)
        let finiteMask = GradientEngine.finiteMask(loss: lossTensor, globalNorm: globalNormTensor)

        // 3. Lazy optimizer update graph (zero evals, zero host syncs)
        var tensorsToEval: [MLXArray] = []
        let updatedParams: [String: MLXArray]

        switch optimizer {
        case .adamW(let opt):
            opt.learningRate = learningRate
            let (newP, newM, newV) = opt.buildUpdateGraph(
                parameters: parameters,
                gradients: clippedGrads,
                finiteGuard: finiteMask
            )
            updatedParams = newP
            tensorsToEval.reserveCapacity(
                newP.count + newM.count + newV.count + opt.auxiliaryStateTensors.count + nextStates.count + 4
            )
            tensorsToEval.append(contentsOf: newP.values)
            tensorsToEval.append(contentsOf: newM.values)
            tensorsToEval.append(contentsOf: newV.values)
            tensorsToEval.append(contentsOf: opt.auxiliaryStateTensors)

        case .metalV2(let opt):
            opt.learningRate = learningRate
            let (newP, _, optTensors) = opt.buildUpdateGraph(
                parameters: parameters,
                gradients: clippedGrads,
                finiteGuard: finiteMask
            )
            updatedParams = newP
            tensorsToEval.reserveCapacity(optTensors.count + nextStates.count + 4)
            tensorsToEval.append(contentsOf: optTensors)
        }

        // 4. Optional GPU-resident parameter update norm
        let updateNormTensor: MLXArray?
        if computeUpdateNorm {
            let uNorm = GradientEngine.computeUpdateNormGPU(oldParams: parameters, newParams: updatedParams)
            updateNormTensor = uNorm
            tensorsToEval.append(uNorm)
        } else {
            updateNormTensor = nil
        }

        // 5. Detach & optionally finite-guard recurrent states in the same lazy graph
        var detachedStates: [MLXArray] = []
        detachedStates.reserveCapacity(nextStates.count)
        for (idx, st) in nextStates.enumerated() {
            let detached = stopGradient(st)
            if let prevList = previousStates, idx < prevList.count {
                let guarded = MLX.where(finiteMask, detached, prevList[idx])
                detachedStates.append(guarded)
                tensorsToEval.append(guarded)
            } else {
                detachedStates.append(detached)
                tensorsToEval.append(detached)
            }
        }

        // 6. Include scalar telemetry tensors in the single step-end eval so graphs are released
        tensorsToEval.append(lossTensor)
        tensorsToEval.append(globalNormTensor)
        tensorsToEval.append(finiteMask)

        // Single batched step-end eval (0 host .item() readbacks)
        eval(tensorsToEval)

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        let metrics = DeferredStepMetrics(
            step: stepIndex,
            learningRate: learningRate,
            processedBytes: processedBytes,
            lossTensor: lossTensor,
            gradNormTensor: globalNormTensor,
            updateNormTensor: updateNormTensor,
            finiteMaskTensor: finiteMask,
            stepDurationMs: elapsedMs
        )

        return FusedStepOutput(
            updatedParameters: updatedParams,
            evaluatedStates: detachedStates,
            metrics: metrics,
            evalCallCount: 1,
            hostReadbackCount: 0
        )
    }
}
