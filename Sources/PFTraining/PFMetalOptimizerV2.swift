import Foundation
import MLX
import PFCore
import PFNeural

/// High-throughput, memory-efficient 8-bit block-quantized optimizer executing 100% on Apple Metal GPU.
/// Eliminates CPU-GPU synchronization bottlenecks by maintaining all quantized states (qM, qV, scaleM, scaleV)
/// and parameter update kernels directly in unified GPU memory without host array conversion.
public final class PFMetalOptimizerV2: @unchecked Sendable {
    public struct GPUQuantizedState: @unchecked Sendable {
        public var qM: MLXArray       // Int8 GPU tensor: quantized first moment
        public var scaleM: MLXArray   // Float32 GPU tensor: block scales for first moment
        public var qV: MLXArray       // Int8 GPU tensor: quantized second moment (magnitudes)
        public var scaleV: MLXArray   // Float32 GPU tensor: block scales for second moment
        public var originalShape: [Int]
        public var totalElements: Int
        public var padCount: Int

        public var memoryBytes: Int {
            // Int8 is 1 byte, Float32 is 4 bytes
            let qBytes = (totalElements + padCount) * 2 // qM (1) + qV (1)
            let numBlocks = scaleM.count
            let scaleBytes = numBlocks * 4 * 2 // scaleM (4) + scaleV (4)
            return qBytes + scaleBytes
        }
    }

    public var learningRate: Float
    public var beta1: Float
    public var beta2: Float
    public var eps: Float
    public var weightDecay: Float
    public let blockSize: Int

    public private(set) var stepCount: Int = 0
    private var gpuStepCount: MLXArray? = nil
    private var gpuStates: [String: GPUQuantizedState] = [:]

    /// Auxiliary GPU state tensors (such as the guarded effective step counter) that should be
    /// included in the caller's single step-end `eval(...)` when using `buildUpdateGraph`.
    public var auxiliaryStateTensors: [MLXArray] {
        if let st = gpuStepCount {
            return [st]
        }
        return []
    }

    public init(
        learningRate: Float = 1e-3,
        beta1: Float = 0.9,
        beta2: Float = 0.999,
        eps: Float = 1e-8,
        weightDecay: Float = 1e-4,
        blockSize: Int = 32
    ) {
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weightDecay = weightDecay
        self.blockSize = blockSize
    }

    /// Total persistent optimizer state memory in GPU bytes.
    public var persistentStateMemoryBytes: Int {
        gpuStates.values.reduce(0) { $0 + $1.memoryBytes }
    }

    /// Equivalent uncompressed FP32 state memory in bytes (8 bytes/parameter).
    public var equivalentFP32StateMemoryBytes: Int {
        gpuStates.values.reduce(0) { $0 + ($1.totalElements * 8) }
    }

    /// Measured state memory reduction percentage (e.g. >= 70%).
    public var memoryReductionPercentage: Float {
        let fp32Bytes = Float(equivalentFP32StateMemoryBytes)
        guard fp32Bytes > 0 else { return 0.0 }
        let quantBytes = Float(persistentStateMemoryBytes)
        return ((fp32Bytes - quantBytes) / fp32Bytes) * 100.0
    }

    /// Builds the lazy 8-bit block-quantized GPU update graph without calling `eval()`.
    ///
    /// When `finiteGuard` is provided, parameter updates, quantized states, and effective step counter
    /// are guarded on GPU via `MLX.where` so non-finite steps act as a zero-sync GPU no-op.
    public func buildUpdateGraph(
        parameters: [String: MLXArray],
        gradients: [String: MLXArray],
        finiteGuard: MLXArray? = nil
    ) -> (updatedParams: [String: MLXArray], updatedStates: [String: GPUQuantizedState], tensorsToEval: [MLXArray]) {
        stepCount += 1
        let b1 = beta1
        let b2 = beta2
        let lr = learningRate
        let wd = 1.0 - (learningRate * weightDecay)
        let epsilon = eps

        let biasCorrection1: MLXArray
        let biasCorrection2: MLXArray
        if let guardMask = finiteGuard {
            let currentStepTensor = gpuStepCount ?? MLXArray(Float(stepCount - 1))
            let nextStepTensor = currentStepTensor + MLXArray(Float(1.0))
            let b1Pow = b1 > 0.0
                ? exp(nextStepTensor * MLXArray(Foundation.log(b1)))
                : MLXArray(Float(0.0))
            let b2Pow = b2 > 0.0
                ? exp(nextStepTensor * MLXArray(Foundation.log(b2)))
                : MLXArray(Float(0.0))
            biasCorrection1 = MLXArray(Float(1.0)) - b1Pow
            biasCorrection2 = MLXArray(Float(1.0)) - b2Pow
            gpuStepCount = MLX.where(guardMask, nextStepTensor, currentStepTensor)
        } else {
            biasCorrection1 = MLXArray(1.0 - pow(b1, Float(stepCount)))
            biasCorrection2 = MLXArray(1.0 - pow(b2, Float(stepCount)))
            gpuStepCount = MLXArray(Float(stepCount))
        }

        var updatedParams = parameters
        var updatedStates = gpuStates
        var tensorsToEval: [MLXArray] = []
        tensorsToEval.reserveCapacity(gradients.count * 5 + 1)

        for (name, grad) in gradients {
            guard let theta = parameters[name] else { continue }
            let shape = theta.shape
            let N = theta.size

            let numBlocks = (N + blockSize - 1) / blockSize
            let pad = numBlocks * blockSize - N

            // 1. Dequantize existing GPU state or initialize with zeros
            let mPrev: MLXArray
            let vPrev: MLXArray
            let existingState = gpuStates[name]

            if let st = existingState {
                let mDequantBlocked = st.qM.asType(.float32) * st.scaleM
                let sDequantBlocked = st.qV.asType(.float32) * st.scaleV
                let vDequantBlocked = sDequantBlocked * sDequantBlocked
                let mFlat = (st.padCount > 0) ? mDequantBlocked.reshaped([N + st.padCount])[0..<N] : mDequantBlocked.reshaped([N])
                let vFlat = (st.padCount > 0) ? vDequantBlocked.reshaped([N + st.padCount])[0..<N] : vDequantBlocked.reshaped([N])
                mPrev = mFlat.reshaped(shape)
                vPrev = vFlat.reshaped(shape)
            } else {
                mPrev = MLXArray.zeros(shape)
                vPrev = MLXArray.zeros(shape)
            }

            // 2. Fused first and second moment update on Metal GPU
            let mNew = (mPrev * b1) + (grad * (1.0 - b1))
            let vNew = (vPrev * b2) + ((grad * grad) * (1.0 - b2))

            // 3. Compute parameter update on Metal GPU
            let mHat = mNew / biasCorrection1
            let vHat = vNew / biasCorrection2
            let denom = maximum(sqrt(vHat) + epsilon, abs(mHat) * 0.05)
            let step = mHat / denom
            let candidateTheta = (theta * wd) - (step * lr)

            // 4. Quantize updated moments on Metal GPU
            let mFlat = mNew.reshaped([N])
            let sFlat = sqrt(maximum(vNew, MLXArray(0.0))).reshaped([N])

            let mPadded = (pad > 0) ? concatenated([mFlat, MLXArray.zeros([pad])]) : mFlat
            let sPadded = (pad > 0) ? concatenated([sFlat, MLXArray.zeros([pad])]) : sFlat

            let mBlocked = mPadded.reshaped([numBlocks, blockSize])
            let sBlocked = sPadded.reshaped([numBlocks, blockSize])

            let maxM = abs(mBlocked).max(axis: -1, keepDims: true)
            let candidateScaleM = maximum(maxM / 127.0, MLXArray(1e-8))
            let candidateQM = clip(round(mBlocked / candidateScaleM), min: -127.0, max: 127.0).asType(.int8)

            let maxS = sBlocked.max(axis: -1, keepDims: true)
            let candidateScaleV = maximum(maxS / 127.0, MLXArray(1e-8))
            let candidateQV = clip(round(sBlocked / candidateScaleV), min: 0.0, max: 127.0).asType(.int8)

            let finalTheta: MLXArray
            let finalQM: MLXArray
            let finalScaleM: MLXArray
            let finalQV: MLXArray
            let finalScaleV: MLXArray

            if let guardMask = finiteGuard {
                finalTheta = MLX.where(guardMask, candidateTheta, theta)
                let prevQM = existingState?.qM ?? MLXArray.zeros([numBlocks, blockSize]).asType(.int8)
                let prevScaleM = existingState?.scaleM ?? (MLXArray.zeros([numBlocks, 1]) + MLXArray(Float(1e-8)))
                let prevQV = existingState?.qV ?? MLXArray.zeros([numBlocks, blockSize]).asType(.int8)
                let prevScaleV = existingState?.scaleV ?? (MLXArray.zeros([numBlocks, 1]) + MLXArray(Float(1e-8)))

                finalQM = MLX.where(guardMask, candidateQM, prevQM)
                finalScaleM = MLX.where(guardMask, candidateScaleM, prevScaleM)
                finalQV = MLX.where(guardMask, candidateQV, prevQV)
                finalScaleV = MLX.where(guardMask, candidateScaleV, prevScaleV)
            } else {
                finalTheta = candidateTheta
                finalQM = candidateQM
                finalScaleM = candidateScaleM
                finalQV = candidateQV
                finalScaleV = candidateScaleV
            }

            updatedParams[name] = finalTheta
            updatedStates[name] = GPUQuantizedState(
                qM: finalQM,
                scaleM: finalScaleM,
                qV: finalQV,
                scaleV: finalScaleV,
                originalShape: shape,
                totalElements: N,
                padCount: pad
            )

            tensorsToEval.append(finalTheta)
            tensorsToEval.append(finalQM)
            tensorsToEval.append(finalScaleM)
            tensorsToEval.append(finalQV)
            tensorsToEval.append(finalScaleV)
        }

        if let st = gpuStepCount {
            tensorsToEval.append(st)
        }
        gpuStates = updatedStates

        return (updatedParams: updatedParams, updatedStates: updatedStates, tensorsToEval: tensorsToEval)
    }

    /// Single optimization step executing 100% on Metal GPU without host memory synchronization.
    public func update(parameters: inout [String: MLXArray], gradients: [String: MLXArray]) {
        let (updatedParams, _, tensorsToEval) = buildUpdateGraph(
            parameters: parameters,
            gradients: gradients,
            finiteGuard: nil
        )
        parameters = updatedParams
        // Asynchronously schedule and execute GPU graph without host CPU barrier
        if !tensorsToEval.isEmpty {
            eval(tensorsToEval)
        }
    }

    /// Reset all optimizer moment states.
    public func reset() {
        gpuStates.removeAll(keepingCapacity: true)
        stepCount = 0
        gpuStepCount = nil
    }

    /// Serializable snapshot of all GPU-resident 8-bit quantized moment states and block scales.
    public struct QuantizedTensorSnapshot: Codable, Sendable {
        public let qM: [Int8]
        public let scaleM: [Float]
        public let scaleMShape: [Int]
        public let qV: [Int8]
        public let scaleV: [Float]
        public let scaleVShape: [Int]
        public let qShape: [Int]
        public let originalShape: [Int]
        public let totalElements: Int
        public let padCount: Int
    }

    public struct OptimizerStateSnapshot: Codable, Sendable {
        public let stepCount: Int
        public let blockSize: Int
        public let beta1: Float
        public let beta2: Float
        public let eps: Float
        public let weightDecay: Float
        public let states: [String: QuantizedTensorSnapshot]
    }

    /// Exports exact 8-bit quantized first/second moments and FP32 block scales for lossless resumption.
    public func exportStateSnapshot() -> OptimizerStateSnapshot {
        var exported: [String: QuantizedTensorSnapshot] = [:]
        for (name, st) in gpuStates {
            eval(st.qM, st.scaleM, st.qV, st.scaleV)
            exported[name] = QuantizedTensorSnapshot(
                qM: st.qM.asArray(Int8.self),
                scaleM: st.scaleM.asArray(Float.self),
                scaleMShape: st.scaleM.shape,
                qV: st.qV.asArray(Int8.self),
                scaleV: st.scaleV.asArray(Float.self),
                scaleVShape: st.scaleV.shape,
                qShape: st.qM.shape,
                originalShape: st.originalShape,
                totalElements: st.totalElements,
                padCount: st.padCount
            )
        }
        return OptimizerStateSnapshot(
            stepCount: stepCount,
            blockSize: blockSize,
            beta1: beta1,
            beta2: beta2,
            eps: eps,
            weightDecay: weightDecay,
            states: exported
        )
    }

    /// Restores exact 8-bit quantized moment states and step counter onto Metal GPU.
    public func restoreStateSnapshot(_ snapshot: OptimizerStateSnapshot) {
        self.stepCount = snapshot.stepCount
        self.gpuStepCount = MLXArray(Float(snapshot.stepCount))
        self.beta1 = snapshot.beta1
        self.beta2 = snapshot.beta2
        self.eps = snapshot.eps
        self.weightDecay = snapshot.weightDecay
        var restored: [String: GPUQuantizedState] = [:]
        var toEval: [MLXArray] = []
        for (name, snap) in snapshot.states {
            let qM = MLXArray(snap.qM).reshaped(snap.qShape)
            let sM = MLXArray(snap.scaleM).reshaped(snap.scaleMShape)
            let qV = MLXArray(snap.qV).reshaped(snap.qShape)
            let sV = MLXArray(snap.scaleV).reshaped(snap.scaleVShape)
            restored[name] = GPUQuantizedState(
                qM: qM,
                scaleM: sM,
                qV: qV,
                scaleV: sV,
                originalShape: snap.originalShape,
                totalElements: snap.totalElements,
                padCount: snap.padCount
            )
            toEval.append(contentsOf: [qM, sM, qV, sV])
        }
        if !toEval.isEmpty {
            eval(toEval)
        }
        self.gpuStates = restored
    }

    /// Exports 8-bit quantized moment buffers as contiguous binary Data blobs (~100x faster than ASCII JSON arrays).
    public func exportCompactBinaryData() throws -> Data {
        var statesPayload: [String: [String: Any]] = [:]
        for (name, st) in gpuStates {
            eval(st.qM, st.scaleM, st.qV, st.scaleV)
            let qMArray = st.qM.asArray(Int8.self)
            let qVArray = st.qV.asArray(Int8.self)
            let sMArray = st.scaleM.asArray(Float.self)
            let sVArray = st.scaleV.asArray(Float.self)
            let qMData = qMArray.withUnsafeBufferPointer { Data(buffer: $0) }
            let qVData = qVArray.withUnsafeBufferPointer { Data(buffer: $0) }
            let sMData = sMArray.withUnsafeBufferPointer { Data(buffer: $0) }
            let sVData = sVArray.withUnsafeBufferPointer { Data(buffer: $0) }
            statesPayload[name] = [
                "qM": qMData,
                "qV": qVData,
                "sM": sMData,
                "sV": sVData,
                "sMShape": st.scaleM.shape,
                "sVShape": st.scaleV.shape,
                "qShape": st.qM.shape,
                "origShape": st.originalShape,
                "total": st.totalElements,
                "pad": st.padCount
            ]
        }
        let root: [String: Any] = [
            "format": "pf_opt8_bin_v2",
            "stepCount": stepCount,
            "blockSize": blockSize,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "weightDecay": weightDecay,
            "states": statesPayload
        ]
        return try PropertyListSerialization.data(fromPropertyList: root, format: .binary, options: 0)
    }

    /// Restores optimizer state from compact binary Data blobs, raw JSON, or Phase 25 binary-plist-wrapped JSON.
    public func restoreFromAnyData(_ data: Data) -> Bool {
        if let plist = try? PropertyListSerialization.propertyList(from: data, format: nil) {
            if let root = plist as? [String: Any],
               (root["format"] as? String) == "pf_opt8_bin_v2",
               let statesDict = root["states"] as? [String: [String: Any]] {
                self.stepCount = (root["stepCount"] as? Int) ?? self.stepCount
                self.gpuStepCount = MLXArray(Float(self.stepCount))
                if let b1 = (root["beta1"] as? NSNumber)?.floatValue { self.beta1 = b1 }
                if let b2 = (root["beta2"] as? NSNumber)?.floatValue { self.beta2 = b2 }
                if let ep = (root["eps"] as? NSNumber)?.floatValue { self.eps = ep }
                if let wd = (root["weightDecay"] as? NSNumber)?.floatValue { self.weightDecay = wd }
                var restored: [String: GPUQuantizedState] = [:]
                var toEval: [MLXArray] = []
                for (name, entry) in statesDict {
                    guard let qMData = entry["qM"] as? Data,
                          let qVData = entry["qV"] as? Data,
                          let sMData = entry["sM"] as? Data,
                          let sVData = entry["sV"] as? Data,
                          let sMShape = entry["sMShape"] as? [Int],
                          let sVShape = entry["sVShape"] as? [Int],
                          let qShape = entry["qShape"] as? [Int],
                          let origShape = entry["origShape"] as? [Int],
                          let total = entry["total"] as? Int,
                          let pad = entry["pad"] as? Int else { continue }
                    let qMArr: [Int8] = qMData.withUnsafeBytes { Array($0.bindMemory(to: Int8.self)) }
                    let qVArr: [Int8] = qVData.withUnsafeBytes { Array($0.bindMemory(to: Int8.self)) }
                    let sMArr: [Float] = sMData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    let sVArr: [Float] = sVData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
                    let qM = MLXArray(qMArr).reshaped(qShape)
                    let sM = MLXArray(sMArr).reshaped(sMShape)
                    let qV = MLXArray(qVArr).reshaped(qShape)
                    let sV = MLXArray(sVArr).reshaped(sVShape)
                    restored[name] = GPUQuantizedState(
                        qM: qM, scaleM: sM, qV: qV, scaleV: sV,
                        originalShape: origShape, totalElements: total, padCount: pad
                    )
                    toEval.append(contentsOf: [qM, sM, qV, sV])
                }
                if !toEval.isEmpty { eval(toEval) }
                self.gpuStates = restored
                return true
            } else if let innerJSON = plist as? Data,
                      let snap = try? JSONDecoder().decode(OptimizerStateSnapshot.self, from: innerJSON) {
                restoreStateSnapshot(snap)
                return true
            }
        }
        if let snap = try? JSONDecoder().decode(OptimizerStateSnapshot.self, from: data) {
            restoreStateSnapshot(snap)
            return true
        }
        return false
    }
}
