import Foundation
import MLX
import PFCore
import PFNeural

/// Independent experimental memory-efficient optimizer module implementing block-wise 8-bit
/// optimizer-state quantization (m_t, v_t) with scale estimation, stable dequantization,
/// and FP32 reference numerical comparison.
public final class PFMemoryOptimizer: @unchecked Sendable {
    public struct QuantizedBlockState: Sendable {
        public var qM: [Int8]       // Quantized first moment (signed 8-bit)
        public var qV: [UInt8]      // Quantized second moment (unsigned 8-bit)
        public var scaleM: [Float]  // Scale factors per block for first moment
        public var scaleV: [Float]  // Scale factors per block for second moment
        public var totalElements: Int
        public var blockSize: Int

        public var memoryBytes: Int {
            // qM (1 byte) + qV (1 byte) + scaleM (4 bytes per block) + scaleV (4 bytes per block)
            let qBytes = qM.count + qV.count
            let scaleBytes = (scaleM.count + scaleV.count) * 4
            return qBytes + scaleBytes
        }
    }

    public struct ComparisonMetrics: Sendable {
        public let cosineSimilarity: Float
        public let relativeL2Error: Float
        public let fp32MemoryBytes: Int
        public let quantizedMemoryBytes: Int
        public let memoryReductionPercentage: Float
    }

    public var learningRate: Float
    public var beta1: Float
    public var beta2: Float
    public var eps: Float
    public var weightDecay: Float
    public let blockSize: Int

    public private(set) var stepCount: Int = 0
    private var quantizedStates: [String: QuantizedBlockState] = [:]

    public init(
        learningRate: Float = 1e-3,
        beta1: Float = 0.9,
        beta2: Float = 0.999,
        eps: Float = 1e-8,
        weightDecay: Float = 1e-4,
        blockSize: Int = 256
    ) {
        self.learningRate = learningRate
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weightDecay = weightDecay
        self.blockSize = blockSize
    }

    /// Total persistent optimizer state memory in bytes.
    public var persistentStateMemoryBytes: Int {
        quantizedStates.values.reduce(0) { $0 + $1.memoryBytes }
    }

    /// Theoretical equivalent FP32 state memory in bytes (8 bytes/param).
    public var equivalentFP32StateMemoryBytes: Int {
        quantizedStates.values.reduce(0) { $0 + ($1.totalElements * 8) }
    }

    /// Single optimization update with block-wise 8-bit quantized states.
    public func update(parameters: inout [String: MLXArray], gradients: [String: MLXArray]) {
        stepCount += 1
        let b1 = beta1
        let oneMinusB1 = 1.0 - beta1
        let b2 = beta2
        let oneMinusB2 = 1.0 - beta2
        let lr = learningRate
        let wd = 1.0 - (learningRate * weightDecay)
        let epsilon = eps

        let biasCorrection1 = 1.0 - pow(beta1, Float(stepCount))
        let biasCorrection2 = 1.0 - pow(beta2, Float(stepCount))

        for (name, grad) in gradients {
            guard let theta = parameters[name] else { continue }
            eval(theta, grad)

            let thetaArr = theta.asArray(Float.self)
            let gradArr = grad.asArray(Float.self)
            let N = thetaArr.count

            var updatedTheta = [Float](repeating: 0.0, count: N)
            let numBlocks = (N + blockSize - 1) / blockSize

            var state = quantizedStates[name] ?? QuantizedBlockState(
                qM: [Int8](repeating: 0, count: N),
                qV: [UInt8](repeating: 0, count: N),
                scaleM: [Float](repeating: 0.0, count: numBlocks),
                scaleV: [Float](repeating: 0.0, count: numBlocks),
                totalElements: N,
                blockSize: blockSize
            )

            var newQM = [Int8](repeating: 0, count: N)
            var newQV = [UInt8](repeating: 0, count: N)
            var newScaleM = [Float](repeating: 0.0, count: numBlocks)
            var newScaleV = [Float](repeating: 0.0, count: numBlocks)

            for b in 0..<numBlocks {
                let start = b * blockSize
                let end = min(start + blockSize, N)
                let len = end - start

                let sM = state.scaleM[b]
                let sV = state.scaleV[b]

                var unquantM = [Float](repeating: 0.0, count: len)
                var unquantV = [Float](repeating: 0.0, count: len)

                var maxAbsM: Float = 1e-8
                var maxV: Float = 1e-8

                for i in 0..<len {
                    let idx = start + i
                    let g = gradArr[idx]
                    // Dequantize previous moments from 8-bit memory
                    let mPrev = Float(state.qM[idx]) * sM
                    let vPrev = Float(state.qV[idx]) * sV

                    // Update moments
                    let mNext = (b1 * mPrev) + (oneMinusB1 * g)
                    let vNext = (b2 * vPrev) + (oneMinusB2 * (g * g))

                    unquantM[i] = mNext
                    unquantV[i] = vNext

                    if abs(mNext) > maxAbsM { maxAbsM = abs(mNext) }
                    if vNext > maxV { maxV = vNext }

                    // Bias-corrected AdamW step
                    let mHat = mNext / biasCorrection1
                    let vHat = vNext / biasCorrection2
                    let stepVal = lr * (mHat / (sqrt(vHat) + epsilon))
                    updatedTheta[idx] = (thetaArr[idx] * wd) - stepVal
                }

                // Compute new block scales
                let newSM = maxAbsM / 127.0
                let newSV = maxV / 255.0
                newScaleM[b] = newSM
                newScaleV[b] = newSV

                let invSM = newSM > 1e-12 ? 1.0 / newSM : 0.0
                let invSV = newSV > 1e-12 ? 1.0 / newSV : 0.0

                // Quantize and store into 8-bit state
                for i in 0..<len {
                    let idx = start + i
                    let rawQM = Int32(round(unquantM[i] * invSM))
                    let clampedQM = Int8(max(-128, min(127, rawQM)))
                    newQM[idx] = clampedQM

                    let rawQV = Int32(round(unquantV[i] * invSV))
                    let clampedQV = UInt8(max(0, min(255, rawQV)))
                    newQV[idx] = clampedQV
                }
            }

            state.qM = newQM
            state.qV = newQV
            state.scaleM = newScaleM
            state.scaleV = newScaleV
            quantizedStates[name] = state

            parameters[name] = MLXArray(updatedTheta).reshaped(theta.shape)
        }
    }

    public struct MultiStepStabilityMetrics: Sendable {
        public let steps: Int
        public let blockSize: Int
        public let finalCosineSimilarity: Float
        public let finalRelativeL2Error: Float
        public let maxParameterDivergence: Float
        public let isNumericallyStable: Bool
    }

    /// Evaluates multi-step numerical stability against standard FP32 AdamW over extended steps (e.g. 1000 steps).
    /// Uses heterogeneous, non-uniform pseudo-random gradients per element to thoroughly exercise quantization noise.
    public func compareMultiStepWithFP32(
        initialParameters: [String: MLXArray],
        steps: Int = 1000,
        syntheticGradients: [[String: MLXArray]]? = nil
    ) -> MultiStepStabilityMetrics {
        var fp32Params = initialParameters
        let fp32Opt = AdamWOptimizer(
            learningRate: learningRate,
            beta1: beta1,
            beta2: beta2,
            eps: eps,
            weightDecay: weightDecay
        )

        var qParams = initialParameters
        self.stepCount = 0
        self.quantizedStates.removeAll()

        for s in 0..<steps {
            let grads: [String: MLXArray]
            if let syn = syntheticGradients, s < syn.count {
                grads = syn[s]
            } else {
                // Generate non-uniform pseudo-random gradients across elements
                var gMap = [String: MLXArray]()
                for (name, arr) in initialParameters {
                    let N = arr.size
                    var gradVals = [Float](repeating: 0.0, count: N)
                    let nameHash = Double(name.utf8.reduce(0) { ($0 &* 31) &+ Int($1) } % 1000)
                    let stepD = Double(s + 1)

                    for i in 0..<N {
                        let iD = Double(i)
                        let val = sin(stepD * 0.37 + iD * 0.791 + nameHash * 0.1) * 0.04
                                + cos(stepD * 0.23 + iD * 1.234) * 0.02
                        gradVals[i] = Float(val)
                    }
                    gMap[name] = MLXArray(gradVals).reshaped(arr.shape)
                }
                grads = gMap
            }

            fp32Opt.update(parameters: &fp32Params, gradients: grads)
            self.update(parameters: &qParams, gradients: grads)
        }

        var dotProduct: Double = 0.0
        var normFP32Sq: Double = 0.0
        var normQSq: Double = 0.0
        var diffSq: Double = 0.0
        var maxDiv: Float = 0.0

        for (name, fp32T) in fp32Params {
            guard let qT = qParams[name] else { continue }
            eval(fp32T, qT)

            let fp32 = fp32T.asArray(Float.self)
            let q = qT.asArray(Float.self)

            for i in 0..<fp32.count {
                let deltaFP32 = Double(fp32[i])
                let deltaQ = Double(q[i])
                let diff = deltaQ - deltaFP32

                dotProduct += deltaFP32 * deltaQ
                normFP32Sq += deltaFP32 * deltaFP32
                normQSq += deltaQ * deltaQ
                diffSq += diff * diff

                let absD = abs(Float(diff))
                if absD > maxDiv { maxDiv = absD }
            }
        }

        let cosSim = (normFP32Sq > 0 && normQSq > 0) ? Float(dotProduct / (sqrt(normFP32Sq) * sqrt(normQSq))) : 1.0
        let relL2 = normFP32Sq > 0 ? Float(sqrt(diffSq) / sqrt(normFP32Sq)) : 0.0
        let isStable = (cosSim > 0.99) && (relL2 < 0.15) && !maxDiv.isNaN

        return MultiStepStabilityMetrics(
            steps: steps,
            blockSize: blockSize,
            finalCosineSimilarity: cosSim,
            finalRelativeL2Error: relL2,
            maxParameterDivergence: maxDiv,
            isNumericallyStable: isStable
        )
    }

    /// Evaluates numerical alignment against standard full-precision FP32 AdamW on identical gradients.
    public func compareUpdateWithFP32(
        parameters: [String: MLXArray],
        gradients: [String: MLXArray]
    ) -> ComparisonMetrics {
        var fp32Params = parameters
        let fp32Opt = AdamWOptimizer(
            learningRate: learningRate,
            beta1: beta1,
            beta2: beta2,
            eps: eps,
            weightDecay: weightDecay
        )
        fp32Opt.update(parameters: &fp32Params, gradients: gradients)

        var qParams = parameters
        update(parameters: &qParams, gradients: gradients)

        var dotProduct: Double = 0.0
        var normFP32Sq: Double = 0.0
        var normQSq: Double = 0.0
        var diffSq: Double = 0.0

        var totalElements = 0

        for (name, origTensor) in parameters {
            guard let fp32T = fp32Params[name], let qT = qParams[name] else { continue }
            eval(origTensor, fp32T, qT)

            let orig = origTensor.asArray(Float.self)
            let fp32 = fp32T.asArray(Float.self)
            let q = qT.asArray(Float.self)

            totalElements += orig.count

            for i in 0..<orig.count {
                let deltaFP32 = Double(fp32[i] - orig[i])
                let deltaQ = Double(q[i] - orig[i])
                let diff = deltaQ - deltaFP32

                dotProduct += deltaFP32 * deltaQ
                normFP32Sq += deltaFP32 * deltaFP32
                normQSq += deltaQ * deltaQ
                diffSq += diff * diff
            }
        }

        let cosSim = (normFP32Sq > 0 && normQSq > 0) ? Float(dotProduct / (sqrt(normFP32Sq) * sqrt(normQSq))) : 1.0
        let relL2 = normFP32Sq > 0 ? Float(sqrt(diffSq) / sqrt(normFP32Sq)) : 0.0

        let fp32Mem = equivalentFP32StateMemoryBytes
        let qMem = persistentStateMemoryBytes
        let reduction = fp32Mem > 0 ? Float(fp32Mem - qMem) / Float(fp32Mem) * 100.0 : 0.0

        return ComparisonMetrics(
            cosineSimilarity: cosSim,
            relativeL2Error: relL2,
            fp32MemoryBytes: fp32Mem,
            quantizedMemoryBytes: qMem,
            memoryReductionPercentage: reduction
        )
    }
}
