import Foundation
import MLX
import MLXRandom
import PFCore
import PFNeural

/// Utilities for model expansion including warm-start tensor widening and
/// mathematically justified function-preserving depth and width expansion.
public struct ModelExpansion: Sendable {
    public init() {}

    /// Function-preserving width expansion of a 2D weight matrix from [inOld, outOld] to [inNew, outNew].
    /// Copies existing weights to the top-left submatrix and initializes new weights with zeros.
    public static func expand2D(
        tensor: MLXArray,
        newShape: [Int],
        padWithZeros: Bool = true
    ) -> MLXArray {
        let oldIn = tensor.dim(0)
        let oldOut = tensor.dim(1)
        let newIn = newShape[0]
        let newOut = newShape[1]

        guard newIn >= oldIn && newOut >= oldOut else {
            fatalError("New shape must be greater than or equal to old shape")
        }

        if newIn == oldIn && newOut == oldOut {
            return tensor
        }

        var result = padWithZeros ? MLXArray.zeros(newShape) : (MLXRandom.normal(newShape) * Float(0.01))
        eval(tensor)
        let oldValues = tensor.asArray(Float.self)
        var newValues = result.asArray(Float.self)

        for r in 0..<oldIn {
            for c in 0..<oldOut {
                let oldIdx = r * oldOut + c
                let newIdx = r * newOut + c
                newValues[newIdx] = oldValues[oldIdx]
            }
        }

        result = MLXArray(newValues).reshaped(newShape)
        eval(result)
        return result
    }

    /// Function-preserving 1D vector expansion.
    public static func expand1D(
        tensor: MLXArray,
        newSize: Int,
        fillValue: Float = 0.0
    ) -> MLXArray {
        let oldSize = tensor.dim(0)
        guard newSize >= oldSize else { fatalError("New size must be >= old size") }
        if newSize == oldSize { return tensor }

        var result = MLXArray([Float](repeating: fillValue, count: newSize))
        eval(tensor)
        let oldVals = tensor.asArray(Float.self)
        var newVals = result.asArray(Float.self)
        for i in 0..<oldSize {
            newVals[i] = oldVals[i]
        }
        result = MLXArray(newVals).reshaped([newSize])
        eval(result)
        return result
    }

    /// Experimental Function-Preserving Depth Expansion:
    /// Copies existing layers 0..<L_base from source.
    /// Added layers L_base..<L_new are initialized with zero state transitions and
    /// identity residual pass-through, ensuring the expanded model produces near-identical
    /// outputs to the base model before training commences.
    public static func expandDepthFunctionPreserving(
        source: PFRealTimeModel,
        destination: PFRealTimeModel
    ) {
        let srcParams = source.parameters
        var dstParams = destination.parameters

        // 1. Copy shared base components: embedding and output projection
        for (k, v) in srcParams {
            if k.hasPrefix("embedding.") || k.hasPrefix("output.") {
                dstParams[k] = v
            }
        }

        // 2. Map existing memory cell layers
        let baseLayers = source.config.layers
        let newLayers = destination.config.layers

        for l in 0..<baseLayers {
            let prefix = "memoryCell.layer_\(l)_"
            for (k, v) in srcParams where k.hasPrefix(prefix) {
                dstParams[k] = v
            }
        }

        // 3. For newly appended layers, initialize as identity/zero-residual transformations
        for l in baseLayers..<newLayers {
            let prefix = "memoryCell.layer_\(l)_"
            let hDim = destination.config.hiddenDim

            // Zero transition weights
            dstParams["\(prefix)wInput"] = MLXArray.zeros([hDim, hDim])
            dstParams["\(prefix)wState"] = MLXArray.zeros([hDim, hDim])
            dstParams["\(prefix)bState"] = MLXArray.zeros([hDim])

            // Strongly negative gate bias closes the candidate gate (sigmoid(-16) ≈ 1.1e-7)
            dstParams["\(prefix)wGate"] = MLXArray.zeros([hDim, hDim])
            dstParams["\(prefix)uGate"] = MLXArray.zeros([hDim, hDim])
            dstParams["\(prefix)bGate"] = MLXArray([Float](repeating: -16.0, count: hDim))

            // LayerNorm pass-through with sqrt(1 + eps) epsilon-shrinkage compensation
            let epsCompensatedGamma = Float(sqrt(1.0 + 1e-5))
            dstParams["\(prefix)lnGamma"] = MLXArray([Float](repeating: epsCompensatedGamma, count: hDim))
            dstParams["\(prefix)lnBeta"] = MLXArray.zeros([hDim])
        }

        destination.parameters = dstParams
    }

    /// Experimental Variance-Calibrated Width Expansion:
    /// Compensates for LayerNorm variance scaling when widening from oldDim to newDim.
    public static func expandWidthVarianceCalibrated(
        source: PFRealTimeModel,
        destination: PFRealTimeModel
    ) {
        // First perform standard zero-padded migration
        WarmStartWeightMigration.migrate(source: source, destination: destination)

        let oldDim = Float(source.config.hiddenDim)
        let newDim = Float(destination.config.hiddenDim)
        let correctionFactor = sqrt(oldDim / newDim)

        var dstParams = destination.parameters
        for (k, tensor) in dstParams where k.contains("lnGamma") {
            // Scale the active channels of lnGamma by sqrt(oldDim / newDim)
            let arr = tensor.asArray(Float.self)
            var calibrated = arr
            let oldD = Int(oldDim)
            for i in 0..<min(oldD, calibrated.count) {
                calibrated[i] = arr[i] * correctionFactor
            }
            dstParams[k] = MLXArray(calibrated).reshaped(tensor.shape)
        }

        destination.parameters = dstParams
    }

    /// Verifies forward output equivalence across multiple random input sequences and seeds.
    public static func verifyMultiSeedEquivalence(
        source: PFRealTimeModel,
        destination: PFRealTimeModel,
        seeds: [UInt64] = [42, 123, 999],
        sequenceLength: Int = 16,
        tolerance: Float = 1e-4
    ) -> (allPass: Bool, maxObservedDiff: Float, maxObservedMSE: Float) {
        var allPass = true
        var maxDiff: Float = 0.0
        var maxMSE: Float = 0.0

        for seed in seeds {
            var rng = seed
            let tokens = (0..<sequenceLength).map { _ -> Int in
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                return Int(rng % 256)
            }
            let (d, mse, isEq) = WarmStartWeightMigration.verifyOutputEquivalence(
                source: source,
                destination: destination,
                testTokens: tokens,
                tolerance: tolerance
            )
            if d > maxDiff { maxDiff = d }
            if mse > maxMSE { maxMSE = mse }
            if !isEq { allPass = false }
        }
        return (allPass, maxDiff, maxMSE)
    }

    /// Verifies that gradients propagate to newly introduced layers in an expanded model.
    public static func verifyLayerGradientPropagation(
        model: PFRealTimeModel,
        testTokens: [Int] = [65, 66, 67, 68, 69]
    ) -> (allLayersHaveGradients: Bool, layerGradientNorms: [String: Float]) {
        let B = 1
        let T = testTokens.count - 1
        let inp = MLXArray(testTokens[0..<T].map { Int32($0) }).reshaped([B, T])
        let tgt = MLXArray(testTokens[1...T].map { Int32($0) }).reshaped([B, T])

        let paramKeys = Array(model.parameters.keys).sorted()
        let paramValues = paramKeys.map { model.parameters[$0]! }

        let lossAndGradFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() { pDict[k] = params[i] }
            model.parameters = pDict
            let (logits, _) = model.forwardSequence(tokens: inp)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(tgt, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let loss = -mean(targetLogProbs)
            return [loss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (_, grads) = lossAndGradFn(paramValues)
        var layerNorms = [String: Float]()
        var allPass = true

        for l in 0..<model.config.layers {
            let key = "memoryCell.layer_\(l)_wInput"
            if let idx = paramKeys.firstIndex(of: key) {
                let g = grads[idx]
                eval(g)
                let norm = sqrt((g * g).sum()).item(Float.self)
                layerNorms["layer_\(l)"] = norm
                if norm <= 1e-9 { allPass = false }
            }
        }
        return (allPass, layerNorms)
    }
}
