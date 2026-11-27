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

            // Strongly negative gate bias closes the candidate gate (sigmoid(-12) ≈ 6e-6)
            dstParams["\(prefix)wGate"] = MLXArray.zeros([hDim, hDim])
            dstParams["\(prefix)uGate"] = MLXArray.zeros([hDim, hDim])
            dstParams["\(prefix)bGate"] = MLXArray([Float](repeating: -12.0, count: hDim))

            // LayerNorm pass-through
            dstParams["\(prefix)lnGamma"] = MLXArray.ones([hDim])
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
}
