import Foundation
import MLX
import PFCore
import PFNeural

/// Utilities for progressive width and depth expansion with weight preservation.
public struct ModelExpansion: Sendable {
    public init() {}

    /// Function-preserving width expansion of a 2D weight matrix from [inOld, outOld] to [inNew, outNew].
    /// Copies existing weights to the top-left submatrix and initializes new weights with zeros or small noise.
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
        // Copy old weights into top-left submatrix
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
}
