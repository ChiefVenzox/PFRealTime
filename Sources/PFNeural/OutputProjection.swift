import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Projects persistent neural hidden representations to discrete vocabulary logits.
public final class OutputProjection: @unchecked Sendable {
    public let hiddenDim: Int
    public let vocabSize: Int

    public var lnGamma: MLXArray  // [hiddenDim]
    public var lnBeta: MLXArray   // [hiddenDim]
    public var wOut: MLXArray     // [hiddenDim, vocabSize]
    public var bOut: MLXArray     // [vocabSize]
    public let eps: Float = 1e-5

    public init(hiddenDim: Int, vocabSize: Int = ByteEncoder.vocabSize) {
        self.hiddenDim = hiddenDim
        self.vocabSize = vocabSize

        let scale = Float(1.0 / sqrt(Double(hiddenDim)))
        self.wOut = MLXRandom.normal([hiddenDim, vocabSize]) * scale
        self.bOut = MLXArray.zeros([vocabSize])

        self.lnGamma = MLXArray.ones([hiddenDim])
        self.lnBeta = MLXArray.zeros([hiddenDim])
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "lnGamma": lnGamma,
                "lnBeta": lnBeta,
                "wOut": wOut,
                "bOut": bOut,
            ]
        }
        set {
            if let v = newValue["lnGamma"] { lnGamma = v }
            if let v = newValue["lnBeta"]  { lnBeta = v }
            if let v = newValue["wOut"]    { wOut = v }
            if let v = newValue["bOut"]    { bOut = v }
        }
    }

    /// Forward pass projecting hidden states to vocabulary logits.
    /// Input: [Batch, hiddenDim] or [Batch, SequenceLength, hiddenDim]
    /// Output: [Batch, vocabSize] or [Batch, SequenceLength, vocabSize]
    public func callAsFunction(_ hidden: MLXArray) -> MLXArray {
        // Layer normalization on output representation
        let mean = hidden.mean(axis: -1, keepDims: true)
        let variance = ((hidden - mean) * (hidden - mean)).mean(axis: -1, keepDims: true)
        let normalized = (hidden - mean) / sqrt(variance + MLXArray(eps))
        let normedHidden = (normalized * lnGamma) + lnBeta

        // Affine projection to logits
        return matmul(normedHidden, wOut) + bOut
    }
}
