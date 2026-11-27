import Foundation
import MLX
import PFCore
import PFNeural

/// Weight migration harness transferring parameters from smaller to larger model profiles.
public struct WeightMigration: Sendable {
    public init() {}

    /// Migrates parameters from a source model to a target model with larger dimensions or depth.
    public static func migrate(
        source: PFRealTimeModel,
        destination: PFRealTimeModel
    ) {
        let srcParams = source.parameters
        var dstParams = destination.parameters

        for (key, dstTensor) in dstParams {
            if let srcTensor = srcParams[key] {
                if srcTensor.shape == dstTensor.shape {
                    dstParams[key] = srcTensor
                } else if dstTensor.ndim == 2 && srcTensor.ndim == 2 {
                    dstParams[key] = ModelExpansion.expand2D(tensor: srcTensor, newShape: dstTensor.shape)
                } else if dstTensor.ndim == 1 && srcTensor.ndim == 1 {
                    let fill: Float = key.lowercased().contains("gamma") ? 1.0 : 0.0
                    dstParams[key] = ModelExpansion.expand1D(tensor: srcTensor, newSize: dstTensor.size, fillValue: fill)
                }
            }
        }

        destination.parameters = dstParams
    }

    /// Verifies that output logits produced by the migrated model closely match the source model
    /// on a test token sequence, confirming function-preserving weight expansion.
    public static func verifyOutputPreservation(
        source: PFRealTimeModel,
        destination: PFRealTimeModel,
        testTokens: [Int] = [72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100] // "Hello World"
    ) -> (maxDifference: Float, meanSquaredError: Float) {
        let inputTensor = MLXArray(testTokens.map { Int32($0) }).reshaped([1, testTokens.count])

        let (srcLogits, _) = source.forwardSequence(tokens: inputTensor, initialState: source.createInitialState())
        let (dstLogits, _) = destination.forwardSequence(tokens: inputTensor, initialState: destination.createInitialState())

        eval(srcLogits, dstLogits)

        let diff = abs(srcLogits - dstLogits)
        eval(diff)
        let maxDiff = diff.max().item(Float.self)
        let mse = (diff * diff).mean().item(Float.self)

        return (maxDiff, mse)
    }
}
