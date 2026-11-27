import Foundation
import MLX
import PFCore
import PFNeural

/// Comprehensive cost accounting for warm-start migration vs scratch training.
public struct MigrationCostAccount: Sendable, Codable {
    public let donorProcessedBytes: Int
    public let donorTrainingFlops: Int64
    public let targetProcessedBytes: Int
    public let targetTrainingFlops: Int64
    public let totalCombinedFlops: Int64
    public let scratchProcessedBytes: Int
    public let scratchTrainingFlops: Int64
    public let flopsSavingsRatio: Double // combined / scratch
}

/// Warm-start weight migration harness transferring learned parameters from donor to target models.
/// Note: Zero-padded tensor migration does NOT preserve exact output equivalence (logits differ by > 1.0)
/// due to LayerNorm variance shifts and activation distributions; it serves as a warm initialization.
public struct WarmStartWeightMigration: Sendable {
    public init() {}

    /// Performs warm-start weight migration from a source model to a destination model.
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

    /// Verifies output equivalence between source and destination models.
    /// Only claims function preservation if maxDifference <= tolerance (default: 1e-4).
    public static func verifyOutputEquivalence(
        source: PFRealTimeModel,
        destination: PFRealTimeModel,
        testTokens: [Int] = [72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100], // "Hello World"
        tolerance: Float = 1e-4
    ) -> (maxDifference: Float, meanSquaredError: Float, isFunctionPreserving: Bool) {
        let inputTensor = MLXArray(testTokens.map { Int32($0) }).reshaped([1, testTokens.count])

        let (srcLogits, _) = source.forwardSequence(tokens: inputTensor, initialState: source.createInitialState())
        let (dstLogits, _) = destination.forwardSequence(tokens: inputTensor, initialState: destination.createInitialState())

        eval(srcLogits, dstLogits)

        let diff = abs(srcLogits - dstLogits)
        eval(diff)
        let maxDiff = diff.max().item(Float.self)
        let mse = (diff * diff).mean().item(Float.self)
        let isPreserved = (maxDiff <= tolerance)

        return (maxDiff, mse, isPreserved)
    }

    /// Legacy compatibility alias.
    public static func verifyOutputPreservation(
        source: PFRealTimeModel,
        destination: PFRealTimeModel,
        testTokens: [Int] = [72, 101, 108, 108, 111, 32, 87, 111, 114, 108, 100]
    ) -> (maxDifference: Float, meanSquaredError: Float) {
        let res = verifyOutputEquivalence(source: source, destination: destination, testTokens: testTokens)
        return (res.maxDifference, res.meanSquaredError)
    }

    /// Computes full FLOPs cost accounting including donor pre-training cost.
    public static func computeMigrationEfficiency(
        donorProcessedBytes: Int,
        donorFlopsPerToken: Int64,
        targetProcessedBytes: Int,
        targetFlopsPerToken: Int64,
        scratchProcessedBytes: Int,
        scratchFlopsPerToken: Int64
    ) -> MigrationCostAccount {
        let donorFlops = Int64(donorProcessedBytes) * donorFlopsPerToken
        let targetFlops = Int64(targetProcessedBytes) * targetFlopsPerToken
        let combinedFlops = donorFlops + targetFlops
        let scratchFlops = Int64(scratchProcessedBytes) * scratchFlopsPerToken
        let ratio = scratchFlops > 0 ? (Double(combinedFlops) / Double(scratchFlops)) : 1.0

        return MigrationCostAccount(
            donorProcessedBytes: donorProcessedBytes,
            donorTrainingFlops: donorFlops,
            targetProcessedBytes: targetProcessedBytes,
            targetTrainingFlops: targetFlops,
            totalCombinedFlops: combinedFlops,
            scratchProcessedBytes: scratchProcessedBytes,
            scratchTrainingFlops: scratchFlops,
            flopsSavingsRatio: ratio
        )
    }
}

/// Backwards compatibility typealias.
public typealias WeightMigration = WarmStartWeightMigration
