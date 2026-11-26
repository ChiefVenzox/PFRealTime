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
                    dstParams[key] = ModelExpansion.expand1D(tensor: srcTensor, newSize: dstTensor.size)
                }
            }
        }

        destination.parameters = dstParams
    }
}
