import Foundation
import MLX
import PFCore
import PFByteEngine

/// Native dataset engine for streaming byte-level text, code, and structured training sequences.
public final class DatasetEngine: @unchecked Sendable {
    public let chunkLength: Int
    public let batchSize: Int
    private let encoder = ByteEncoder()

    public private(set) var trainTokens: [Int] = []
    public private(set) var valTokens: [Int] = []

    public init(chunkLength: Int = 64, batchSize: Int = 1) {
        self.chunkLength = chunkLength
        self.batchSize = batchSize
    }

    /// Loads text from an in-memory string.
    public func loadText(_ text: String, valSplit: Float = 0.1) {
        let allTokens = encoder.encode(text: text)
        let splitIndex = Int(Float(allTokens.count) * (1.0 - valSplit))
        self.trainTokens = Array(allTokens[0..<splitIndex])
        self.valTokens = Array(allTokens[splitIndex..<allTokens.count])
    }

    /// Loads text from a file on disk (Plain text, JSONL, source code).
    public func loadFile(atPath path: String, valSplit: Float = 0.1) throws {
        let url = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: url)
        guard let text = String(data: data, encoding: .utf8) else {
            // If raw binary, encode bytes directly
            let allTokens = data.map { Int($0) }
            let splitIndex = Int(Float(allTokens.count) * (1.0 - valSplit))
            self.trainTokens = Array(allTokens[0..<splitIndex])
            self.valTokens = Array(allTokens[splitIndex..<allTokens.count])
            return
        }
        loadText(text, valSplit: valSplit)
    }

    /// Total training bytes available.
    public var totalTrainBytes: Int {
        trainTokens.count
    }

    /// Generates the next sequence batch (inputs, targets) for TBPTT next-byte prediction.
    /// Shape: inputs [Batch, chunkLength], targets [Batch, chunkLength]
    public func generateBatch(fromTrain: Bool = true, stepIndex: Int) -> (inputs: MLXArray, targets: MLXArray)? {
        let tokens = fromTrain ? trainTokens : valTokens
        let neededTokens = chunkLength + 1
        guard tokens.count >= neededTokens else { return nil }

        let maxStart = tokens.count - neededTokens
        let start = (stepIndex * chunkLength) % maxStart
        let slice = Array(tokens[start..<(start + neededTokens)])

        let inputTokens = slice[0..<chunkLength].map { Int32($0) }
        let targetTokens = slice[1..<neededTokens].map { Int32($0) }

        let inputs = MLXArray(inputTokens).reshaped([batchSize, chunkLength])
        let targets = MLXArray(targetTokens).reshaped([batchSize, chunkLength])
        return (inputs, targets)
    }
}
