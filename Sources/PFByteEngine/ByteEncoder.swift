import Foundation
import PFCore

/// Lossless byte-level encoder mapping UTF-8 bytes and engine control signals to discrete token IDs.
public struct ByteEncoder: Sendable {
    public static let padTokenId       = 256
    public static let eosTokenId       = 257
    public static let resetTokenId     = 258
    public static let revisionTokenId  = 259
    public static let generateTokenId  = 260
    public static let maskTokenId      = 261
    public static let vocabSize        = 264

    public init() {}

    /// Encodes a UTF-8 string directly into a sequence of byte token IDs (0...255).
    public func encode(text: String, appendEOS: Bool = false) -> [Int] {
        var tokens = text.utf8.map { Int($0) }
        if appendEOS {
            tokens.append(Self.eosTokenId)
        }
        return tokens
    }

    /// Encodes raw bytes directly into token IDs.
    public func encode(bytes: [UInt8], appendEOS: Bool = false) -> [Int] {
        var tokens = bytes.map { Int($0) }
        if appendEOS {
            tokens.append(Self.eosTokenId)
        }
        return tokens
    }

    /// Encodes an InputEvent into its corresponding token ID.
    public func encode(event: InputEvent) -> Int {
        event.neuralTokenId
    }

    /// Encodes a list of InputEvents into token IDs.
    public func encode(events: [InputEvent]) -> [Int] {
        events.map { $0.neuralTokenId }
    }
}
