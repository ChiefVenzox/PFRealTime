import Foundation
import PFCore

/// Lossless decoder converting discrete token IDs back into raw UTF-8 bytes and text.
public struct ByteDecoder: Sendable {
    public init() {}

    /// Converts token IDs to raw byte array, stripping non-byte control tokens.
    public func decodeToBytes(_ tokens: [Int]) -> [UInt8] {
        var bytes = [UInt8]()
        bytes.reserveCapacity(tokens.count)
        for token in tokens {
            if token >= 0 && token <= 255 {
                bytes.append(UInt8(token))
            }
        }
        return bytes
    }

    /// Converts token IDs directly into a String using standard UTF-8 decoding.
    /// Non-byte control tokens are either stripped or formatted as readable tags.
    public func decodeToString(_ tokens: [Int], includeSpecialTags: Bool = false) -> String {
        var rawBytes = [UInt8]()
        var output = ""

        for token in tokens {
            if token >= 0 && token <= 255 {
                rawBytes.append(UInt8(token))
            } else if includeSpecialTags {
                if !rawBytes.isEmpty {
                    output += String(decoding: rawBytes, as: UTF8.self)
                    rawBytes.removeAll(keepingCapacity: true)
                }
                switch token {
                case ByteEncoder.padTokenId:      output += "<PAD>"
                case ByteEncoder.eosTokenId:      output += "<EOS>"
                case ByteEncoder.resetTokenId:    output += "<RESET>"
                case ByteEncoder.revisionTokenId: output += "<REVISION>"
                case ByteEncoder.generateTokenId: output += "<GENERATE>"
                case ByteEncoder.maskTokenId:     output += "<MASK>"
                default:                          output += "<CTRL_\(token)>"
                }
            }
        }

        if !rawBytes.isEmpty {
            output += String(decoding: rawBytes, as: UTF8.self)
        }
        return output
    }
}
