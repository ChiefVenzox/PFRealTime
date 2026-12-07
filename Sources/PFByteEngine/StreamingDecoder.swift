import Foundation
import PFCore

/// Incremental UTF-8 streaming decoder state machine.
/// Operates byte-by-byte, buffering multi-byte Unicode sequences (e.g., Turkish characters, emojis)
/// and emitting Unicode characters immediately when complete.
public final class StreamingByteDecoder: @unchecked Sendable {
    private var pendingBytes: [UInt8] = []
    private var expectedContinuationBytes: Int = 0
    private let lock = NSLock()

    public init() {}

    /// Feeds a single byte into the streaming state machine.
    /// Returns the decoded String if a Unicode scalar is completed, or nil if more bytes are expected.
    public func feed(_ byte: UInt8) -> String? {
        lock.lock()
        defer { lock.unlock() }

        if pendingBytes.isEmpty {
            // First byte of a new sequence
            if byte & 0x80 == 0 {
                // 1-byte ASCII (0xxxxxxx)
                let scalar = UnicodeScalar(byte)
                return String(Character(scalar))
            } else if (byte & 0xE0) == 0xC0 {
                // 2-byte sequence (110xxxxx)
                if byte >= 0xC2 && byte <= 0xDF {
                    pendingBytes.append(byte)
                    expectedContinuationBytes = 1
                    return nil
                } else {
                    // Overlong encoding (0xC0, 0xC1) - invalid UTF-8
                    return "\u{FFFD}"
                }
            } else if (byte & 0xF0) == 0xE0 {
                // 3-byte sequence (1110xxxx)
                pendingBytes.append(byte)
                expectedContinuationBytes = 2
                return nil
            } else if (byte & 0xF8) == 0xF0 {
                // 4-byte sequence (11110xxx)
                if byte <= 0xF4 {
                    pendingBytes.append(byte)
                    expectedContinuationBytes = 3
                    return nil
                } else {
                    return "\u{FFFD}"
                }
            } else {
                // Unexpected continuation or invalid lead byte
                return "\u{FFFD}"
            }
        } else {
            // Expecting continuation byte (10xxxxxx)
            if (byte & 0xC0) == 0x80 {
                pendingBytes.append(byte)
                expectedContinuationBytes -= 1

                if expectedContinuationBytes == 0 {
                    // Sequence complete, decode buffer
                    let decoded = String(decoding: pendingBytes, as: UTF8.self)
                    pendingBytes.removeAll(keepingCapacity: true)
                    return decoded
                } else {
                    return nil
                }
            } else {
                // Invalid continuation byte encountered
                // Discard invalid sequence, emit replacement character, re-process current byte
                pendingBytes.removeAll(keepingCapacity: true)
                expectedContinuationBytes = 0

                // Retry current byte as lead byte
                return "\u{FFFD}" + (feedLeadByte(byte) ?? "")
            }
        }
    }

    private func feedLeadByte(_ byte: UInt8) -> String? {
        if byte & 0x80 == 0 {
            return String(Character(UnicodeScalar(byte)))
        } else if (byte & 0xE0) == 0xC0 && byte >= 0xC2 {
            pendingBytes.append(byte)
            expectedContinuationBytes = 1
            return nil
        } else if (byte & 0xF0) == 0xE0 {
            pendingBytes.append(byte)
            expectedContinuationBytes = 2
            return nil
        } else if (byte & 0xF8) == 0xF0 && byte <= 0xF4 {
            pendingBytes.append(byte)
            expectedContinuationBytes = 3
            return nil
        } else {
            return "\u{FFFD}"
        }
    }

    /// Feeds a token ID. If it is a raw byte (0...255), processes through UTF-8 state machine.
    /// If it is a control token, returns nil or optional representation.
    public func feed(token: Int) -> String? {
        if token >= 0 && token <= 255 {
            return feed(UInt8(token))
        }
        if token == ByteEncoder.resetTokenId || token == ByteEncoder.eosTokenId {
            let incomplete = flush()
            return incomplete.isEmpty ? nil : incomplete
        }
        return nil
    }

    /// Feeds multiple bytes and returns all accumulated characters.
    public func feed(_ bytes: [UInt8]) -> String {
        var result = ""
        for b in bytes {
            if let str = feed(b) {
                result += str
            }
        }
        return result
    }

    /// Feeds multiple token IDs and returns all accumulated characters.
    public func feed(_ tokens: [Int]) -> String {
        var result = ""
        for t in tokens {
            if let str = feed(token: t) {
                result += str
            }
        }
        return result
    }

    /// Flushes any pending incomplete bytes as Unicode replacement characters.
    public func flush() -> String {
        lock.lock()
        defer { lock.unlock() }

        guard !pendingBytes.isEmpty else { return "" }
        pendingBytes.removeAll(keepingCapacity: true)
        expectedContinuationBytes = 0
        return "\u{FFFD}"
    }

    /// Resets the internal decoder state.
    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        pendingBytes.removeAll(keepingCapacity: true)
        expectedContinuationBytes = 0
    }
}
