import Foundation

/// Supported categories for the universal 128-bit binary input protocol.
public enum InputEventType: UInt32, Sendable, Codable, CaseIterable {
    case rawByte          = 0x00000000
    case numeric          = 0x00000001
    case symbol           = 0x00000002
    case control          = 0x00000003
    case sequenceBoundary = 0x00000004
    case audioSample      = 0x00000005
    case generateRequest  = 0x00000006
    case stateReset       = 0x00000007
    case inputRevision    = 0x00000008
}

/// The universal 128-bit input event.
/// Aligned strictly to 16 bytes:
/// - timestamp: UInt64 (8 bytes)
/// - inputTypeRaw: UInt32 (4 bytes)
/// - inputValue: UInt32 (4 bytes)
public struct InputEvent: Sendable, Equatable, Hashable, Codable {
    /// Monotonic timestamp in microseconds or nanoseconds.
    public var timestamp: UInt64

    /// Raw 32-bit integer indicating the event type.
    public var inputTypeRaw: UInt32

    /// Raw 32-bit integer holding the event payload.
    public var inputValue: UInt32

    /// The structured event type. Returns nil if unknown raw type.
    public var eventType: InputEventType? {
        InputEventType(rawValue: inputTypeRaw)
    }

    /// Primary initializer.
    public init(timestamp: UInt64, inputType: InputEventType, inputValue: UInt32) {
        self.timestamp = timestamp
        self.inputTypeRaw = inputType.rawValue
        self.inputValue = inputValue
    }

    /// Raw initializer with explicit UInt32 type.
    public init(timestamp: UInt64, inputTypeRaw: UInt32, inputValue: UInt32) {
        self.timestamp = timestamp
        self.inputTypeRaw = inputTypeRaw
        self.inputValue = inputValue
    }

    /// Convenience initializer for UTF-8 raw byte events.
    public static func byte(_ byte: UInt8, timestamp: UInt64) -> InputEvent {
        InputEvent(timestamp: timestamp, inputType: .rawByte, inputValue: UInt32(byte))
    }

    /// Convenience initializer for sequence boundary (EOS) events.
    public static func boundary(timestamp: UInt64) -> InputEvent {
        InputEvent(timestamp: timestamp, inputType: .sequenceBoundary, inputValue: 0)
    }

    /// Convenience initializer for state reset events.
    public static func reset(timestamp: UInt64) -> InputEvent {
        InputEvent(timestamp: timestamp, inputType: .stateReset, inputValue: 0)
    }

    /// Convenience initializer for input revision (backspace) events.
    public static func revision(count: UInt32 = 1, timestamp: UInt64) -> InputEvent {
        InputEvent(timestamp: timestamp, inputType: .inputRevision, inputValue: count)
    }

    /// Convenience initializer for generate request events.
    public static func generate(timestamp: UInt64) -> InputEvent {
        InputEvent(timestamp: timestamp, inputType: .generateRequest, inputValue: 0)
    }

    /// Validates the internal consistency and range of the event.
    public func validate() -> Bool {
        guard let type = eventType else { return false }
        switch type {
        case .rawByte:
            return inputValue <= 0xFF
        default:
            return true
        }
    }

    /// Converts the event to a discrete vocabulary token ID for the neural embedding layer.
    /// Vocabulary layout:
    /// - 0...255: Raw UTF-8 bytes
    /// - 256: <PAD>
    /// - 257: <EOS> / sequence boundary
    /// - 258: <RESET>
    /// - 259: <REVISION>
    /// - 260: <GENERATE>
    /// - 261...263: Reserved control tokens
    public var neuralTokenId: Int {
        switch eventType {
        case .rawByte:
            return Int(inputValue & 0xFF)
        case .sequenceBoundary:
            return 257
        case .stateReset:
            return 258
        case .inputRevision:
            return 259
        case .generateRequest:
            return 260
        case .numeric:
            return 261
        case .symbol:
            return 262
        case .control, .audioSample, .none:
            return 263
        }
    }

    /// Serialization: Packs the 128-bit event into a contiguous 16-byte array (Little Endian).
    public func serialize() -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: 16)
        let tsLE = timestamp.littleEndian
        let typeLE = inputTypeRaw.littleEndian
        let valLE = inputValue.littleEndian

        Swift.withUnsafeBytes(of: tsLE) { src in
            bytes.replaceSubrange(0..<8, with: src)
        }
        Swift.withUnsafeBytes(of: typeLE) { src in
            bytes.replaceSubrange(8..<12, with: src)
        }
        Swift.withUnsafeBytes(of: valLE) { src in
            bytes.replaceSubrange(12..<16, with: src)
        }
        return bytes
    }

    /// Deserialization: Unpacks a 128-bit event from a 16-byte buffer slice.
    public static func deserialize(from bytes: UnsafeRawBufferPointer) -> InputEvent? {
        guard bytes.count >= 16 else { return nil }
        let base = bytes.baseAddress!
        let tsLE = base.loadUnaligned(fromByteOffset: 0, as: UInt64.self)
        let typeLE = base.loadUnaligned(fromByteOffset: 8, as: UInt32.self)
        let valLE = base.loadUnaligned(fromByteOffset: 12, as: UInt32.self)

        return InputEvent(
            timestamp: UInt64(littleEndian: tsLE),
            inputTypeRaw: UInt32(littleEndian: typeLE),
            inputValue: UInt32(littleEndian: valLE)
        )
    }

    /// Deserialization helper from byte array.
    public static func deserialize(from bytes: [UInt8]) -> InputEvent? {
        guard bytes.count >= 16 else { return nil }
        return bytes.withUnsafeBytes { ptr in
            deserialize(from: ptr)
        }
    }
}
