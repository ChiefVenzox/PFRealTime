import Foundation

/// Binary codec for encoding and decoding streams of 128-bit InputEvents.
public struct BinaryEventCodec: Sendable {

    public enum CodecError: Error, Equatable, Sendable {
        case bufferUnderflow(expected: Int, actual: Int)
        case invalidEventStructure(byteOffset: Int)
        case nonMonotonicTimestamp(previous: UInt64, current: UInt64, index: Int)
    }

    public init() {}

    /// Encodes a slice of events into contiguous binary bytes (16 bytes per event).
    public func encode(_ events: [InputEvent]) -> [UInt8] {
        var output = [UInt8]()
        output.reserveCapacity(events.count * 16)
        for event in events {
            output.append(contentsOf: event.serialize())
        }
        return output
    }

    /// Decodes a contiguous byte buffer into an array of InputEvents.
    /// - Parameters:
    ///   - bytes: Contiguous bytes to decode.
    ///   - enforceMonotonicity: If true, checks that timestamps do not decrease.
    public func decode(_ bytes: [UInt8], enforceMonotonicity: Bool = false) throws -> [InputEvent] {
        guard bytes.count % 16 == 0 else {
            throw CodecError.bufferUnderflow(
                expected: (bytes.count / 16 + 1) * 16,
                actual: bytes.count
            )
        }

        let eventCount = bytes.count / 16
        var events = [InputEvent]()
        events.reserveCapacity(eventCount)

        var lastTimestamp: UInt64 = 0

        try bytes.withUnsafeBytes { rawBuffer in
            for i in 0..<eventCount {
                let slice = UnsafeRawBufferPointer(
                    rebasing: rawBuffer[i * 16..<(i + 1) * 16]
                )
                guard let event = InputEvent.deserialize(from: slice) else {
                    throw CodecError.invalidEventStructure(byteOffset: i * 16)
                }
                guard event.validate() else {
                    throw CodecError.invalidEventStructure(byteOffset: i * 16)
                }

                if enforceMonotonicity && i > 0 {
                    if event.timestamp < lastTimestamp {
                        throw CodecError.nonMonotonicTimestamp(
                            previous: lastTimestamp,
                            current: event.timestamp,
                            index: i
                        )
                    }
                }
                lastTimestamp = event.timestamp
                events.append(event)
            }
        }
        return events
    }
}

/// An incremental stream decoder that buffers partial 16-byte frames.
public final class StreamingBinaryEventDecoder: @unchecked Sendable {
    private var buffer: [UInt8] = []
    private let lock = NSLock()
    private let codec = BinaryEventCodec()

    public init() {}

    /// Appends incoming raw bytes and extracts all complete 16-byte events.
    public func feed(_ newBytes: [UInt8]) throws -> [InputEvent] {
        lock.lock()
        defer { lock.unlock() }

        buffer.append(contentsOf: newBytes)
        let completeByteCount = (buffer.count / 16) * 16
        guard completeByteCount > 0 else {
            return []
        }

        let chunkToDecode = Array(buffer[0..<completeByteCount])
        buffer.removeSubrange(0..<completeByteCount)

        return try codec.decode(chunkToDecode, enforceMonotonicity: false)
    }

    /// Resets the internal buffer.
    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        buffer.removeAll(keepingCapacity: true)
    }
}
