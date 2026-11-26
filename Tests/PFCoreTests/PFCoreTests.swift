import XCTest
@testable import PFCore

final class PFCoreTests: XCTestCase {

    func testInputEventSerializationRoundTrip() throws {
        let original = InputEvent(
            timestamp: 1_700_000_123_456,
            inputType: .rawByte,
            inputValue: 65 // 'A'
        )

        let bytes = original.serialize()
        XCTAssertEqual(bytes.count, 16, "Event must serialize to exactly 16 bytes (128 bits)")

        let deserialized = InputEvent.deserialize(from: bytes)
        XCTAssertNotNil(deserialized)
        XCTAssertEqual(deserialized?.timestamp, original.timestamp)
        XCTAssertEqual(deserialized?.inputTypeRaw, original.inputTypeRaw)
        XCTAssertEqual(deserialized?.inputValue, original.inputValue)
        XCTAssertEqual(deserialized?.eventType, .rawByte)
    }

    func testAllEventTypesSerialization() throws {
        for type in InputEventType.allCases {
            let event = InputEvent(timestamp: 999_888_777, inputType: type, inputValue: 42)
            let bytes = event.serialize()
            let decoded = InputEvent.deserialize(from: bytes)
            XCTAssertNotNil(decoded)
            XCTAssertEqual(decoded?.eventType, type)
            XCTAssertEqual(decoded?.inputValue, 42)
        }
    }

    func testEventValidation() {
        let validByte = InputEvent.byte(255, timestamp: 100)
        XCTAssertTrue(validByte.validate())

        let invalidByte = InputEvent(timestamp: 100, inputType: .rawByte, inputValue: 256)
        XCTAssertFalse(invalidByte.validate())

        let boundary = InputEvent.boundary(timestamp: 101)
        XCTAssertTrue(boundary.validate())
    }

    func testBinaryEventCodec() throws {
        let codec = BinaryEventCodec()
        let events = [
            InputEvent.byte(72, timestamp: 1000),  // 'H'
            InputEvent.byte(101, timestamp: 1010), // 'e'
            InputEvent.byte(108, timestamp: 1020), // 'l'
            InputEvent.byte(108, timestamp: 1030), // 'l'
            InputEvent.byte(111, timestamp: 1040), // 'o'
            InputEvent.boundary(timestamp: 1050),
        ]

        let encoded = codec.encode(events)
        XCTAssertEqual(encoded.count, events.count * 16)

        let decoded = try codec.decode(encoded, enforceMonotonicity: true)
        XCTAssertEqual(decoded.count, events.count)
        XCTAssertEqual(decoded, events)
    }

    func testStreamingBinaryEventDecoder() throws {
        let streamingDecoder = StreamingBinaryEventDecoder()
        let codec = BinaryEventCodec()

        let events = [
            InputEvent.byte(1, timestamp: 10),
            InputEvent.byte(2, timestamp: 20),
            InputEvent.byte(3, timestamp: 30),
        ]
        let fullBytes = codec.encode(events)

        // Feed in uneven chunks: 10 bytes, 15 bytes, 23 bytes
        let chunk1 = Array(fullBytes[0..<10])
        let chunk2 = Array(fullBytes[10..<25])
        let chunk3 = Array(fullBytes[25..<48])

        let res1 = try streamingDecoder.feed(chunk1)
        XCTAssertEqual(res1.count, 0) // Only 10 bytes, need 16

        let res2 = try streamingDecoder.feed(chunk2)
        XCTAssertEqual(res2.count, 1) // 10 + 15 = 25 bytes -> 1 event (16 bytes), 9 remaining
        XCTAssertEqual(res2[0], events[0])

        let res3 = try streamingDecoder.feed(chunk3)
        XCTAssertEqual(res3.count, 2) // 9 + 23 = 32 bytes -> 2 events
        XCTAssertEqual(res3[0], events[1])
        XCTAssertEqual(res3[1], events[2])
    }

    func testEventRingBuffer() throws {
        let buffer = EventRingBuffer(capacity: 4, policy: .dropOldest)
        XCTAssertEqual(buffer.capacity, 4)
        XCTAssertTrue(buffer.isEmpty)

        try buffer.enqueue(InputEvent.byte(1, timestamp: 1))
        try buffer.enqueue(InputEvent.byte(2, timestamp: 2))
        try buffer.enqueue(InputEvent.byte(3, timestamp: 3))
        try buffer.enqueue(InputEvent.byte(4, timestamp: 4))
        XCTAssertTrue(buffer.isFull)
        XCTAssertEqual(buffer.count, 4)

        // Enqueue 5th element with dropOldest policy
        try buffer.enqueue(InputEvent.byte(5, timestamp: 5))
        XCTAssertEqual(buffer.count, 4)

        // Dequeued items should be 2, 3, 4, 5 (1 was dropped)
        let first = buffer.dequeue()
        XCTAssertEqual(first?.inputValue, 2)

        let rest = buffer.dequeueBatch(maxCount: 10)
        XCTAssertEqual(rest.count, 3)
        XCTAssertEqual(rest.map { $0.inputValue }, [3, 4, 5])
        XCTAssertTrue(buffer.isEmpty)
    }

    func testRingBufferOverflowError() throws {
        let buffer = EventRingBuffer(capacity: 2, policy: .errorOnOverflow)
        try buffer.enqueue(InputEvent.byte(1, timestamp: 1))
        try buffer.enqueue(InputEvent.byte(2, timestamp: 2))
        XCTAssertThrowsError(try buffer.enqueue(InputEvent.byte(3, timestamp: 3))) { error in
            XCTAssertEqual(error as? RingBufferError, RingBufferError.bufferOverflow)
        }
    }
}
