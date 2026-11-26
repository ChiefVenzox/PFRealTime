import Foundation

/// Policy for handling event ingestion when the ring buffer reaches maximum capacity.
public enum BackpressurePolicy: Sendable {
    case dropOldest
    case dropNewest
    case errorOnOverflow
}

public enum RingBufferError: Error, Equatable, Sendable {
    case bufferOverflow
}

/// A thread-safe, low-allocation ring buffer for 128-bit InputEvents.
public final class EventRingBuffer: @unchecked Sendable {
    private let capacityMask: Int
    private let backingCapacity: Int
    private var storage: [InputEvent]

    private var head: Int = 0 // Write index
    private var tail: Int = 0 // Read index
    private var elementCount: Int = 0

    private let lock = NSLock()
    public let backpressurePolicy: BackpressurePolicy

    /// Initializes a ring buffer with a power-of-2 capacity.
    /// - Parameters:
    ///   - requestedCapacity: Desired capacity. Will be rounded up to the nearest power of 2.
    ///   - policy: Backpressure strategy when full.
    public init(capacity requestedCapacity: Int = 4096, policy: BackpressurePolicy = .dropOldest) {
        var cap = 2
        while cap < requestedCapacity {
            cap <<= 1
        }
        self.backingCapacity = cap
        self.capacityMask = cap - 1
        self.backpressurePolicy = policy

        let dummy = InputEvent(timestamp: 0, inputTypeRaw: 0, inputValue: 0)
        self.storage = [InputEvent](repeating: dummy, count: cap)
    }

    /// The total capacity of the ring buffer.
    public var capacity: Int {
        backingCapacity
    }

    /// The current number of queued events.
    public var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return elementCount
    }

    /// True if the buffer contains no events.
    public var isEmpty: Bool {
        lock.lock()
        defer { lock.unlock() }
        return elementCount == 0
    }

    /// True if the buffer is at maximum capacity.
    public var isFull: Bool {
        lock.lock()
        defer { lock.unlock() }
        return elementCount == backingCapacity
    }

    /// Enqueues a single event into the ring buffer.
    @discardableResult
    public func enqueue(_ event: InputEvent) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }

        if elementCount == backingCapacity {
            switch backpressurePolicy {
            case .errorOnOverflow:
                throw RingBufferError.bufferOverflow
            case .dropNewest:
                return false
            case .dropOldest:
                // Advance tail to drop oldest
                tail = (tail + 1) & capacityMask
                elementCount -= 1
            }
        }

        storage[head] = event
        head = (head + 1) & capacityMask
        elementCount += 1
        return true
    }

    /// Enqueues a batch of events. Returns the count of successfully enqueued events.
    @discardableResult
    public func enqueueBatch(_ events: [InputEvent]) throws -> Int {
        var count = 0
        for event in events {
            if try enqueue(event) {
                count += 1
            }
        }
        return count
    }

    /// Dequeues the next available event, or returns nil if empty.
    public func dequeue() -> InputEvent? {
        lock.lock()
        defer { lock.unlock() }

        guard elementCount > 0 else {
            return nil
        }

        let event = storage[tail]
        tail = (tail + 1) & capacityMask
        elementCount -= 1
        return event
    }

    /// Dequeues up to `maxCount` events into an array.
    public func dequeueBatch(maxCount: Int) -> [InputEvent] {
        lock.lock()
        defer { lock.unlock() }

        let n = min(maxCount, elementCount)
        guard n > 0 else { return [] }

        var results = [InputEvent]()
        results.reserveCapacity(n)

        for _ in 0..<n {
            results.append(storage[tail])
            tail = (tail + 1) & capacityMask
        }
        elementCount -= n
        return results
    }

    /// Clears all events in the buffer.
    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        head = 0
        tail = 0
        elementCount = 0
    }
}
