import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

public enum ProcessingMode: Sendable {
    case accumulating
    case promptComplete
    case generating
}

/// Dispatches raw 128-bit InputEvents to neural state updates, revisions, or generation triggers.
public final class EventProcessor: @unchecked Sendable {
    public let stateManager: StateManager
    public let ringBuffer: EventRingBuffer
    public private(set) var mode: ProcessingMode = .accumulating
    private let lock = NSLock()

    public init(stateManager: StateManager, ringBuffer: EventRingBuffer) {
        self.stateManager = stateManager
        self.ringBuffer = ringBuffer
    }

    /// Ingests a single event and dispatches according to its 128-bit category.
    @discardableResult
    public func processEvent(_ event: InputEvent) -> MLXArray? {
        lock.lock()
        defer { lock.unlock() }

        guard let type = event.eventType else { return nil }

        switch type {
        case .rawByte, .numeric, .symbol:
            mode = .accumulating
            return stateManager.ingestToken(event.neuralTokenId, timestamp: event.timestamp)

        case .sequenceBoundary:
            mode = .promptComplete
            return stateManager.ingestToken(event.neuralTokenId, timestamp: event.timestamp)

        case .inputRevision:
            let count = max(1, Int(event.inputValue))
            stateManager.rollback(count: count)
            return nil

        case .stateReset:
            stateManager.reset(toTimestamp: event.timestamp)
            mode = .accumulating
            return nil

        case .generateRequest:
            mode = .generating
            return nil

        case .control, .audioSample:
            return nil
        }
    }

    /// Drains all available events from the ring buffer.
    public func drainRingBuffer() -> Int {
        var processedCount = 0
        while let event = ringBuffer.dequeue() {
            processEvent(event)
            processedCount += 1
        }
        return processedCount
    }
}
