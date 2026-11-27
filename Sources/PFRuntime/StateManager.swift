import Foundation
import MLX
import PFCore
import PFNeural

/// Live persistent state manager maintaining neural state history, snapshots, and rollback for input revisions.
public final class StateManager: @unchecked Sendable {
    public let model: PFRealTimeModel
    public let snapshotCapacity: Int
    public private(set) var currentState: NeuralState
    public private(set) var lastLogits: MLXArray?
    private var snapshots: [NeuralState] = []
    public private(set) var tokenHistory: [Int] = []
    public private(set) var timestampHistory: [UInt64] = []
    private let lock = NSLock()

    public init(model: PFRealTimeModel, snapshotCapacity: Int = 256) {
        self.model = model
        self.snapshotCapacity = snapshotCapacity
        self.currentState = model.createInitialState()
        self.lastLogits = nil
    }

    /// Advances the persistent neural state by one token and records a snapshot.
    public func ingestToken(_ token: Int, timestamp: UInt64) -> MLXArray {
        lock.lock()
        defer { lock.unlock() }

        let logits = model.forwardStep(token: token, timestamp: timestamp, state: &currentState)
        eval(currentState.state, logits)
        self.lastLogits = logits

        snapshots.append(currentState.clone())
        if snapshots.count > snapshotCapacity {
            snapshots.removeFirst()
        }

        tokenHistory.append(token)
        timestampHistory.append(timestamp)
        return logits
    }

    /// Rolls back the neural state by `count` tokens (e.g. for backspace revisions).
    public func rollback(count: Int) {
        lock.lock()
        defer { lock.unlock() }

        guard count > 0 && !tokenHistory.isEmpty else { return }
        let rollbackCount = min(count, tokenHistory.count)

        tokenHistory.removeLast(rollbackCount)
        timestampHistory.removeLast(rollbackCount)

        if rollbackCount <= snapshots.count {
            snapshots.removeLast(rollbackCount)
        } else {
            snapshots.removeAll(keepingCapacity: true)
        }

        if let lastSnapshot = snapshots.last {
            currentState = lastSnapshot.clone()
        } else {
            currentState = model.createInitialState()
        }
        self.lastLogits = nil
    }

    /// Resets the persistent state and history.
    public func reset(toTimestamp: UInt64? = nil) {
        lock.lock()
        defer { lock.unlock() }

        currentState.reset(toTimestamp: toTimestamp)
        snapshots.removeAll(keepingCapacity: true)
        tokenHistory.removeAll(keepingCapacity: true)
        timestampHistory.removeAll(keepingCapacity: true)
        self.lastLogits = nil
    }
}
