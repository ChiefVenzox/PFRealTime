import Foundation
import MLX
import PFCore

/// Represents the persistent hidden neural state across all layers of the model.
/// State tensor shape: [numLayers, batchSize, hiddenDim].
public final class NeuralState: @unchecked Sendable {
    public let numLayers: Int
    public let batchSize: Int
    public let hiddenDim: Int

    /// Tensor holding the hidden states for all layers: [numLayers, batchSize, hiddenDim]
    public var state: MLXArray

    /// Last recorded input timestamp for computing delta time (in microseconds).
    public var lastTimestamp: UInt64?

    /// Initializes a zero neural state.
    public init(numLayers: Int, batchSize: Int = 1, hiddenDim: Int, initialTimestamp: UInt64? = nil) {
        self.numLayers = numLayers
        self.batchSize = batchSize
        self.hiddenDim = hiddenDim
        self.lastTimestamp = initialTimestamp
        self.state = MLXArray.zeros([numLayers, batchSize, hiddenDim])
    }

    /// Initializes with an existing MLXArray tensor.
    public init(state: MLXArray, lastTimestamp: UInt64? = nil) {
        let shape = state.shape
        precondition(shape.count == 3, "State tensor must have 3 dimensions [layers, batch, hiddenDim]")
        self.numLayers = shape[0]
        self.batchSize = shape[1]
        self.hiddenDim = shape[2]
        self.lastTimestamp = lastTimestamp
        self.state = state
    }

    /// Resets the persistent state to zero while preserving dimensions.
    public func reset(toTimestamp: UInt64? = nil) {
        self.state = MLXArray.zeros([numLayers, batchSize, hiddenDim])
        self.lastTimestamp = toTimestamp
    }

    /// Creates an independent detached deep copy of the neural state.
    public func clone() -> NeuralState {
        eval(state)
        return NeuralState(state: state, lastTimestamp: lastTimestamp)
    }

    /// Detaches the state tensor from the autograd computational graph (for TBPTT chunk boundaries).
    public func detached() -> NeuralState {
        eval(state)
        // Creating a new MLXArray from evaluated data detaches the computation graph
        return NeuralState(state: state, lastTimestamp: lastTimestamp)
    }

    /// Memory footprint of the persistent neural state in bytes.
    public var memoryFootprintBytes: Int {
        numLayers * batchSize * hiddenDim * MemoryLayout<Float>.size
    }
}

/// A ring buffer of NeuralState snapshots used for bounded state rollback and backspace revisions.
public final class StateSnapshotRing: @unchecked Sendable {
    private let capacity: Int
    private var snapshots: [(timestamp: UInt64, state: NeuralState)] = []
    private let lock = NSLock()

    public init(capacity: Int = 128) {
        self.capacity = max(capacity, 4)
    }

    /// Saves a snapshot of the current state.
    public func save(timestamp: UInt64, state: NeuralState) {
        lock.lock()
        defer { lock.unlock() }

        if snapshots.count >= capacity {
            snapshots.removeFirst()
        }
        snapshots.append((timestamp: timestamp, state: state.clone()))
    }

    /// Rolls back the state to the nearest snapshot at or before targetTimestamp,
    /// or returns nil if no suitable snapshot exists.
    public func rollback(toTimestamp targetTimestamp: UInt64) -> NeuralState? {
        lock.lock()
        defer { lock.unlock() }

        guard !snapshots.isEmpty else { return nil }

        // Find last snapshot with timestamp <= targetTimestamp
        for i in (0..<snapshots.count).reversed() {
            if snapshots[i].timestamp <= targetTimestamp {
                let chosen = snapshots[i].state.clone()
                // Drop newer snapshots
                snapshots.removeSubrange((i + 1)..<snapshots.count)
                return chosen
            }
        }

        // If all snapshots are newer, return the oldest available
        let oldest = snapshots[0].state.clone()
        snapshots.removeAll(keepingCapacity: true)
        return oldest
    }

    /// Rolls back the state by `steps` steps.
    public func rollback(steps: Int) -> NeuralState? {
        lock.lock()
        defer { lock.unlock() }

        guard !snapshots.isEmpty else { return nil }
        let targetIndex = max(0, snapshots.count - 1 - steps)
        let chosen = snapshots[targetIndex].state.clone()
        snapshots.removeSubrange(targetIndex..<snapshots.count)
        return chosen
    }

    public func clear() {
        lock.lock()
        defer { lock.unlock() }
        snapshots.removeAll(keepingCapacity: true)
    }
}
