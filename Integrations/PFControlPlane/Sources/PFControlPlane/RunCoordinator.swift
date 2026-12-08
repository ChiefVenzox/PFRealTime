import Foundation
import SwiftState

public enum RunPhase: String, Codable, Sendable {
    case idle
    case running
    case verifyingCheckpoint
    case completed
    case stopped
    case failed
}

public struct RunSnapshot: State {
    public var phase: RunPhase = .idle
    public var step: Int = 0
    public var checkpointSHA256: String?
    public var stopSignal: String?
    public var error: String?

    public init() {}
}

public enum RunAction: Action {
    case started
    case advanced(Int)
    case processExited(Int32)
    case gracefulStop(String)
    case checkpointVerified(String)
    case failed(String)
}

/// Small control state only; neural tensors and optimizer state stay in PFRealTime's Metal process.
@MainActor
public final class RunCoordinator {
    public let store: Store<RunSnapshot>

    public init() {
        store = Store(initialState: RunSnapshot()) { state, action in
            guard let action = action as? RunAction else { return }
            switch action {
            case .started where state.phase == .idle:
                state.phase = .running
            case .advanced(let step) where state.phase == .running && step > state.step:
                state.step = step
            case .processExited(0) where state.phase == .running:
                state.phase = .verifyingCheckpoint
            case .gracefulStop(let signal) where state.phase == .running:
                state.stopSignal = signal
            case .processExited(let code) where state.phase == .running:
                state.phase = .failed
                state.error = "pfcli exited with status \(code)"
            case .checkpointVerified(let sha) where state.phase == .verifyingCheckpoint:
                state.checkpointSHA256 = sha
                state.phase = state.stopSignal == nil ? .completed : .stopped
            case .failed(let message) where state.phase != .completed:
                state.error = message
                state.phase = .failed
            default:
                break
            }
        }
    }

    public var snapshot: RunSnapshot { store.state }
    public func dispatch(_ action: RunAction) { store.dispatch(action) }
}
