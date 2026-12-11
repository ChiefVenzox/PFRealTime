import Foundation
import SwiftState

public enum RunPhase: String, Codable, Sendable {
    case idle
    case preparing
    case running
    case evaluating
    case checkpointing
    case verifyingCheckpoint
    case completed
    case stopped
    case failed
}

public struct RunSnapshot: State, Codable {
    public var phase: RunPhase = .idle
    public var step: Int = 0
    public var experimentID: String?
    public var checkpointID: String?
    public var checkpointSHA256: String?
    public var stopSignal: String?
    public var failureCode: String?
    public var error: String?

    public init() {}
}

public enum RunAction: Action {
    case prepare(String)
    case begin
    case started
    case advanced(Int)
    case evaluate
    case checkpoint(String)
    case verifyCheckpoint
    case processExited(Int32)
    case gracefulStop(String)
    case checkpointVerified(String)
    case completed
    case failed(String)
    case failedWithCode(String, String)
}

/// Small control state only; neural tensors and optimizer state stay in PFRealTime's Metal process.
@MainActor
public final class RunCoordinator {
    public let store: Store<RunSnapshot>

    public init(initialState: RunSnapshot = RunSnapshot()) {
        store = Store(initialState: initialState) { state, action in
            guard let action = action as? RunAction else { return }
            switch action {
            case .prepare(let id) where state.phase == .idle && !id.isEmpty:
                state.experimentID = id
                state.phase = .preparing
            case .begin where state.phase == .preparing:
                state.phase = .running
            case .started where state.phase == .idle:
                state.phase = .running
            case .advanced(let step) where state.phase == .running && step > state.step:
                state.step = step
            case .evaluate where state.phase == .running:
                state.phase = .evaluating
            case .checkpoint(let id) where (state.phase == .running || state.phase == .evaluating) && !id.isEmpty:
                state.checkpointID = id
                state.phase = .checkpointing
            case .verifyCheckpoint where state.phase == .checkpointing:
                state.phase = .verifyingCheckpoint
            case .processExited(0) where state.phase == .running || state.phase == .evaluating || state.phase == .checkpointing:
                state.phase = .verifyingCheckpoint
            case .gracefulStop(let signal) where state.phase == .running || state.phase == .evaluating || state.phase == .checkpointing:
                state.stopSignal = signal
            case .processExited(let code) where state.phase == .running || state.phase == .evaluating || state.phase == .checkpointing:
                state.phase = .failed
                state.failureCode = "process_exit"
                state.error = "pfcli exited with status \(code)"
            case .checkpointVerified(let sha) where state.phase == .verifyingCheckpoint:
                state.checkpointSHA256 = sha
                state.phase = state.stopSignal == nil ? .completed : .stopped
            case .completed where state.phase == .verifyingCheckpoint && state.checkpointSHA256 != nil:
                state.phase = .completed
            case .failed(let message) where state.phase != .completed:
                state.error = message
                state.failureCode = "run_failed"
                state.phase = .failed
            case .failedWithCode(let code, let message) where state.phase != .completed:
                state.error = message
                state.failureCode = code
                state.phase = .failed
            default:
                break
            }
        }
    }

    public var snapshot: RunSnapshot { store.state }
    @discardableResult
    public func dispatch(_ action: RunAction) -> Bool {
        let before = store.state
        store.dispatch(action)
        let after = store.state
        return before.phase != after.phase || before.step != after.step ||
            before.stopSignal != after.stopSignal || before.error != after.error
    }

    public var resumeEligible: Bool {
        let state = store.state
        return state.phase == .stopped && state.experimentID != nil &&
            state.checkpointID != nil && state.checkpointSHA256?.count == 64
    }

    public func validateResume(at checkpointDirectory: URL) throws -> Bool {
        guard resumeEligible else { return false }
        let report = try CheckpointVerifier.verify(at: checkpointDirectory)
        return report.weightsSHA256 == store.state.checkpointSHA256
    }

    public func persist(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try encoder.encode(store.state).write(to: url, options: .atomic)
    }

    public static func restore(from url: URL) throws -> RunCoordinator {
        let state = try JSONDecoder().decode(RunSnapshot.self, from: Data(contentsOf: url))
        return RunCoordinator(initialState: state)
    }
}
