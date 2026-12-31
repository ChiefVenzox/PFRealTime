import Foundation
import SwiftState
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Thread-safe recorder for POSIX stop signals forwarded to a managed `pfcli` process.
public final class ForwardedSignalRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var _lastSignal: String?

    public init() {}

    public static func signalName(for signalNumber: Int32) -> String? {
        switch signalNumber {
        case SIGINT: return "SIGINT"
        case SIGTERM: return "SIGTERM"
        default: return nil
        }
    }

    @discardableResult
    public func record(signalNumber: Int32) -> String? {
        guard let name = Self.signalName(for: signalNumber) else { return nil }
        record(signalName: name)
        return name
    }

    public func record(signalName: String) {
        guard signalName == "SIGINT" || signalName == "SIGTERM" else { return }
        lock.lock()
        if _lastSignal == nil {
            _lastSignal = signalName
        }
        lock.unlock()
    }

    public var lastSignal: String? {
        lock.lock()
        defer { lock.unlock() }
        return _lastSignal
    }
}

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
    public var executablePath: String?
    public var launchArguments: [String]?

    public init() {}
}

public enum RunAction: Action {
    case prepare(String)
    case begin
    case started
    case configureLaunch(executablePath: String, launchArguments: [String])
    case advanced(Int)
    case syncVerifiedStep(Int)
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

public struct RunStatusReport: Codable, Sendable {
    public let phase: RunPhase
    public let step: Int
    public let stopSignal: String?
    public let experimentID: String?
    public let checkpointID: String?
    public let checkpointSHA256: String?
    public let executablePath: String?
    public let launchArguments: [String]?
    public let checkpointVerified: Bool
    public let verifiedCheckpointStep: Int?
    public let verifiedCheckpointSHA256: String?
    public let verificationError: String?
    public let resumeEligible: Bool
    public let failureCode: String?
    public let error: String?
}

public struct ResumeLaunchPlan: Sendable {
    public let experimentID: String
    public let previousStep: Int
    public let executablePath: String
    public let launchArguments: [String]
    public let checkpointRoot: URL
}

public enum ResumeValidationError: Error, CustomStringConvertible, Sendable {
    case alreadyCompleted
    case runFailed(String?)
    case notResumeEligible(RunPhase)
    case checkpointVerificationFailed(String)
    case checkpointDigestMismatch
    case missingLaunchArguments

    public var description: String {
        switch self {
        case .alreadyCompleted:
            return "Run is already completed and cannot be resumed. Inspect it with 'pfcontrol status <checkpoint-dir>' or start a new run with 'pfcontrol run'."
        case .runFailed(let detail):
            let suffix = detail.map { " (\($0))" } ?? ""
            return "Previous run failed\(suffix) and cannot be resumed automatically. Verify the checkpoint with 'pfcontrol verify-checkpoint <checkpoint-dir>/latest' or start a new run."
        case .notResumeEligible(let phase):
            return "Run in phase '\(phase.rawValue)' is not eligible for resume. Only gracefully stopped runs with a verified checkpoint can be resumed."
        case .checkpointVerificationFailed(let reason):
            return "Checkpoint verification failed: \(reason). Refusing to resume; inspect the checkpoint with 'pfcontrol verify-checkpoint <checkpoint-dir>/latest'."
        case .checkpointDigestMismatch:
            return "Checkpoint SHA-256 at '<checkpoint-dir>/latest' does not match run_state.json. Refusing to resume; inspect with 'pfcontrol status <checkpoint-dir>'."
        case .missingLaunchArguments:
            return "Saved run_state.json does not include launchArguments. Pass explicit pfcli arguments after '--', e.g. 'pfcontrol resume <checkpoint-dir> -- train-sustained ...'."
        }
    }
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
            case .configureLaunch(let executablePath, let launchArguments) where state.phase == .idle || state.phase == .preparing || state.phase == .running:
                state.executablePath = executablePath
                state.launchArguments = launchArguments
            case .advanced(let step) where state.phase == .running && step > state.step:
                state.step = step
            case .syncVerifiedStep(let step) where state.phase == .verifyingCheckpoint && step > state.step:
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
            before.stopSignal != after.stopSignal || before.error != after.error ||
            before.executablePath != after.executablePath || before.launchArguments != after.launchArguments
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

    /// Inspects `run_state.json` and verifies `<checkpoint-dir>/latest` without mutating the checkpoint.
    public static func inspectStatus(at checkpointRoot: URL) throws -> RunStatusReport {
        let stateURL = checkpointRoot.appendingPathComponent("run_state.json")
        let coordinator = try restore(from: stateURL)
        let state = coordinator.snapshot
        let latestDir = checkpointRoot.appendingPathComponent("latest")

        var checkpointVerified = false
        var verifiedStep: Int?
        var verifiedSHA256: String?
        var verificationError: String?
        var validatedResume = false

        do {
            let report = try CheckpointVerifier.verify(at: latestDir)
            checkpointVerified = true
            verifiedStep = report.step
            verifiedSHA256 = report.weightsSHA256
            if coordinator.resumeEligible {
                validatedResume = try coordinator.validateResume(at: latestDir)
                if !validatedResume {
                    verificationError = "checkpoint SHA-256 does not match run_state.json"
                }
            }
        } catch {
            verificationError = "\(error)"
        }

        return RunStatusReport(
            phase: state.phase,
            step: state.step,
            stopSignal: state.stopSignal,
            experimentID: state.experimentID,
            checkpointID: state.checkpointID,
            checkpointSHA256: state.checkpointSHA256,
            executablePath: state.executablePath,
            launchArguments: state.launchArguments,
            checkpointVerified: checkpointVerified,
            verifiedCheckpointStep: verifiedStep,
            verifiedCheckpointSHA256: verifiedSHA256,
            verificationError: verificationError,
            resumeEligible: coordinator.resumeEligible && validatedResume,
            failureCode: state.failureCode,
            error: state.error
        )
    }

    /// Restores `run_state.json`, validates `<checkpoint-dir>/latest`, and builds the relaunch plan.
    public static func prepareResume(
        at checkpointRoot: URL,
        executableOverride: String? = nil,
        extraArguments: [String] = []
    ) throws -> ResumeLaunchPlan {
        let stateURL = checkpointRoot.appendingPathComponent("run_state.json")
        let coordinator = try restore(from: stateURL)
        let state = coordinator.snapshot

        switch state.phase {
        case .completed:
            throw ResumeValidationError.alreadyCompleted
        case .failed:
            throw ResumeValidationError.runFailed(state.error ?? state.failureCode)
        default:
            break
        }

        guard coordinator.resumeEligible else {
            throw ResumeValidationError.notResumeEligible(state.phase)
        }

        let latestDir = checkpointRoot.appendingPathComponent("latest")
        let valid: Bool
        do {
            valid = try coordinator.validateResume(at: latestDir)
        } catch {
            throw ResumeValidationError.checkpointVerificationFailed("\(error)")
        }
        guard valid else {
            throw ResumeValidationError.checkpointDigestMismatch
        }

        let executable = executableOverride ?? state.executablePath ?? ".build/release/pfcli"
        var resolvedArguments: [String]
        if let saved = state.launchArguments, !saved.isEmpty {
            resolvedArguments = saved + extraArguments
        } else if !extraArguments.isEmpty {
            resolvedArguments = extraArguments
        } else {
            throw ResumeValidationError.missingLaunchArguments
        }

        if !resolvedArguments.contains("--checkpoint-dir") {
            resolvedArguments.append(contentsOf: ["--checkpoint-dir", checkpointRoot.path])
        }
        if !resolvedArguments.contains("--resume") {
            resolvedArguments.append("--resume")
        }

        return ResumeLaunchPlan(
            experimentID: state.experimentID ?? UUID().uuidString,
            previousStep: state.step,
            executablePath: executable,
            launchArguments: resolvedArguments,
            checkpointRoot: checkpointRoot
        )
    }
}
