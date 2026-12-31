import Foundation
import Dispatch
import PFControlPlane

@main
@MainActor
enum PFControlCLI {
    private static let usageText = """
    Usage: pfcontrol <command> [options]

    Commands:
      run [--pfcli <executable>] -- <pfcli arguments>
          Launch pfcli, forward SIGINT/SIGTERM, track lifecycle in run_state.json,
          and verify <checkpoint-dir>/latest after exit.
      status <checkpoint-dir> [--json]
          Inspect run_state.json and verify <checkpoint-dir>/latest without mutating
          the checkpoint. Reports phase, step, stop signal, SHA-256, and resume eligibility.
      resume <checkpoint-dir> [--pfcli <executable>] [-- <extra-args>]
          Restore run_state.json, verify <checkpoint-dir>/latest via SHA-256, and
          relaunch pfcli with saved arguments (or explicit overrides).
      verify-checkpoint <directory>
          Verify checkpoint metadata, weights SHA-256, and integrity manifest.
      write-manifest <directory>
          Create and verify an integrity manifest sidecar for a checkpoint directory.
      benchmark-control <transitions>
          Benchmark SwiftState control-plane transitions (1...1000000).
      help, --help, -h
          Print this help message and exit with status 0.
    """

    static func main() {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            guard let command = arguments.first else {
                throw UsageError(usageText)
            }
            switch command {
            case "--help", "-h", "help":
                print(usageText)
                return
            case "verify-checkpoint":
                guard arguments.count == 2 else { throw UsageError("verify-checkpoint requires one directory") }
                let report = try CheckpointVerifier.verify(at: URL(fileURLWithPath: arguments[1]))
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(report), as: UTF8.self))
            case "write-manifest":
                guard arguments.count == 2 else { throw UsageError("write-manifest requires one directory") }
                let directory = URL(fileURLWithPath: arguments[1])
                _ = try CheckpointVerifier.createManifest(at: directory)
                let report = try CheckpointVerifier.verify(at: directory)
                print("pfcontrol: verified manifest v\(report.manifestVersion ?? 0), \(report.verifiedFiles.count) files")
            case "benchmark-control":
                guard arguments.count == 2, let count = Int(arguments[1]), (1...1_000_000).contains(count) else {
                    throw UsageError("benchmark-control requires 1...1000000 transitions")
                }
                let coordinator = RunCoordinator()
                coordinator.dispatch(.prepare("control-overhead"))
                coordinator.dispatch(.begin)
                let start = DispatchTime.now().uptimeNanoseconds
                for step in 1...count { coordinator.dispatch(.advanced(step)) }
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                let report: [String: Any] = ["transitions": count, "elapsedSeconds": elapsed,
                                             "microsecondsPerTransition": elapsed * 1e6 / Double(count),
                                             "finalStep": coordinator.snapshot.step,
                                             "scope": "control-state only; no neural byte execution"]
                let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
                print(String(decoding: data, as: UTF8.self))
            case "status":
                try status(Array(arguments.dropFirst()))
            case "resume":
                try resume(Array(arguments.dropFirst()))
            case "run":
                try run(Array(arguments.dropFirst()))
            default:
                throw UsageError("Unknown command: \(command)\n\n\(usageText)")
            }
        } catch {
            fputs("pfcontrol: \(error)\n", stderr)
            exit(1)
        }
    }

    private static func status(_ rawArguments: [String]) throws {
        var jsonOutput = false
        var positional: [String] = []
        for arg in rawArguments {
            if arg == "--json" {
                jsonOutput = true
            } else {
                positional.append(arg)
            }
        }
        guard positional.count == 1 else {
            throw UsageError("Usage: pfcontrol status <checkpoint-dir> [--json]")
        }
        let checkpointRoot = URL(fileURLWithPath: positional[0])
        let report = try RunCoordinator.inspectStatus(at: checkpointRoot)
        if jsonOutput {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
        } else {
            print("phase: \(report.phase.rawValue)")
            print("step: \(report.step)")
            print("stop_signal: \(report.stopSignal ?? "none")")
            print("checkpoint_sha256: \(report.checkpointSHA256 ?? "missing")")
            print("checkpoint_verified: \(report.checkpointVerified)")
            if let verifiedStep = report.verifiedCheckpointStep {
                print("verified_checkpoint_step: \(verifiedStep)")
            }
            print("resume_eligible: \(report.resumeEligible)")
            if let verificationError = report.verificationError {
                print("verification_error: \(verificationError)")
            }
            if let error = report.error {
                print("error: \(error)")
            }
        }
    }

    private static func resume(_ rawArguments: [String]) throws {
        var args = rawArguments
        guard !args.isEmpty else {
            throw UsageError("Usage: pfcontrol resume <checkpoint-dir> [--pfcli <executable>] [-- <extra-args>]")
        }
        let checkpointRoot = URL(fileURLWithPath: args.removeFirst())
        var executableOverride: String?
        var extraArguments: [String] = []

        while !args.isEmpty {
            let token = args.removeFirst()
            if token == "--" {
                extraArguments = args
                break
            } else if token == "--pfcli" {
                guard !args.isEmpty else {
                    throw UsageError("resume: --pfcli requires an executable path")
                }
                executableOverride = args.removeFirst()
            } else {
                throw UsageError("resume: unexpected argument '\(token)'. Pass extra pfcli arguments after '--'.")
            }
        }

        let plan = try RunCoordinator.prepareResume(
            at: checkpointRoot,
            executableOverride: executableOverride,
            extraArguments: extraArguments
        )
        try executeManagedRun(
            executable: plan.executablePath,
            args: plan.launchArguments,
            checkpointRoot: plan.checkpointRoot,
            experimentID: plan.experimentID,
            initialStep: plan.previousStep
        )
    }

    private static func run(_ rawArguments: [String]) throws {
        var args = rawArguments
        var executable = ".build/release/pfcli"
        if args.count >= 2 && args[0] == "--pfcli" {
            executable = args[1]
            args.removeFirst(2)
        }
        if args.first == "--" { args.removeFirst() }
        guard !args.isEmpty else { throw UsageError("run requires pfcli arguments") }
        guard let checkpointFlag = args.firstIndex(of: "--checkpoint-dir"), checkpointFlag + 1 < args.count else {
            throw UsageError("run requires an explicit --checkpoint-dir for post-run verification")
        }
        let checkpointRoot = URL(fileURLWithPath: args[checkpointFlag + 1])
        try executeManagedRun(
            executable: executable,
            args: args,
            checkpointRoot: checkpointRoot,
            experimentID: UUID().uuidString,
            initialStep: 0
        )
    }

    private static func executeManagedRun(
        executable: String,
        args: [String],
        checkpointRoot: URL,
        experimentID: String,
        initialStep: Int
    ) throws {
        let stateURL = checkpointRoot.appendingPathComponent("run_state.json")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        let coordinator = RunCoordinator()
        try process.run()
        defer { if process.isRunning { process.terminate() } }
        let signals = SignalForwarder(process: process)
        signals.install()
        defer { signals.cancel() }
        coordinator.dispatch(.prepare(experimentID))
        coordinator.dispatch(.begin)
        coordinator.dispatch(.configureLaunch(executablePath: executable, launchArguments: args))
        if initialStep > 0 {
            coordinator.dispatch(.advanced(initialStep))
        }
        try coordinator.persist(to: stateURL)
        pipe.fileHandleForWriting.closeFile()
        var pending = ""
        while true {
            let data = pipe.fileHandleForReading.availableData
            if let forwarded = signals.recordedSignal, coordinator.dispatch(.gracefulStop(forwarded)) {
                try coordinator.persist(to: stateURL)
            }
            if data.isEmpty { break }
            let chunk = String(decoding: data, as: UTF8.self)
            FileHandle.standardOutput.write(data)
            pending += chunk
            while let newline = pending.firstIndex(of: "\n") {
                let line = String(pending[..<newline])
                pending.removeSubrange(...newline)
                if let signal = RunLogParser.stopSignal(in: line), coordinator.dispatch(.gracefulStop(signal)) {
                    try coordinator.persist(to: stateURL)
                }
                if let step = RunLogParser.step(in: line), coordinator.dispatch(.advanced(step)) {
                    try coordinator.persist(to: stateURL)
                }
            }
        }
        if let forwarded = signals.recordedSignal { coordinator.dispatch(.gracefulStop(forwarded)) }
        if let signal = RunLogParser.stopSignal(in: pending) { coordinator.dispatch(.gracefulStop(signal)) }
        if let step = RunLogParser.step(in: pending) { coordinator.dispatch(.advanced(step)) }
        process.waitUntilExit()
        if let forwarded = signals.recordedSignal { coordinator.dispatch(.gracefulStop(forwarded)) }
        if process.terminationStatus == 0 { coordinator.dispatch(.checkpoint("latest")) }
        coordinator.dispatch(.processExited(process.terminationStatus))
        try coordinator.persist(to: stateURL)
        guard process.terminationStatus == 0 else {
            throw UsageError(coordinator.snapshot.error ?? "pfcli failed")
        }
        do {
            let latest = checkpointRoot.appendingPathComponent("latest")
            _ = try CheckpointVerifier.createManifest(at: latest)
            let report = try CheckpointVerifier.verify(at: latest)
            coordinator.dispatch(.syncVerifiedStep(report.step))
            coordinator.dispatch(.checkpointVerified(report.weightsSHA256))
            try coordinator.persist(to: stateURL)
        } catch {
            coordinator.dispatch(.failedWithCode("checkpoint_verification", "checkpoint verification failed: \(error)"))
            try coordinator.persist(to: stateURL)
            throw error
        }
        let state = coordinator.snapshot
        print("pfcontrol: \(state.phase.rawValue), step \(state.step), checkpoint SHA-256 \(state.checkpointSHA256 ?? "missing")")
    }

    private struct UsageError: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
}

/// Keep PFRealTime's graceful checkpoint path reachable when users stop the wrapper.
private final class SignalForwarder: @unchecked Sendable {
    private let process: Process
    private let recorder = ForwardedSignalRecorder()
    private let onSignal: (@Sendable (String) -> Void)?
    private var sources: [DispatchSourceSignal] = []

    init(process: Process, onSignal: (@Sendable (String) -> Void)? = nil) {
        self.process = process
        self.onSignal = onSignal
    }

    var recordedSignal: String? {
        recorder.lastSignal
    }

    func install() {
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        let queue = DispatchQueue(label: "pfcontrol.signals")
        for number in [SIGINT, SIGTERM] {
            let source = DispatchSource.makeSignalSource(signal: number, queue: queue)
            source.setEventHandler { [weak self] in
                guard let self, self.process.isRunning else { return }
                if let signalName = self.recorder.record(signalNumber: number) {
                    self.onSignal?(signalName)
                }
                if number == SIGINT { self.process.interrupt() }
                else { self.process.terminate() }
            }
            source.resume()
            sources.append(source)
        }
    }

    func cancel() {
        sources.forEach { $0.cancel() }
        sources.removeAll()
    }
}
