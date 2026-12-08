import Foundation
import Dispatch
import PFControlPlane

@main
@MainActor
enum PFControlCLI {
    static func main() {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            guard let command = arguments.first else {
                throw UsageError("Usage: pfcontrol verify-checkpoint <directory> | run [--pfcli <executable>] -- <pfcli arguments>")
            }
            switch command {
            case "verify-checkpoint":
                guard arguments.count == 2 else { throw UsageError("verify-checkpoint requires one directory") }
                let report = try CheckpointVerifier.verify(at: URL(fileURLWithPath: arguments[1]))
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(report), as: UTF8.self))
            case "run":
                try run(Array(arguments.dropFirst()))
            default:
                throw UsageError("Unknown command: \(command)")
            }
        } catch {
            fputs("pfcontrol: \(error)\n", stderr)
            exit(1)
        }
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
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        let coordinator = RunCoordinator()
        try process.run()
        let signals = SignalForwarder(process: process)
        signals.install()
        defer { signals.cancel() }
        coordinator.dispatch(.started)
        pipe.fileHandleForWriting.closeFile()
        var pending = ""
        while true {
            let data = pipe.fileHandleForReading.availableData
            if data.isEmpty { break }
            let chunk = String(decoding: data, as: UTF8.self)
            FileHandle.standardOutput.write(data)
            pending += chunk
            while let newline = pending.firstIndex(of: "\n") {
                let line = String(pending[..<newline])
                pending.removeSubrange(...newline)
                if let signal = RunLogParser.stopSignal(in: line) { coordinator.dispatch(.gracefulStop(signal)) }
                if let step = RunLogParser.step(in: line) { coordinator.dispatch(.advanced(step)) }
            }
        }
        if let signal = RunLogParser.stopSignal(in: pending) { coordinator.dispatch(.gracefulStop(signal)) }
        if let step = RunLogParser.step(in: pending) { coordinator.dispatch(.advanced(step)) }
        process.waitUntilExit()
        coordinator.dispatch(.processExited(process.terminationStatus))
        guard process.terminationStatus == 0 else {
            throw UsageError(coordinator.snapshot.error ?? "pfcli failed")
        }
        do {
            let report = try CheckpointVerifier.verify(at: checkpointRoot.appendingPathComponent("latest"))
            coordinator.dispatch(.checkpointVerified(report.weightsSHA256))
        } catch {
            coordinator.dispatch(.failed("checkpoint verification failed: \(error)"))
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
    private var sources: [DispatchSourceSignal] = []

    init(process: Process) { self.process = process }

    func install() {
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        let queue = DispatchQueue(label: "pfcontrol.signals")
        for number in [SIGINT, SIGTERM] {
            let source = DispatchSource.makeSignalSource(signal: number, queue: queue)
            source.setEventHandler { [weak self] in
                guard let self, self.process.isRunning else { return }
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
