import Foundation

/// Structured CLI error type for actionable, non-trapping operational failures across `pfcli`.
public struct PFCLIError: Error, LocalizedError, Sendable {
    public let headline: String
    public let details: String?
    public let checkedPaths: [String]
    public let recoveryHints: [String]
    public let exitCode: Int32

    public init(
        headline: String,
        details: String? = nil,
        checkedPaths: [String] = [],
        recoveryHints: [String] = [],
        exitCode: Int32 = 1
    ) {
        self.headline = headline
        self.details = details
        self.checkedPaths = checkedPaths
        self.recoveryHints = recoveryHints
        self.exitCode = exitCode
    }

    public var errorDescription: String? {
        if let details, !details.isEmpty {
            return "\(headline): \(details)"
        }
        return headline
    }

    /// Creates a structured error for missing or unreadable dataset files.
    public static func datasetLoadFailed(
        path: String,
        command: String,
        underlying: Error
    ) -> PFCLIError {
        PFCLIError(
            headline: "Failed to load dataset file '\(path)'",
            details: underlying.localizedDescription,
            checkedPaths: [path],
            recoveryHints: [
                "Verify the dataset file exists and is readable: \(path)",
                "Pass a valid dataset path with: pfcli \(command) --dataset <path>",
                "Example using the bundled sample corpus: pfcli \(command) --dataset Datasets/controlled_10kb.txt"
            ]
        )
    }

    /// Creates a structured error when expected checkpoint files or directories cannot be found.
    public static func checkpointNotFound(
        context: String,
        checkedPaths: [String],
        missingFiles: [String] = [],
        recoveryHints: [String]
    ) -> PFCLIError {
        let details: String?
        if missingFiles.isEmpty {
            details = "No valid checkpoint was found."
        } else {
            details = "Missing required checkpoint file(s): \(missingFiles.joined(separator: ", "))"
        }
        return PFCLIError(
            headline: "Checkpoint not found for \(context)",
            details: details,
            checkedPaths: checkedPaths,
            recoveryHints: recoveryHints
        )
    }

    /// Creates a structured error when a checkpoint file exists but cannot be read or decoded.
    public static func corruptCheckpoint(
        path: String,
        file: String,
        reason: String,
        recoveryHints: [String]
    ) -> PFCLIError {
        PFCLIError(
            headline: "Invalid or unreadable checkpoint file '\(file)' in '\(path)'",
            details: reason,
            checkedPaths: [URL(fileURLWithPath: path).appendingPathComponent(file).path],
            recoveryHints: recoveryHints
        )
    }

    /// Creates a structured error when restoring a training checkpoint fails.
    public static func checkpointRestoreFailed(
        path: String,
        reason: String,
        recoveryHints: [String]
    ) -> PFCLIError {
        PFCLIError(
            headline: "Failed to restore checkpoint from '\(path)'",
            details: reason,
            checkedPaths: [path],
            recoveryHints: recoveryHints
        )
    }

    /// Creates a structured error for invalid or incomplete CLI flag arguments.
    public static func invalidArgument(
        flag: String,
        value: String? = nil,
        usage: String
    ) -> PFCLIError {
        let headline: String
        if let value {
            headline = "Invalid value '\(value)' for \(flag)"
        } else {
            headline = "Missing required value for \(flag)"
        }
        return PFCLIError(
            headline: headline,
            recoveryHints: ["Usage: \(usage)"]
        )
    }
}

/// Top-level CLI error boundary that renders structured errors to stderr and exits with a non-zero code.
public enum PFCLIErrorBoundary {
    /// Writes raw text to standard error without disturbing stdout.
    public static func writeStderr(_ message: String) {
        let data = Data(message.utf8)
        try? FileHandle.standardError.write(contentsOf: data)
    }

    /// Writes a formatted warning message to standard error.
    public static func warn(_ message: String) {
        writeStderr("Warning: \(message)\n")
    }

    /// Formats any error into a structured, human-readable message with recovery guidance.
    public static func format(_ error: Error) -> String {
        var lines: [String] = []
        if let cliError = error as? PFCLIError {
            lines.append("Error: \(cliError.headline)")
            if let details = cliError.details, !details.isEmpty {
                lines.append("Cause: \(details)")
            }
            if !cliError.checkedPaths.isEmpty {
                lines.append("Checked paths:")
                for path in cliError.checkedPaths {
                    lines.append("  - \(path)")
                }
            }
            if !cliError.recoveryHints.isEmpty {
                lines.append("How to recover:")
                for hint in cliError.recoveryHints {
                    lines.append("  - \(hint)")
                }
            }
        } else {
            lines.append("Error: \(error.localizedDescription)")
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// Prints a formatted error to stderr and terminates the process with an appropriate exit code.
    public static func fail(_ error: Error) -> Never {
        writeStderr(format(error))
        let exitCode = (error as? PFCLIError)?.exitCode ?? 1
        exit(exitCode)
    }

    /// Executes a throwing CLI action inside the shared error boundary.
    public static func run(_ body: () throws -> Void) {
        do {
            try body()
        } catch {
            fail(error)
        }
    }
}
