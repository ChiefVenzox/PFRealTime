import Foundation

/// Parsed seed setting for interactive REPL sessions.
public enum REPLSeedSetting: Equatable, Sendable {
    case auto
    case fixed(UInt64)
}

/// Outcome of validating a REPL command argument.
public enum REPLParseOutcome<Value: Sendable>: Sendable {
    case valid(Value)
    case invalid(String)
}

/// Shared REPL command argument extraction and validation helpers used by both `chat` and legacy `interactive` modes.
public enum PFCLIREPLCommandValidator {
    /// Extracts the argument string if `trimmed` matches `command` (either bare or followed by whitespace).
    /// Returns `nil` when `trimmed` is not this command, or `""` when invoked without an argument.
    public static func extractArgument(from trimmed: String, command: String) -> String? {
        if trimmed == command {
            return ""
        }
        let prefix = command + " "
        if trimmed.hasPrefix(prefix) {
            return String(trimmed.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
        }
        return nil
    }

    /// Validates `:temp <float>` (finite, >= 0).
    public static func parseTemperature(_ raw: String) -> REPLParseOutcome<Float> {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return .invalid("[Missing value for :temp. Usage: :temp <non-negative float, e.g. 0.7>]")
        }
        guard let value = Float(trimmed), value.isFinite, value >= 0.0 else {
            return .invalid("[Invalid :temp value '\(trimmed)'. Usage: :temp <non-negative float, e.g. 0.7>]")
        }
        return .valid(value)
    }

    /// Validates `:topk <int>` (>= 0).
    public static func parseTopK(_ raw: String) -> REPLParseOutcome<Int> {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return .invalid("[Missing value for :topk. Usage: :topk <non-negative integer, e.g. 40>]")
        }
        guard let value = Int(trimmed), value >= 0 else {
            return .invalid("[Invalid :topk value '\(trimmed)'. Usage: :topk <non-negative integer, e.g. 40>]")
        }
        return .valid(value)
    }

    /// Validates `:topp <float>` (finite, 0 < value <= 1.0).
    public static func parseTopP(_ raw: String) -> REPLParseOutcome<Float> {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return .invalid("[Missing value for :topp. Usage: :topp <float in (0, 1], e.g. 0.9>]")
        }
        guard let value = Float(trimmed), value.isFinite, value > 0.0, value <= 1.0 else {
            return .invalid("[Invalid :topp value '\(trimmed)'. Usage: :topp <float in (0, 1], e.g. 0.9>]")
        }
        return .valid(value)
    }

    /// Validates `:maxbytes <int>` (>= 1).
    public static func parseMaxBytes(_ raw: String) -> REPLParseOutcome<Int> {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return .invalid("[Missing value for :maxbytes. Usage: :maxbytes <positive integer, e.g. 160>]")
        }
        guard let value = Int(trimmed), value >= 1 else {
            return .invalid("[Invalid :maxbytes value '\(trimmed)'. Usage: :maxbytes <positive integer, e.g. 160>]")
        }
        return .valid(value)
    }

    /// Validates `:seed <uint64|auto>`.
    public static func parseSeed(_ raw: String) -> REPLParseOutcome<REPLSeedSetting> {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return .invalid("[Missing value for :seed. Usage: :seed <non-negative integer|auto, e.g. 42 or auto>]")
        }
        if trimmed.lowercased() == "auto" {
            return .valid(.auto)
        }
        guard let seed = UInt64(trimmed) else {
            return .invalid("[Invalid :seed value '\(trimmed)'. Usage: :seed <non-negative integer|auto, e.g. 42 or auto>]")
        }
        return .valid(.fixed(seed))
    }

    /// Validates `:export <path>` (non-empty path).
    public static func parseExportPath(_ raw: String) -> REPLParseOutcome<String> {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return .invalid("[Missing file path for :export. Usage: :export <file-path>]")
        }
        return .valid(trimmed)
    }

    /// Writes a REPL validation error or usage hint to stderr.
    public static func reportError(_ message: String) {
        PFCLIErrorBoundary.writeStderr("\(message)\n\n")
    }
}
