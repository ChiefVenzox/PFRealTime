import Foundation

public enum RunLogParser {
    private static func structuredFields(in line: String) -> [String: String]? {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("[pfcontrol]") else { return nil }
        var fields: [String: String] = [:]
        for token in trimmed.split(whereSeparator: \.isWhitespace).dropFirst() {
            guard let eq = token.firstIndex(of: "=") else { continue }
            let key = String(token[..<eq])
            let value = String(token[token.index(after: eq)...])
            if !key.isEmpty && !value.isEmpty {
                fields[key] = value
            }
        }
        return fields
    }

    public static func stopSignal(in line: String) -> String? {
        if let fields = structuredFields(in: line) {
            if let signal = fields["signal"], signal == "SIGINT" || signal == "SIGTERM" {
                return signal
            }
            return nil
        }
        if line.contains("Session Finished (SIGINT)") { return "SIGINT" }
        if line.contains("Session Finished (SIGTERM)") { return "SIGTERM" }
        return nil
    }

    public static func step(in line: String) -> Int? {
        if let fields = structuredFields(in: line) {
            if let raw = fields["step"], let value = Int(raw), value >= 0 {
                return value
            }
            return nil
        }
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if let range = trimmed.range(of: "Steps "), trimmed.hasPrefix("Session Finished") {
            let token = trimmed[range.upperBound...].split(whereSeparator: \.isWhitespace).first
            if let token, let value = token.split(separator: "->").last, let step = Int(value) {
                return step
            }
        }
        let words = trimmed.split(whereSeparator: \.isWhitespace)
        guard words.count >= 2 else { return nil }
        if words[0] == "Step" { return Int(words[1]) }
        if words[0] == "[Step" { return Int(words[1]) }
        return nil
    }
}
