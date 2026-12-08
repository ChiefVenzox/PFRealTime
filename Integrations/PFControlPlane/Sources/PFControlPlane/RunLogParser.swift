import Foundation

public enum RunLogParser {
    public static func stopSignal(in line: String) -> String? {
        if line.contains("Session Finished (SIGINT)") { return "SIGINT" }
        if line.contains("Session Finished (SIGTERM)") { return "SIGTERM" }
        return nil
    }

    public static func step(in line: String) -> Int? {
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
