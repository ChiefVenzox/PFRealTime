import Foundation
import PFCore
import PFTraining

/// Split once so that :export paths can contain spaces.
func splitREPLCommand(_ line: String) -> (name: String, value: String) {
    let parts = line.split(maxSplits: 1, whereSeparator: \.isWhitespace)
    return (String(parts.first ?? ""), parts.count == 2 ? String(parts[1]).trimmingCharacters(in: .whitespaces) : "")
}

extension InferenceConfiguration {
    /// Invalid input must leave the previous setting intact in both REPLs.
    mutating func applySamplingOption(_ name: String, value: String) throws -> String? {
        switch name {
        case ":temp", "--temp", "--temperature":
            guard let v = Float(value), v.isFinite, v >= 0 else {
                throw CLIError("\(name) expects a finite temperature >= 0, e.g. \(name) 0.7")
            }
            temperature = v
            return "Temperature = \(v)"
        case ":topk", "--topk", "--top-k":
            guard let v = Int(value), v >= 0 else {
                throw CLIError("\(name) expects a non-negative integer, e.g. \(name) 40")
            }
            topK = v
            return "Top-K = \(v)"
        case ":topp", "--topp", "--top-p":
            guard let v = Float(value), v > 0, v <= 1 else {
                throw CLIError("\(name) expects a probability in (0, 1], e.g. \(name) 0.9")
            }
            topP = v
            return "Top-P = \(v)"
        case ":maxbytes", "--max-bytes":
            guard let v = Int(value), v > 0 else {
                throw CLIError("\(name) expects a positive integer, e.g. \(name) 128")
            }
            maxOutputBytes = v
            return "Max bytes = \(v)"
        default:
            return nil
        }
    }
}

struct ChatSettings {
    var sampling = InferenceConfiguration(temperature: 0.65, maxOutputBytes: 160)
    var mode: UnifiedInferenceMode = .independentCompletion
    var language: LanguageConditioningMode = .autoDetect
    var seed: UInt64?
    var resetEachTurn = false

    @discardableResult
    mutating func apply(_ name: String, value: String) throws -> String {
        if let result = try sampling.applySamplingOption(name, value: value) { return result }
        switch name {
        case ":mode", "--mode":
            if name == "--mode" && (value == "dialogue_isolated" || value == "qa") {
                mode = .experimentalDialogue
                resetEachTurn = true
            } else if let selected = UnifiedInferenceMode(rawValue: value) {
                mode = selected
            } else {
                throw CLIError("\(name) expects one of: \(UnifiedInferenceMode.allCases.map(\.rawValue).joined(separator: ", "))")
            }
            return "Inference mode = \(mode.rawValue)"
        case ":lang", "--lang":
            switch value.lowercased() {
            case "auto": language = .autoDetect
            case "none", "unconditioned": language = .unconditioned
            case "en", "english": language = .english
            case "tr", "turkish": language = .turkish
            default: throw CLIError("\(name) expects auto, en, tr or none")
            }
            return "Language conditioning = \(language.rawValue)"
        case ":seed", "--seed":
            if value == "auto" {
                seed = nil
                return "Seed set to auto-random"
            }
            guard let s = UInt64(value) else {
                throw CLIError("\(name) expects a non-negative integer or auto, e.g. \(name) 42")
            }
            seed = s
            return "Fixed seed = \(s)"
        default:
            throw CLIError("Unknown command '\(name)'. Try \(name.hasPrefix(":") ? ":help" : "pfcli help").")
        }
    }
}
