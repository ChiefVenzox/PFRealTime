import Foundation

struct CLIError: LocalizedError {
    let message: String
    var errorDescription: String? { message }

    init(_ message: String) {
        self.message = message
    }
}

func reportCLIError(_ error: Error, command: String) {
    FileHandle.standardError.write(Data("pfcli \(command): \(error.localizedDescription)\n".utf8))
}

func optionValue(_ args: [String], at index: Int) throws -> String {
    guard index + 1 < args.count, !args[index + 1].hasPrefix("--"),
          !args[index + 1].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
        throw CLIError("Missing value for \(args[index]). Run 'pfcli help' for usage.")
    }
    return args[index + 1]
}
