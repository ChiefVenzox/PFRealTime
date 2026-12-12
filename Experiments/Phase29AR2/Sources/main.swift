import Foundation

setenv("MLX_ENABLE_TF32", "0", 1)
do {
    switch CommandLine.arguments.dropFirst().first {
    case "capacity": try runCapacity()
    case "generalization": try runGeneralization()
    case "baseline-discrimination": try runBaselineDiscrimination()
    case "baseline-retention": try runBaselineRetention()
    case "diagnostics": try runDiagnostics()
    case "retention":
        guard CommandLine.arguments.count >= 3 else { throw ResearchError("Usage: pfphase29ar2 retention baseline|A|B|C|D [seed] [steps]") }
        let label = CommandLine.arguments[2]
        let seed = CommandLine.arguments.count > 3 ? UInt64(CommandLine.arguments[3]) : nil
        let steps = CommandLine.arguments.count > 4 ? Int(CommandLine.arguments[4]) ?? 0 : 100
        try runRetention(label, seed: seed, steps: steps)
    case "train":
        guard CommandLine.arguments.count >= 4,
              let seed = UInt64(CommandLine.arguments[3]) else {
            throw ResearchError("Usage: pfphase29ar2 train A|B|C|D seed [100|400]")
        }
        let steps = CommandLine.arguments.count > 4 ? Int(CommandLine.arguments[4]) ?? 0 : 100
        try runArm(CommandLine.arguments[2], seed: seed, steps: steps)
    default:
        fputs("Usage: pfphase29ar2 capacity|generalization|diagnostics|baseline-discrimination|baseline-retention|retention baseline|arm seed [steps]|train A|B|C|D seed [steps]\n", stderr)
        exit(2)
    }
} catch {
    fputs("Phase 29A-R2 error: \(error)\n", stderr)
    exit(1)
}
