import Foundation

setenv("MLX_ENABLE_TF32", "0", 1)
do {
    switch CommandLine.arguments.dropFirst().first {
    case "reset-audit": try runResetAudit()
    case "dataset": try runDatasetAudit()
    case "shortcuts": try runShortcuts()
    case "cost-audit": try runCostAudit()
    case "train-evaluate":
        guard CommandLine.arguments.count >= 5,
              let seed = UInt64(CommandLine.arguments[3]),
              let steps = Int(CommandLine.arguments[4]) else {
            throw ResearchError("Usage: pfphase29ar3 train-evaluate A|B|C seed steps")
        }
        try runTrainingGeneration(arm: CommandLine.arguments[2], seed: seed, steps: steps)
    case "train":
        guard CommandLine.arguments.count >= 5,
              let seed = UInt64(CommandLine.arguments[3]),
              let steps = Int(CommandLine.arguments[4]) else {
            throw ResearchError("Usage: pfphase29ar3 train A|B|C seed steps")
        }
        try runR3Training(arm: CommandLine.arguments[2], seed: seed, steps: steps)
    case "evaluate":
        guard CommandLine.arguments.count >= 5,
              let seed = UInt64(CommandLine.arguments[3]),
              let steps = Int(CommandLine.arguments[4]) else {
            throw ResearchError("Usage: pfphase29ar3 evaluate A|B|C seed steps")
        }
        try runR3Evaluation(arm: CommandLine.arguments[2], seed: seed, steps: steps)
    case "state-audit":
        guard CommandLine.arguments.count >= 5,
              let seed = UInt64(CommandLine.arguments[3]),
              let steps = Int(CommandLine.arguments[4]) else {
            throw ResearchError("Usage: pfphase29ar3 state-audit A|B|C seed steps")
        }
        try runR3StateAudit(arm: CommandLine.arguments[2], seed: seed, steps: steps)
    case "retention":
        guard CommandLine.arguments.count >= 3 else {
            throw ResearchError("Usage: pfphase29ar3 retention baseline|A|B|C [seed] [steps]")
        }
        let label = CommandLine.arguments[2]
        let seed = CommandLine.arguments.count > 3 ? UInt64(CommandLine.arguments[3]) : nil
        let steps = CommandLine.arguments.count > 4 ? Int(CommandLine.arguments[4]) ?? 0 : 100
        try runRetention(label, seed: seed, steps: steps)
    default:
        throw ResearchError("Usage: pfphase29ar3 reset-audit|dataset|shortcuts|train|evaluate")
    }
} catch {
    fputs("Phase 29A-R3 error: \(error)\n", stderr)
    exit(1)
}
