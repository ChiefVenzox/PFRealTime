import Foundation

setenv("MLX_ENABLE_TF32", "0", 1)
do {
    switch CommandLine.arguments.dropFirst().first {
    case "dataset": try runR4DatasetAudit()
    case "controls": try runR4Controls()
    case "operator": try runR4OperatorAudit()
    case "numerical": try runR4NumericalAudit()
    case "integration-structure": try runR4IntegrationStructureAudit()
    case "resources": try r4Write(r4Memory(), "resource_snapshot.json")
    case "natural": try runR4NaturalDatasetAudit()
    case "train":
        guard CommandLine.arguments.count >= 5,
              let seed = UInt64(CommandLine.arguments[3]),
              let steps = Int(CommandLine.arguments[4]) else {
            throw R4Error("Usage: pfphase29ar4 train memory|recurrent seed steps")
        }
        try runR4Training(mode: CommandLine.arguments[2], seed: seed, steps: steps)
    case "recover":
        guard CommandLine.arguments.count >= 5,
              let seed = UInt64(CommandLine.arguments[3]),
              let steps = Int(CommandLine.arguments[4]) else {
            throw R4Error("Usage: pfphase29ar4 recover memory|recurrent seed steps")
        }
        try finalizeR4RecoveredRun(mode: CommandLine.arguments[2], seed: seed, steps: steps)
    case "evaluate", "ablate", "addresses", "evaluate-natural":
        guard CommandLine.arguments.count >= 5,
              let seed = UInt64(CommandLine.arguments[3]),
              let steps = Int(CommandLine.arguments[4]) else {
            throw R4Error("Usage: pfphase29ar4 evaluate|ablate|addresses memory|recurrent seed steps")
        }
        if CommandLine.arguments[1] == "evaluate" {
            try runR4Evaluation(mode: CommandLine.arguments[2], seed: seed, steps: steps)
        } else if CommandLine.arguments[1] == "ablate" {
            try runR4CausalAblation(mode: CommandLine.arguments[2], seed: seed, steps: steps)
        } else if CommandLine.arguments[1] == "evaluate-natural" {
            try runR4NaturalEvaluation(mode: CommandLine.arguments[2], seed: seed, steps: steps)
        } else {
            try runR4AddressAudit(mode: CommandLine.arguments[2], seed: seed, steps: steps)
        }
    default: throw R4Error("Usage: pfphase29ar4 dataset|controls|operator|numerical|train")
    }
} catch {
    fputs("Phase 29A-R4 error: \(error)\n", stderr)
    exit(1)
}
