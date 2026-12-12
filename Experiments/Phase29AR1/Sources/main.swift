import Foundation
import MLX

setenv("MLX_ENABLE_TF32", "0", 1)

do {
    let args = Array(CommandLine.arguments.dropFirst())
    switch args.first {
    case "state-audit" where args.count == 1:
        try runCausalStateAudit()
    case "readout-sweep" where args.count == 1:
        try runReadoutSweep()
    case "baseline-discrimination" where args.count == 1:
        try runBaselineDiscrimination()
    case "gradient-audit" where args.count == 1:
        try runGradientAudit()
    case "capacity" where args.count == 1:
        try runMinimalCapacity()
    case "train" where args.count == 2:
        try runArm(args[1])
    case "baseline-retention" where args.count == 1:
        try runBaselineRetention()
    case "repository-audit" where args.count == 1:
        try runRepositoryLeakageAudit()
    case "repository-evaluate" where args.count == 1:
        try runRepositoryKnowledgeEvaluation()
    default:
        throw ResearchError("Usage: pfphase29ar1 state-audit | readout-sweep | baseline-discrimination | gradient-audit | capacity | train A|B|C|D | baseline-retention | repository-audit | repository-evaluate")
    }
} catch {
    fputs("pfphase29ar1: \(error)\n", stderr)
    exit(1)
}
