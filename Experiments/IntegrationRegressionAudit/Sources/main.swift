import Foundation

do {
    let args = CommandLine.arguments
    guard args.count >= 2 else { throw AuditError("Usage: pfregressionaudit load|infer|reset ...") }
    switch args[1] {
    case "load":
        guard args.count == 4 else { throw AuditError("load <checkpoint> <label>") }
        try runLoadAudit(URL(fileURLWithPath: args[2]), label: args[3])
    case "infer":
        guard (args.count == 5 || args.count == 7), let seed = UInt64(args[3]) else { throw AuditError("infer <checkpoint> <seed> <label> [--checkpoint-dir <root>]") }
        let outputRoot:URL?
        if args.count==7 {
            guard args[5]=="--checkpoint-dir" else { throw AuditError("invalid infer options") }
            outputRoot=URL(fileURLWithPath:args[6])
        } else { outputRoot=nil }
        try runInference(URL(fileURLWithPath: args[2]),seed:seed,label:args[4],checkpointOutputRoot:outputRoot)
    case "reset":
        guard args.count == 4 else { throw AuditError("reset <checkpoint> <label>") }
        try runStrictReset(URL(fileURLWithPath: args[2]),label:args[3])
    case "evaluate":
        guard args.count == 5,let seed=UInt64(args[3]) else { throw AuditError("evaluate <checkpoint> <seed> <label>") }
        try runEvaluation(URL(fileURLWithPath:args[2]),seed:seed,label:args[4])
    case "train":
        guard args.count >= 9,
              let seed=UInt64(args[4]),let start=Int(args[6]),let end=Int(args[7]) else {
            throw AuditError("train <checkpoint> <tape> <seed> <label> <start> <end> <checkpointRoot> [slowMilliseconds]")
        }
        var tail=Array(args.dropFirst(9))
        if tail.count >= 2 && tail[0] == "--checkpoint-dir" {
            guard tail[1] == args[8] else { throw AuditError("checkpoint directory flags disagree") }
            tail.removeFirst(2)
        }
        guard tail.count <= 1,let slow=Int(tail.first ?? "0") else { throw AuditError("invalid training options") }
        try runTraining(URL(fileURLWithPath:args[2]),tapePath:URL(fileURLWithPath:args[3]),
                        seed:seed,label:args[5],start:start,end:end,
                        checkpointRoot:URL(fileURLWithPath:args[8]),slowMilliseconds:slow)
    default:
        throw AuditError("Unknown research command: \(args[1])")
    }
} catch {
    fputs("pfregressionaudit: \(error)\n", stderr)
    exit(1)
}
