import Foundation
import WrapperCore

do {
    try runWrapped(arguments:Array(CommandLine.arguments.dropFirst()),kind:"neutral",
                   observer:nil,verifier:nil)
} catch {
    fputs("pfregressionneutral: \(error)\n",stderr)
    exit(1)
}
