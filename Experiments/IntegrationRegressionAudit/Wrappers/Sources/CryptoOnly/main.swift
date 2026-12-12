import Foundation
import SwiftCryptEngine
import WrapperCore

private func verify(_ directory:URL) throws -> String {
    let metadataURL=directory.appendingPathComponent("metadata.json")
    let weightsURL=directory.appendingPathComponent("weights.bin")
    let metadata=try JSONSerialization.jsonObject(with:Data(contentsOf:metadataURL)) as! [String:Any]
    guard let expected=metadata["weightsSHA256"] as? String,
          metadata["architecture"] as? String == "PFUnifiedNeuralArchitectureV3-10M-Delta" else {
        throw WrapperError("invalid checkpoint metadata")
    }
    let handle=try FileHandle(forReadingFrom:weightsURL)
    defer { try? handle.close() }
    var digest=SHA256.Incremental()
    while true {
        let chunk=try handle.read(upToCount:1_048_576) ?? Data()
        if chunk.isEmpty { break }
        digest.update(chunk)
    }
    let actual=digest.finalizeHex()
    guard actual==expected else { throw WrapperError("SwiftCryptEngine checkpoint mismatch") }
    return actual
}

do {
    try runWrapped(arguments:Array(CommandLine.arguments.dropFirst()),kind:"swiftcrypt-only",
                   observer:nil,verifier:verify)
} catch {
    fputs("pfregressioncrypto: \(error)\n",stderr)
    exit(1)
}
