import Foundation
import CryptoKit

guard CommandLine.arguments.count == 3 else {
    fputs("Usage: build_repository_qa_v2 <SwiftState checkout> <SwiftCryptEngine checkout>\n", stderr)
    exit(2)
}
let roots = ["SwiftState": URL(fileURLWithPath: CommandLine.arguments[1]),
             "SwiftCryptEngine": URL(fileURLWithPath: CommandLine.arguments[2])]
let commits = ["SwiftState": "54de81b6d75037e333958fca98a508298bc9c37b",
               "SwiftCryptEngine": "6347227d695c5f0be752d078ed492bb461737fab"]
let repositoryNames = ["SwiftState": "ChiefVenzox/SwiftState", "SwiftCryptEngine": "ChiefVenzox/SwiftCryptEngine"]
struct Seed {
    let repository: String
    let file: String
    let line: Int
    let symbol: String
    let category: String
    let partition: String
    let question: String
    let answer: String
}
let store = "Sources/SwiftState/Core/Store.swift"
let reducer = "Sources/SwiftState/Core/Reducer.swift"
let logger = "Sources/SwiftState/Middleware/LoggerMiddleware.swift"
let compression = "Sources/SwiftCryptEngine/PreEncryptionCompression.swift"
let lab = "Sources/SwiftCryptEngine/LabCipher.swift"
let seeds: [Seed] = [
    .init(repository: "SwiftState", file: store, line: 16, symbol: "Store.state", category: "type_relationship", partition: "train",
          question: "Which constraint and access rule govern the state held by SwiftState Store<S>?",
          answer: "S must conform to State. The state is publicly readable, with its setter restricted inside the module."),
    .init(repository: "SwiftState", file: store, line: 65, symbol: "Store.dispatch", category: "method_behavior", partition: "train",
          question: "Trace the action path in Store.dispatch(_:) from call to execution.",
          answer: "It creates a DispatchChain with the store, middlewares and reducer, then executes that chain with the action."),
    .init(repository: "SwiftState", file: store, line: 34, symbol: "Store.init(reducer:)", category: "api_usage", partition: "train",
          question: "A caller supplies a plain Reducer<S> to Store. How does Store adapt it internally?",
          answer: "Store wraps the reducer in an effect reducer that mutates the state and returns Effect.none."),
    .init(repository: "SwiftState", file: reducer, line: 38, symbol: "combineReducers", category: "state_transitions", partition: "train",
          question: "Two reducers are combined. Does the second see the first reducer's state change?",
          answer: "Yes. combineReducers invokes each reducer in order on the same inout state."),
    .init(repository: "SwiftState", file: reducer, line: 63, symbol: "pullback", category: "cross_component_reasoning", partition: "train",
          question: "How can a reducer for LocalState update a field inside GlobalState?",
          answer: "pullback uses a writable key path to pass the selected substate as inout to the local reducer."),
    .init(repository: "SwiftState", file: reducer, line: 17, symbol: "CounterState.example", category: "short_swift_code_comprehension", partition: "train",
          question: "In Reducer.swift's CounterState example, count starts at zero. What does one .increment action do?",
          answer: "The reducer increments count to one."),
    .init(repository: "SwiftCryptEngine", file: compression, line: 29, symbol: "PreEncryptionCompression.compress", category: "error_conditions", partition: "train",
          question: "What happens when compression is enabled for input longer than maxInputByteCount?",
          answer: "PreEncryptionCompression.compress throws invalidCompressionParameters before running a codec."),
    .init(repository: "SwiftCryptEngine", file: compression, line: 39, symbol: "PreEncryptionCompression.decompress", category: "implementation_comprehension", partition: "train",
          question: "For mode .none, what value does PreEncryptionCompression.decompress return?",
          answer: "It returns the input bytes unchanged."),
    .init(repository: "SwiftState", file: logger, line: 5, symbol: "createLoggerMiddleware", category: "method_behavior", partition: "validation",
          question: "During a Release build, does createLoggerMiddleware still forward the action?",
          answer: "Yes. The debug print blocks are compiled out, but next(action) is still called."),
    .init(repository: "SwiftState", file: logger, line: 12, symbol: "createLoggerMiddleware.debug", category: "implementation_comprehension", partition: "validation",
          question: "Which two state views are logged by this middleware when DEBUG is enabled?",
          answer: "It logs the state before forwarding the action and the state after forwarding it."),
    .init(repository: "SwiftCryptEngine", file: lab, line: 84, symbol: "LabTriplet128", category: "unseen_symbol_source_comprehension", partition: "test",
          question: "The LabTriplet128 source maps a three-bit value x with which expression?",
          answer: "It uses y = (5x + 5) mod 8; encoding 111 yields 000."),
    .init(repository: "SwiftCryptEngine", file: lab, line: 87, symbol: "LabTriplet128.inverse", category: "relation_reversal", partition: "test",
          question: "In the documented LabTriplet128 inverse example, what does decoding 000 recover?",
          answer: "Decoding 000 recovers 111."),
]

func digest(_ data: Data) -> String {
    CryptoKit.SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}
var records: [[String: Any]] = []
var sourcePartitions: [String: String] = [:]
var symbolPartitions: [String: String] = [:]
for seed in seeds {
    let source = roots[seed.repository]!.appendingPathComponent(seed.file)
    let sourceData = try Data(contentsOf: source)
    let lines = String(decoding: sourceData, as: UTF8.self).components(separatedBy: "\n")
    guard seed.line >= 1 && seed.line <= lines.count else { fatalError("Invalid source line for \(seed.symbol)") }
    let sourceKey = "\(seed.repository):\(seed.file)"
    let symbolKey = "\(seed.repository):\(seed.symbol.split(separator: ".").first!)"
    guard sourcePartitions[sourceKey].map({ $0 == seed.partition }) ?? true,
          symbolPartitions[symbolKey].map({ $0 == seed.partition }) ?? true else {
        fatalError("Source or symbol family crosses partitions: \(seed.symbol)")
    }
    sourcePartitions[sourceKey] = seed.partition
    symbolPartitions[symbolKey] = seed.partition
    let repository = repositoryNames[seed.repository]!
    let commit = commits[seed.repository]!
    let sourceURL = "https://github.com/\(repository)/blob/\(commit)/\(seed.file)#L\(seed.line)"
    let content = "\(repository)|\(commit)|\(seed.file)|\(seed.symbol)|\(seed.partition)|\(seed.question)|\(seed.answer)"
    let recordDigest = digest(Data(content.utf8))
    records.append(["id": String(recordDigest.prefix(20)), "repository": repository, "commit": commit,
                    "sourceFile": seed.file, "sourceLine": seed.line, "sourceURL": sourceURL,
                    "symbolIdentity": seed.symbol, "license": "MIT",
                    "attribution": "\(repository) contributors; MIT License",
                    "sourceFileSHA256": digest(sourceData), "contentSHA256": recordDigest,
                    "category": seed.category, "partition": seed.partition,
                    "question": seed.question, "answer": seed.answer])
}
let output = URL(fileURLWithPath: "Datasets/repository_qa_v2")
try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
let data = try JSONSerialization.data(withJSONObject: records, options: [.prettyPrinted, .sortedKeys])
try data.write(to: output.appendingPathComponent("qa_records_phase29_v2.json"), options: .atomic)
let counts = Dictionary(grouping: records, by: { $0["partition"] as! String }).mapValues(\.count)
let manifest: [String: Any] = ["datasetVersion": "repository_qa_phase29_v2_additions",
                                "parentDataset": "repository_qa_v1",
                                "parentIndexSHA256": "1f6dd309e02396c86dfe606ba922ae820d2201153da33a6ccffe96086ab01f54",
                                "recordCount": records.count, "partitionCounts": counts,
                                "recordsSHA256": digest(data),
                                "sourceFilePartitionLeakage": false,
                                "symbolFamilyPartitionLeakage": false,
                                "lockedTestUsedForTrainingOrSelection": false,
                                "note": "Source-linked additions only; historical 97 records and their partitions remain unchanged. No learning result is claimed for this new set."]
try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
    .write(to: output.appendingPathComponent("manifest.json"), options: .atomic)
print("Repository QA v2 additions: \(records.count) records, \(counts)")
