import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

let researchDirectory = URL(fileURLWithPath: "Experiments/Phase29AR2")
let semanticDatasetDigest = "cada177daae2c53d4b07f4c8b7daa0558bff863354274cdf7339e5712822ab21"
let v2Source = URL(fileURLWithPath: "Checkpoints/phase26_fp32_completion_20261207/latest")
let v3Source = URL(fileURLWithPath: "Checkpoints/repository_qa_experiment/best_combined_validation")

struct SemanticRecord: Decodable {
    let id: String
    let split: String
    let language: String
    let category: String
    let pairID: String?
    let context: String
    let question: String
    let answer: String
    let alternative: String

    var prompt: String {
        language == "tr" ? "Bağlam: \(context)\nSoru: \(question)\nYanıt: " :
            "Context: \(context)\nQuestion: \(question)\nAnswer: "
    }
    var prefix: [Int32] { [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init) }
    var answerBytes: [Int32] { answer.utf8.map(Int32.init) + [10] }
    var tokens: [Int32] { prefix + answerBytes }
    var mask: [Float] { [Float](repeating: 0, count: prefix.count) + [Float](repeating: 1, count: answerBytes.count) }
}

func records() throws -> [SemanticRecord] {
    let data = try Data(contentsOf: URL(fileURLWithPath: "Experiments/Phase28AR1/semantic_dataset.json"))
    let digest = CryptoKit.SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    guard digest == semanticDatasetDigest else { throw ResearchError("Frozen semantic dataset digest changed") }
    return try JSONDecoder().decode([SemanticRecord].self, from: data)
}

struct ResearchError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

func writeJSON(_ object: [String: Any], _ filename: String) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: researchDirectory.appendingPathComponent(filename), options: .atomic)
}

func loadV2(seed: UInt64 = 291011, pretrained: Bool = true) throws -> PFUnifiedNeuralArchitectureV2_10M {
    MLXRandom.seed(seed)
    let model = PFUnifiedNeuralArchitectureV2_10M()
    if pretrained {
        let corpus = URL(fileURLWithPath: "Datasets/corpus_phase26")
        let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpus)
        guard let manifest = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
            throw ResearchError("Phase 26 corpus unavailable")
        }
        let scheduler = PFPhase26CorpusScheduler(baseDirectory: corpus, datasetVersion: manifest.datasetVersion,
                                                  records: acquisition.records, numLanes: 2)
        let loader = PFSustainedLearningEngineV4(model: model, scheduler: scheduler, batchSize: 2, chunkSize: 1024)
        _ = try loader.migrateOrRestore(from: v2Source, preserveOptimizerState: false)
    }
    return model
}

func loadV3() throws -> PFUnifiedNeuralArchitectureV3_10M_Delta {
    MLXRandom.seed(291012)
    let model = PFUnifiedNeuralArchitectureV3_10M_Delta()
    guard let loaded = model.loadCheckpointBundle(from: v3Source), loaded.step == 179082 else {
        throw ResearchError("V3 preferred checkpoint failed to load")
    }
    return model
}

func corpusSample(maxBytes: Int = 4096) throws -> [Int32] {
    let corpus = URL(fileURLWithPath: "Datasets/corpus_phase26")
    let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpus)
    guard let manifest = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
        throw ResearchError("Phase 26 corpus unavailable")
    }
    let scheduler = PFPhase26CorpusScheduler(baseDirectory: corpus, datasetVersion: manifest.datasetVersion,
                                              records: acquisition.records, numLanes: 2)
    return scheduler.collectPartitionBytes(partition: .test, maxBytes: maxBytes)
}

func normOf(_ array: MLXArray) -> Double {
    eval(array)
    return sqrt(array.asArray(Float.self).reduce(0.0) { $0 + Double($1) * Double($1) })
}

func logProbability(_ raw: [Float], _ token: Int32) -> Double {
    let top = Double(raw.max() ?? 0)
    let denominator = raw.reduce(0.0) { $0 + exp(Double($1) - top) }
    return Double(raw[Int(token)]) - top - log(denominator)
}

func softplusStable(_ x: MLXArray) -> MLXArray {
    maximum(x, MLXArray(Float(0))) + log(MLXArray(Float(1)) + exp(-abs(x)))
}

func normalized(_ value: String, language: String) -> String {
    value.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
        .lowercased(with: Locale(identifier: language == "tr" ? "tr_TR" : "en_US"))
}

func wilson(_ hits: Int, _ total: Int) -> [String: Double] {
    guard total > 0 else { return ["lower": 0, "upper": 1] }
    let z = 1.959963984540054, n = Double(total), p = Double(hits) / Double(total)
    let denominator = 1 + z * z / n
    let center = (p + z * z / (2 * n)) / denominator
    let radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return ["lower": max(0, center - radius), "upper": min(1, center + radius)]
}

struct ProbeStep {
    let logits: [Float]
    let state: [String: MLXArray]
    let hidden: MLXArray
}

func probeStep(_ model: any PFUnifiedArchitectureModeling, token: Int32,
               state: [String: MLXArray]?) -> ProbeStep {
    let result = model.forwardStepOpaque(tokenID: token, state: state, allowEarlyExit: false)
    eval([result.logits, result.hiddenSummary] + Array(result.nextState.values))
    return ProbeStep(logits: result.logits.asArray(Float.self), state: result.nextState,
                     hidden: result.hiddenSummary)
}

func probePrefix(_ model: any PFUnifiedArchitectureModeling, tokens: [Int32],
                 start: [String: MLXArray]? = nil) -> ProbeStep {
    precondition(!tokens.isEmpty)
    var state = start
    var last: ProbeStep? = nil
    for token in tokens {
        last = probeStep(model, token: token, state: state)
        state = last!.state
    }
    return last!
}

func greedy(_ model: any PFUnifiedArchitectureModeling, boundary: ProbeStep,
            terminator: Int32, maxBytes: Int = 48) -> String {
    var step = boundary
    var bytes: [UInt8] = []
    for _ in 0..<maxBytes {
        let choice = Int32(step.logits.indices.max { step.logits[$0] < step.logits[$1] } ?? 0)
        if choice == terminator || choice == Int32(ByteEncoder.eosTokenId) || choice >= 256 { break }
        bytes.append(UInt8(choice))
        step = probeStep(model, token: choice, state: step.state)
    }
    return String(decoding: bytes, as: UTF8.self)
}

func teacherScore(_ model: any PFUnifiedArchitectureModeling, boundary: ProbeStep,
                  answer: String, terminator: Int32) -> Double {
    let targets = answer.utf8.map(Int32.init) + [terminator]
    var step = boundary
    var score = 0.0
    for (index, token) in targets.enumerated() {
        score += logProbability(step.logits, token)
        if index + 1 < targets.count { step = probeStep(model, token: token, state: step.state) }
    }
    return score
}

func firstDifferentBytes(_ left: String, _ right: String, terminator: Int32 = 10) -> (common: [Int32], a: Int32, b: Int32) {
    let a = left.utf8.map(Int32.init) + [terminator]
    let b = right.utf8.map(Int32.init) + [terminator]
    let shared = zip(a, b).prefix { $0.0 == $0.1 }.count
    precondition(shared < a.count && shared < b.count)
    return (Array(a.prefix(shared)), a[shared], b[shared])
}
