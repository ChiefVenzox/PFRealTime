import Foundation
import CryptoKit
import MLX
import PFByteEngine
import PFNeural
import PFTraining

private func loadCandidate(_ arm: String, seed: UInt64, steps: Int = 100) throws -> PFUnifiedNeuralArchitectureV2_10M {
    let model = try loadV2(seed: seed)
    let directory = URL(fileURLWithPath: "Checkpoints/phase29ar2_research/\(arm)_seed\(seed)_steps\(steps)/latest")
    let metaData = try Data(contentsOf: directory.appendingPathComponent("metadata.json"))
    guard let meta = try JSONSerialization.jsonObject(with: metaData) as? [String: Any],
          let expected = meta["weightsSHA256"] as? String else { throw ResearchError("Candidate metadata invalid") }
    let data = try Data(contentsOf: directory.appendingPathComponent("weights.bin"))
    let actual = CryptoKit.SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    guard actual == expected else { throw ResearchError("Candidate weight digest mismatch") }
    guard let weights = try PropertyListSerialization.propertyList(from: data, format: nil) as? [String: [Float]],
          let shapes = try JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("shapes.json"))) as? [String: [Int]] else {
        throw ResearchError("Candidate weights unreadable")
    }
    var parameters: [String: MLXArray] = [:]
    for (name, array) in weights {
        guard let shape = shapes[name], shape.reduce(1, *) == array.count else {
            throw ResearchError("Candidate shape mismatch: \(name)")
        }
        parameters[name] = MLXArray(array).reshaped(shape)
    }
    guard parameters.keys.count == model.parameters.keys.count else { throw ResearchError("Candidate parameter keys incomplete") }
    model.parameters = parameters
    return model
}

private func scheduler() throws -> PFPhase26CorpusScheduler {
    let corpus = URL(fileURLWithPath: "Datasets/corpus_phase26")
    let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpus)
    guard let manifest = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
        throw ResearchError("Phase 26 corpus unavailable")
    }
    return PFPhase26CorpusScheduler(baseDirectory: corpus, datasetVersion: manifest.datasetVersion,
                                    records: acquisition.records, numLanes: 2)
}

private func repositoryGeneration(_ model: PFUnifiedNeuralArchitectureV2_10M) throws -> [String: Any] {
    let data = try Data(contentsOf: URL(fileURLWithPath: "Datasets/repository_qa/qa_records_phase28.json"))
    guard let records = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
        throw ResearchError("Historical repository QA invalid")
    }
    let seen = records.filter { $0["partition"] as? String == "train" }
        .sorted { ($0["id"] as! String) < ($1["id"] as! String) }.prefix(8)
    let validation = records.filter { $0["partition"] as? String == "validation" }
        .sorted { ($0["id"] as! String) < ($1["id"] as! String) }
    var rows: [[String: Any]] = []
    for (category, subset) in [("seen_train", Array(seen)), ("heldout_symbol_validation", validation)] {
        for row in subset {
            let question = row["question"] as! String, answer = row["answer"] as! String
            let prompt = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: question,
                                                                            language: "en", isFreshConversation: true)
            let generated = greedy(model, boundary: probePrefix(model, tokens: prompt),
                                   terminator: Int32(ByteEncoder.eosTokenId), maxBytes: 160)
            rows.append(["id": row["id"]!, "category": category,
                         "expected": answer, "generated": generated,
                         "exact": normalized(generated, language: "en") == normalized(answer, language: "en")])
        }
    }
    let summaries = ["seen_train", "heldout_symbol_validation"].map { category -> [String: Any] in
        let selected = rows.filter { $0["category"] as? String == category }
        return ["category": category, "count": selected.count,
                "exact": selected.filter { $0["exact"] as? Bool == true }.count]
    }
    return ["rows": rows, "summaries": summaries,
            "interpretation": "Held-out symbols are not a valid memorization test; locked test excluded"]
}

func runRetention(_ label: String, seed: UInt64? = nil, steps: Int = 100) throws {
    let model: PFUnifiedNeuralArchitectureV2_10M
    let identifier: String
    if label == "baseline" { model = try loadV2(); identifier = "baseline" }
    else {
        guard let seed else { throw ResearchError("Candidate retention requires seed") }
        model = try loadCandidate(label, seed: seed, steps: steps)
        identifier = "\(label)_seed\(seed)_steps\(steps)"
    }
    let corpus = try scheduler()
    let definitions: [(String, CorpusPartition, String?, Int)] = [
        ("validation_all", .validation, nil, 6_144),
        ("validation_en", .validation, "en", 4_096),
        ("validation_tr", .validation, "tr", 4_096),
        ("test_all", .test, nil, 24_576),
        ("test_en", .test, "en", 16_384),
        ("test_tr", .test, "tr", 16_384),
    ]
    var metrics: [String: Any] = [:]
    for (name, partition, language, count) in definitions {
        let sample = corpus.collectPartitionBytes(partition: partition, language: language, maxBytes: count)
        metrics[name] = try retentionSample(model: model, lineage: identifier, sample: sample)
        print("retention \(identifier) \(name) complete")
        fflush(stdout)
    }
    let repository = try repositoryGeneration(model)
    try writeJSON(["candidate": identifier, "metrics": metrics, "repositoryQA": repository,
                   "samplePolicy": "Historical Phase 26 validation/test partitions with fixed byte caps; identical across candidates; no locked repository test",
                   "historicalGateStatus": "Diagnostic unless exact original Gate H/I evaluator and matched checkpoint lineage are verified"],
                  "retention_\(identifier).json")
}
