import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFTraining
import PFBenchmark

public func runPhase21Sampling() {
    print("===================================================================")
    print(" PFRealTime — Phase 21: Natural Language Generation & Coherence Audit")
    print(" Pure Swift 6 & MLX-Swift | Checkpoint-Restored Native Inference")
    print("===================================================================\n")

    let ckptDir = URL(fileURLWithPath: "Checkpoints/phase21_checkpoint")
    let streamer = PFRealCorpusStreamer(baseDirectory: URL(fileURLWithPath: "Datasets/corpus_store"))

    let model = PFUnifiedNeuralArchitectureV1()
    let engine = PFSustainedLearningEngineV2(model: model, streamer: streamer)

    print("1. Restoring checkpoint from: \(ckptDir.path)...")
    do {
        try engine.restoreCheckpoint(from: ckptDir)
        print("   • Checkpoint successfully restored: Step \(engine.totalOptimizerSteps), Processed Bytes: \(engine.totalProcessedBytes).")
    } catch {
        print("   • Checkpoint restoration warning: \(error.localizedDescription). Proceeding with current parameters.")
    }

    func generate(
        prompt: String,
        maxTokens: Int,
        temperature: Float? // nil for greedy argmax
    ) -> (text: String, rawHex: String, utf8Validity: Float) {
        var pBytes = Array(prompt.utf8).map { Int32($0) }
        var curState: PFAdaptiveMemoryV5.MemoryState? = nil
        var lastTok: Int32 = 32 // default space if empty

        if !pBytes.isEmpty {
            let inArr = MLXArray(pBytes).reshaped([1, pBytes.count])
            let (_, initState) = model.forwardSequence(tokens: inArr, isDocumentStart: true)
            curState = initState
            lastTok = pBytes.last!
        } else {
            // Unconditional generation starting from doc reset
            lastTok = Int32(ByteEncoder.resetTokenId)
        }

        var generatedBytes: [UInt8] = []

        for _ in 0..<maxTokens {
            let (logits, nextS, _, _) = model.forwardStep(tokenID: lastTok, state: curState, allowEarlyExit: false)
            curState = nextS

            let sampledTok: Int32
            if let temp = temperature, temp > 0.05 {
                let scaledLogits = logits / MLXArray(temp)
                let probs = softmax(scaledLogits, axis: -1)
                eval(probs)
                let pArr = probs.squeezed(axis: 0).asArray(Float.self)
                let r = Float.random(in: 0.0..<1.0)
                var cum: Float = 0.0
                var chosen: Int32 = 0
                for (idx, p) in pArr.enumerated() {
                    cum += p
                    if r <= cum {
                        chosen = Int32(idx)
                        break
                    }
                }
                sampledTok = chosen
            } else {
                let best = argMax(logits, axis: -1).item(Int32.self)
                sampledTok = best
            }

            if sampledTok >= 0 && sampledTok < 256 {
                generatedBytes.append(UInt8(sampledTok))
            }
            lastTok = sampledTok
        }

        let rawHex = generatedBytes.map { String(format: "%02x", $0) }.joined(separator: " ")
        let validUtf8 = PFUnifiedIntelligenceBenchmarkV2.computeUTF8Validity(tokens: generatedBytes.map { Int($0) })
        let decoded = String(bytes: generatedBytes, encoding: .utf8) ?? String(decoding: generatedBytes, as: UTF8.self)
        return (text: decoded, rawHex: rawHex, utf8Validity: validUtf8)
    }

    struct SampleRecord: Codable {
        let index: Int
        let language: String
        let mode: String
        let promptType: String
        let promptText: String
        let targetLength: Int
        let temperature: Float?
        let rawGeneratedText: String
        let rawHex: String
        let utf8ValidityPercentage: Float
        let isRepetitive: Bool
        let hasCoherentWords: Bool
    }

    var allRecords: [SampleRecord] = []

    // 10 English Prompts
    let enConfigs: [(prompt: String, mode: String, temp: Float?, len: Int)] = [
        ("", "Unconditional Greedy Short", nil, 32),
        ("", "Unconditional Stochastic Long", 0.7, 128),
        ("The nature of consciousness and cognition", "Conditioned Greedy Short", nil, 32),
        ("Kernel subsystems manage process memory", "Conditioned Stochastic Short", 0.7, 64),
        ("Darwin observed natural selection in finches", "Conditioned Stochastic Long", 0.8, 128),
        ("Epistemological limits of empirical knowledge", "Conditioned Greedy Long", nil, 128),
        ("POSIX standard defines file descriptors as", "Conditioned Stochastic Short", 0.7, 64),
        ("Memory persistence across temporal scales", "Conditioned Stochastic Long", 0.9, 128),
        ("In the beginning, computational neural models", "Conditioned Greedy Short", nil, 32),
        ("The fundamental theorem of arithmetic states that", "Conditioned Stochastic Long", 0.7, 128)
    ]

    print("--- [ENGLISH LANGUAGE GENERATION BATTERY (10 SAMPLES)] ---")
    for (i, cfg) in enConfigs.enumerated() {
        let res = generate(prompt: cfg.prompt, maxTokens: cfg.len, temperature: cfg.temp)
        let repRate = PFUnifiedIntelligenceBenchmarkV2.computeRepetitionRate(tokens: Array(res.text.utf8).map { Int($0) })
        let isRep = repRate > 0.35
        let hasWords = res.text.split(separator: " ").count >= 2

        let rec = SampleRecord(
            index: i + 1,
            language: "English",
            mode: cfg.mode,
            promptType: cfg.prompt.isEmpty ? "Unconditional" : "Prompt-Conditioned",
            promptText: cfg.prompt,
            targetLength: cfg.len,
            temperature: cfg.temp,
            rawGeneratedText: res.text,
            rawHex: res.rawHex,
            utf8ValidityPercentage: res.utf8Validity,
            isRepetitive: isRep,
            hasCoherentWords: hasWords
        )
        allRecords.append(rec)

        print(String(format: "[EN %02d] Mode: %@ | Len: %d | Temp: %@", i + 1, cfg.mode, cfg.len, cfg.temp != nil ? String(format: "%.1f", cfg.temp!) : "Greedy"))
        print("   • Prompt: \"\(cfg.prompt)\"")
        print("   • Raw Output: \"\(res.text.replacingOccurrences(of: "\n", with: "\\n"))\"")
        print("   • UTF-8: \(String(format: "%.1f%%", res.utf8Validity)) | Repetitive: \(isRep) | Hex: \(res.rawHex.prefix(32))...\n")
    }

    // 10 Turkish Prompts
    let trConfigs: [(prompt: String, mode: String, temp: Float?, len: Int)] = [
        ("", "Kosulsuz Acgozlu Kisa", nil, 32),
        ("", "Kosulsuz Olasiliksal Uzun", 0.7, 128),
        ("Zihnin ve bilincin noral temelleri", "Kosullu Acgozlu Kisa", nil, 32),
        ("Turk edebiyatinda felsefi dusunce gelenegi", "Kosullu Olasiliksal Kisa", 0.7, 64),
        ("Isletim sistemi cekirdegi bellek yonetimini", "Kosullu Olasiliksal Uzun", 0.8, 128),
        ("Yapay zeka modellerinde surekli ogrenme ve bellek", "Kosullu Acgozlu Uzun", nil, 128),
        ("Bilimsel yontemin temel ilkeleri gozlem ve", "Kosullu Olasiliksal Kisa", 0.7, 64),
        ("Noronlar arasi sinaptik agirliklarin evrimi", "Kosullu Olasiliksal Uzun", 0.9, 128),
        ("Zamanin akisi icinde ogrenilen temsiller", "Kosullu Acgozlu Kisa", nil, 32),
        ("Mantik ve matematiksel kanitlarin dogasi geregi", "Kosullu Olasiliksal Uzun", 0.7, 128)
    ]

    print("--- [TURKISH LANGUAGE GENERATION BATTERY (10 SAMPLES)] ---")
    for (i, cfg) in trConfigs.enumerated() {
        let res = generate(prompt: cfg.prompt, maxTokens: cfg.len, temperature: cfg.temp)
        let repRate = PFUnifiedIntelligenceBenchmarkV2.computeRepetitionRate(tokens: Array(res.text.utf8).map { Int($0) })
        let isRep = repRate > 0.35
        let hasWords = res.text.split(separator: " ").count >= 2

        let rec = SampleRecord(
            index: i + 1,
            language: "Turkish",
            mode: cfg.mode,
            promptType: cfg.prompt.isEmpty ? "Unconditional" : "Prompt-Conditioned",
            promptText: cfg.prompt,
            targetLength: cfg.len,
            temperature: cfg.temp,
            rawGeneratedText: res.text,
            rawHex: res.rawHex,
            utf8ValidityPercentage: res.utf8Validity,
            isRepetitive: isRep,
            hasCoherentWords: hasWords
        )
        allRecords.append(rec)

        print(String(format: "[TR %02d] Mode: %@ | Len: %d | Temp: %@", i + 1, cfg.mode, cfg.len, cfg.temp != nil ? String(format: "%.1f", cfg.temp!) : "Greedy"))
        print("   • Prompt: \"\(cfg.prompt)\"")
        print("   • Raw Output: \"\(res.text.replacingOccurrences(of: "\n", with: "\\n"))\"")
        print("   • UTF-8: \(String(format: "%.1f%%", res.utf8Validity)) | Repetitive: \(isRep) | Hex: \(res.rawHex.prefix(32))...\n")
    }

    // Persist to Evidence
    let outURL = URL(fileURLWithPath: "Evidence/phase21/natural_language_generation_samples.json")
    let encoder = JSONEncoder()
    encoder.outputFormatting = .prettyPrinted
    if let data = try? encoder.encode(allRecords) {
        try? data.write(to: outURL)
        print("Saved 20 raw natural language generation samples to: \(outURL.path)")
    }
}
