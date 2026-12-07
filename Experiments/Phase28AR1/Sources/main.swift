import Foundation
import MLX
import MLXRandom
import PFByteEngine
import PFNeural
import PFTraining

// MLX reads this at first matmul and otherwise defaults to TF32 on Metal.
// R1 uses precise FP32 kernels by default; the opt-in flag preserves a
// reproducible historical TF32-on control in a fresh process.
if !CommandLine.arguments.contains("--tf32-on-control") {
    setenv("MLX_ENABLE_TF32", "0", 1)
}

func maxAbs(_ a: MLXArray, _ b: MLXArray) -> Double {
    let d = abs(a - b).max()
    eval(d)
    return Double(d.item(Float.self))
}
func maxAbsArray(_ a: [Float], _ b: [Float]) -> Double {
    zip(a, b).map { abs(Double($0) - Double($1)) }.max() ?? 0
}
func argmax(_ a: [Float]) -> Int { a.indices.max(by: { a[$0] < a[$1] }) ?? 0 }
func topTwoGap(_ a: [Float]) -> Double {
    let top = a.sorted(by: >)
    return top.count >= 2 ? Double(top[0] - top[1]) : .infinity
}
func jsd(_ a: [Float], _ b: [Float]) -> Double {
    let ma = Double(a.max() ?? 0), mb = Double(b.max() ?? 0)
    let aa = a.map { exp(Double($0) - ma) }, bb = b.map { exp(Double($0) - mb) }
    let sa = aa.reduce(0, +), sb = bb.reduce(0, +)
    return zip(aa, bb).reduce(0.0) { total, pair in
        let p = max(1e-15, pair.0 / sa), q = max(1e-15, pair.1 / sb), m = (p + q) / 2
        return total + (p * log(p / m) + q * log(q / m)) / 2
    }
}
func stateParts(_ state: PFAdaptiveMemoryV6.MemoryStateV6) -> [(String, MLXArray)] {
    [("fast", state.sFast), ("mid", state.sMid), ("phrase", state.sPhrase),
     ("slow", state.sSlow), ("ultra", state.sUltra), ("matrix", state.matrixMem)]
}
func stateDistances(_ a: PFAdaptiveMemoryV6.MemoryStateV6,
                    _ b: PFAdaptiveMemoryV6.MemoryStateV6) -> [String: Double] {
    var result: [String: Double] = [:]
    for (left, right) in zip(stateParts(a), stateParts(b)) {
        result[left.0] = maxAbs(left.1, right.1)
    }
    return result
}
func last(_ array: MLXArray, at position: Int, width: Int) -> MLXArray {
    array[0..., position, 0...].reshaped([1, width])
}
func projectionDifferences(_ memory: PFAdaptiveMemoryV6, xSeq: MLXArray,
                           position: Int, x: MLXArray) -> [String: Double] {
    let projections: [(String, MLXArray)] = [
        ("r_fast", memory.wR_fast), ("b_fast", memory.wB_fast), ("g_fast", memory.wG_fast),
        ("r_mid", memory.wR_mid), ("b_mid", memory.wB_mid), ("g_mid", memory.wG_mid),
        ("r_phrase", memory.wR_phrase), ("b_phrase", memory.wB_phrase), ("g_phrase", memory.wG_phrase),
        ("r_slow", memory.wR_slow), ("b_slow", memory.wB_slow), ("g_slow", memory.wG_slow),
        ("r_ultra", memory.wR_ultra), ("b_ultra", memory.wB_ultra), ("g_ultra", memory.wG_ultra),
        ("key", memory.wKey), ("val", memory.wVal), ("query", memory.wQuery),
        ("write_gate", memory.wWriteGate), ("erase_gate", memory.wEraseGate),
    ]
    let fused = matmul(xSeq, concatenated(projections.map(\.1), axis: -1))
    var column = 0
    var result: [String: Double] = [:]
    for (name, weight) in projections {
        let width = weight.shape[1]
        let piece = fused[0..., position, column..<(column + width)].reshaped([1, width])
        result[name] = maxAbs(piece, matmul(x, weight))
        column += width
    }
    return result
}
func writeJSON(_ object: [String: Any], to url: URL) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    try data.write(to: url, options: .atomic)
}
func detached(_ s: PFAdaptiveMemoryV6.MemoryStateV6) -> PFAdaptiveMemoryV6.MemoryStateV6 {
    (sFast: stopGradient(s.sFast), sMid: stopGradient(s.sMid),
     sPhrase: stopGradient(s.sPhrase), sSlow: stopGradient(s.sSlow),
     sUltra: stopGradient(s.sUltra), matrixMem: stopGradient(s.matrixMem))
}
func logProbability(_ raw: [Float], target: Int) -> Double {
    let top = Double(raw.max() ?? 0)
    let sum = raw.reduce(0.0) { $0 + exp(Double($1) - top) }
    return Double(raw[target]) - top - log(sum)
}
func sampleBPB(model: PFUnifiedNeuralArchitectureV2_10M,
               scheduler: PFPhase26CorpusScheduler) -> [String: Any] {
    let tokens = scheduler.collectPartitionBytes(partition: .test, maxBytes: 24_576)
    let window = 256
    var fullState: PFAdaptiveMemoryV6.MemoryStateV6? = nil
    var stepState: PFAdaptiveMemoryV6.MemoryStateV6? = nil
    var fullNLL = 0.0, stepNLL = 0.0, scored = 0
    var maxLogitDifference = 0.0
    let start = Date()
    var offset = 0
    model.memoryV6.useAcceleratedMetalKernels = true
    while offset + window + 1 <= tokens.count {
        let slice = Array(tokens[offset..<(offset + window + 1)])
        let input = MLXArray(Array(slice[0..<window])).reshaped([1, window])
        let (fullLogits, _, _, nextFull) = model.forwardSequence(
            tokens: input, initialState: fullState, isDocumentStart: offset == 0)
        eval(fullLogits, nextFull.sFast, nextFull.matrixMem)
        let allFull = fullLogits.asArray(Float.self)
        var skipLanguagePrefix = 0
        for pos in 0..<window {
            let (stepLogits, nextStep, _, _, _) = model.forwardStep(tokenID: slice[pos], state: stepState)
            eval(stepLogits)
            let stepRaw = stepLogits.asArray(Float.self)
            stepState = detached(nextStep)
            let fullRaw = Array(allFull[(pos * model.vocabSize)..<((pos + 1) * model.vocabSize)])
            maxLogitDifference = max(maxLogitDifference, maxAbsArray(fullRaw, stepRaw))
            let target = Int(slice[pos + 1])
            if target == ByteEncoder.resetTokenId { continue }
            if slice[pos] == 263 { skipLanguagePrefix = 8 }
            if skipLanguagePrefix > 0 { skipLanguagePrefix -= 1; continue }
            fullNLL -= logProbability(fullRaw, target: target)
            stepNLL -= logProbability(stepRaw, target: target)
            scored += 1
        }
        fullState = detached(nextFull)
        offset += window
    }
    let elapsed = Date().timeIntervalSince(start)
    let fullMean = fullNLL / Double(scored), stepMean = stepNLL / Double(scored)
    return ["sampleBytes": 24_576, "targets": scored, "elapsedSeconds": elapsed,
            "fullMetalNLL": fullMean, "fullMetalBPB": fullMean / log(2),
            "fullMetalPerplexity": exp(fullMean), "correctedStepNLL": stepMean,
            "correctedStepBPB": stepMean / log(2), "correctedStepPerplexity": exp(stepMean),
            "stepMinusFullBPB": (stepMean - fullMean) / log(2),
            "maximumAbsLogitDifference": maxLogitDifference]
}

func doubleReference() -> [String: Any] {
    let d = 256, steps = 4
    var state = [Double](repeating: 0, count: d)
    var aRows: [[Double]] = [], uRows: [[Double]] = [], reference: [[Double]] = []
    for t in 0..<steps {
        let a = (0..<d).map { 0.42 + 0.18 * sin(Double(t * d + $0) * 0.013) }
        let u = (0..<d).map { 0.11 * cos(Double(t * d + $0) * 0.029) }
        let un = (0..<d).map { a[$0] * state[$0] + u[$0] }
        let rrms = 1 / sqrt(un.reduce(0) { $0 + $1 * $1 } / Double(d) + 1e-5)
        state = un.map { $0 * rrms }
        aRows.append(a); uRows.append(u); reference.append(state)
    }
    let aMLX = MLXArray(aRows.flatMap { $0.map(Float.init) }).reshaped([1, steps, d])
    let uMLX = MLXArray(uRows.flatMap { $0.map(Float.init) }).reshaped([1, steps, d])
    let zero = MLXArray.zeros([1, d])
    let mask = MLXArray.ones([1, steps])
    let (metal, _, _) = PFMetalAssociativeScan.scanRMSBandExact(aSeq: aMLX, uSeq: uMLX, s0: zero, resetMask: mask)
    eval(metal)
    let got = metal.asArray(Float.self)
    var perStep: [Double] = []
    for t in 0..<steps {
        let actual = Array(got[(t * d)..<((t + 1) * d)]).map(Double.init)
        perStep.append(zip(actual, reference[t]).map { abs($0 - $1) }.max() ?? 0)
    }
    return ["formula": "s_t=(a_t*s_(t-1)+u_t)/sqrt(mean(un_t^2)+1e-5)",
            "precision": "Double CPU reference versus Float32 Metal kernel",
            "dimension": d, "steps": steps, "maxAbsByStep": perStep,
            "maxAbs": perStep.max() ?? 0]
}
func doubleMatrixReference() -> [String: Any] {
    let keyWidth = 128, valueWidth = 256, steps = 3
    let keys = (0..<(steps * keyWidth)).map { 0.12 * sin(Double($0) * 0.019) }
    let values = (0..<(steps * valueWidth)).map { 0.09 * cos(Double($0) * 0.031) }
    let queries = (0..<(steps * keyWidth)).map { 0.08 * sin(Double($0) * 0.023) }
    let writes = [0.24, 0.31, 0.18]
    let erases = (0..<(steps * keyWidth)).map { 0.3 + 0.08 * cos(Double($0) * 0.017) }
    let resets: [Float] = [1, 1, 0]
    var memory = [Double](repeating: 0, count: keyWidth * valueWidth)
    var refRetrieved: [Double] = []
    for t in 0..<steps {
        if resets[t] == 0 { memory = [Double](repeating: 0, count: memory.count) }
        for k in 0..<keyWidth {
            for v in 0..<valueWidth {
                let i = k * valueWidth + v
                memory[i] = memory[i] * (1 - erases[t * keyWidth + k] * writes[t]) +
                    keys[t * keyWidth + k] * values[t * valueWidth + v] * writes[t]
            }
        }
        for v in 0..<valueWidth {
            var sum = 0.0
            for k in 0..<keyWidth { sum += queries[t * keyWidth + k] * memory[k * valueWidth + v] }
            refRetrieved.append(sum)
        }
    }
    let k = MLXArray(keys.map(Float.init)).reshaped([1, steps, keyWidth])
    let v = MLXArray(values.map(Float.init)).reshaped([1, steps, valueWidth])
    let q = MLXArray(queries.map(Float.init)).reshaped([1, steps, keyWidth])
    let w = MLXArray(writes.map(Float.init)).reshaped([1, steps, 1])
    let e = MLXArray(erases.map(Float.init)).reshaped([1, steps, keyWidth])
    let r = MLXArray(resets).reshaped([1, steps])
    let (retrieved, _, matrix) = PFMetalAssociativeScan.scanAssociativeMatrixMemoryV6(
        keySeq: k, valSeq: v, querySeq: q, wgSeq: w, egSeq: e,
        initMat: MLXArray.zeros([1, keyWidth, valueWidth]), resetMask: r)
    eval(retrieved, matrix)
    let gotRet = retrieved.asArray(Float.self).map(Double.init)
    let gotMat = matrix.asArray(Float.self).map(Double.init)
    return ["formula": "M_t=(1-e_t*w_t)*M_(t-1)+w_t*k_t*v_t^T; retrieved_t=q_t*M_t",
            "precision": "Double CPU reference versus Float32 Metal kernel",
            "keyDimension": keyWidth, "valueDimension": valueWidth, "steps": steps,
            "middleResetApplied": true,
            "finalMatrixMaxAbs": zip(gotMat, memory).map { abs($0 - $1) }.max() ?? 0,
            "retrievalMaxAbs": zip(gotRet, refRetrieved).map { abs($0 - $1) }.max() ?? 0]
}

do {
    let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    let out = root.appendingPathComponent("Experiments/Phase28AR1")
    let checkpoint = root.appendingPathComponent("Checkpoints/phase26_fp32_completion_20261207/latest")
    let corpus = root.appendingPathComponent("Datasets/corpus_phase26")
    let acquisition = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: corpus)
    guard let manifest = acquisition.loadExistingIfSatisfied(minRequiredBytes: 10_000) else {
        throw NSError(domain: "Phase28Math", code: 1)
    }
    let scheduler = PFPhase26CorpusScheduler(baseDirectory: corpus, datasetVersion: manifest.datasetVersion,
                                              records: acquisition.records, numLanes: 2)
    MLXRandom.seed(280_028)
    let model = PFUnifiedNeuralArchitectureV2_10M()
    let loader = PFSustainedLearningEngineV4(model: model, scheduler: scheduler, batchSize: 2, chunkSize: 1024)
    _ = try loader.migrateOrRestore(from: checkpoint, preserveOptimizerState: false)
    if CommandLine.arguments.contains("--semantic-manifest") {
        let report = try writeSemanticManifest(makeSemanticDataset(), to: out)
        guard (report["uniqueIDs"] as? Bool) == true,
              (report["validPairs"] as? Bool) == true,
              (report["exactContextLeakageCount"] as? Int) == 0,
              (report["normalizedTemplateOverlapAcrossSplits"] as? Int) == 0 else {
            throw NSError(domain: "Semantic dataset integrity failed", code: 10)
        }
        print("Semantic manifest: \(report["counts"]!)")
        exit(0)
    }
    if CommandLine.arguments.contains("--optimizer-compat") {
        guard getenv("MLX_ENABLE_TF32").map({ String(cString: $0) == "0" }) ?? false else {
            throw NSError(domain: "TF32 must be disabled", code: 17)
        }
        let result = try optimizerCompatibility(model, root: root)
        try writeJSON(result, to: out.appendingPathComponent("optimizer_compatibility.json"))
        print("Optimizer compatibility measurement complete")
        exit(0)
    }
    if CommandLine.arguments.contains("--semantic-baseline") {
        guard getenv("MLX_ENABLE_TF32").map({ String(cString: $0) == "0" }) ?? false else {
            throw NSError(domain: "TF32 must be disabled", code: 11)
        }
        let development = makeSemanticDataset().filter { $0.split == "development" }
        let result = semanticEvaluate(model, examples: development, controls: false)
        try writeJSON(result, to: out.appendingPathComponent("development_baseline.json"))
        print("Semantic baseline development complete")
        exit(0)
    }
    if let arg = CommandLine.arguments.first(where: { $0.hasPrefix("--semantic-arm=") }) {
        guard getenv("MLX_ENABLE_TF32").map({ String(cString: $0) == "0" }) ?? false else {
            throw NSError(domain: "TF32 must be disabled", code: 12)
        }
        let gate = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent("gate_a1_fused.json"))) as! [String: Any]
        let sample = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent("sample_bpb_fused.json"))) as! [String: Any]
        let objective = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent("optimized_objective_audit.json"))) as! [String: Any]
        guard (gate["gateA1ProbePass"] as? Bool) == true,
              (sample["maximumAbsLogitDifference"] as? Double ?? .infinity) <= 0.02,
              (sample["fullMetalBPB"] as? Double ?? .infinity) <= 2.10,
              (objective["pass"] as? Bool) == true else {
            throw NSError(domain: "A1 numerical gate failed", code: 13)
        }
        let arm = arg.replacingOccurrences(of: "--semantic-arm=", with: "")
        let result = try runSemanticArm(model, all: makeSemanticDataset(), arm: arm, root: root)
        print("Semantic \(arm): \(result["endStep"]!) steps")
        exit(0)
    }
    if let arg = CommandLine.arguments.first(where: { $0.hasPrefix("--semantic-heldout=") }) {
        guard getenv("MLX_ENABLE_TF32").map({ String(cString: $0) == "0" }) ?? false else {
            throw NSError(domain: "TF32 must be disabled", code: 14)
        }
        let arm = arg.replacingOccurrences(of: "--semantic-heldout=", with: "")
        let selection = try JSONSerialization.jsonObject(with: Data(contentsOf: out.appendingPathComponent("semantic_selection.json"))) as! [String: Any]
        guard selection["selectedArm"] as? String == arm,
              !FileManager.default.fileExists(atPath: out.appendingPathComponent("locked_test_\(arm).json").path) else {
            throw NSError(domain: "Locked test selection or single-use guard failed", code: 15)
        }
        _ = try loadSemanticCheckpoint(model: model, arm: arm, root: root)
        let held = makeSemanticDataset().filter { $0.split == "locked_test" }
        let result = semanticEvaluate(model, examples: held, controls: true)
        try writeJSON(result, to: out.appendingPathComponent("locked_test_\(arm).json"))
        print("Locked semantic test complete for \(arm)")
        exit(0)
    }
    if let arg = CommandLine.arguments.first(where: { $0.hasPrefix("--semantic-bpb=") }) {
        guard getenv("MLX_ENABLE_TF32").map({ String(cString: $0) == "0" }) ?? false else {
            throw NSError(domain: "TF32 must be disabled", code: 16)
        }
        let arm = arg.replacingOccurrences(of: "--semantic-bpb=", with: "")
        _ = try loadSemanticCheckpoint(model: model, arm: arm, root: root)
        let result = sampleBPB(model: model, scheduler: scheduler)
        try writeJSON(result, to: out.appendingPathComponent("sample_bpb_\(arm).json"))
        print("Semantic \(arm) sample BPB \(result["fullMetalBPB"]!)")
        exit(0)
    }
    if let arg = CommandLine.arguments.first(where: { $0.hasPrefix("--critical-pair=") }) {
        let arm = arg.replacingOccurrences(of: "--critical-pair=", with: "")
        _ = try loadSemanticCheckpoint(model: model, arm: arm, root: root)
        let cases: [SemanticExample] = [
            .init(id: "critical-tr-blue", split: "post_selection_diagnostic", language: "tr",
                  category: "critical_cat", pairID: "critical-tr", context: "Ali'nin kedisi mavidir.",
                  question: "Ali'nin kedisi ne renktir?", answer: "Mavi.", alternative: "Sarı."),
            .init(id: "critical-tr-yellow", split: "post_selection_diagnostic", language: "tr",
                  category: "critical_cat", pairID: "critical-tr", context: "Ali'nin kedisi sarıdır.",
                  question: "Ali'nin kedisi ne renktir?", answer: "Sarı.", alternative: "Mavi."),
            .init(id: "critical-en-blue", split: "post_selection_diagnostic", language: "en",
                  category: "critical_cat", pairID: "critical-en", context: "Ali's cat is blue.",
                  question: "What color is Ali's cat?", answer: "Blue.", alternative: "Yellow."),
            .init(id: "critical-en-yellow", split: "post_selection_diagnostic", language: "en",
                  category: "critical_cat", pairID: "critical-en", context: "Ali's cat is yellow.",
                  question: "What color is Ali's cat?", answer: "Yellow.", alternative: "Blue."),
        ]
        let result = semanticEvaluate(model, examples: cases, controls: true)
        try writeJSON(result, to: out.appendingPathComponent("critical_pair_\(arm).json"))
        print("Critical cat counterfactual diagnostic complete")
        exit(0)
    }
    if CommandLine.arguments.contains("--projection-audit") {
        let probe = Array("Hello, dünya! Testing 123.".utf8).map(Int32.init)
        let trained = projectionReferenceAudit(model, tokens: probe, label: "trained")
        MLXRandom.seed(280_128)
        let random = PFUnifiedNeuralArchitectureV2_10M()
        let randomReport = projectionReferenceAudit(random, tokens: probe, label: "random")
        try writeJSON(["trained": trained, "random": randomReport, "seed": 280_128],
                      to: out.appendingPathComponent("projection_reference.json"))
        print("Projection reference audit complete")
        exit(0)
    }
    if CommandLine.arguments.contains("--random-gate") {
        MLXRandom.seed(280_128)
        let random = PFUnifiedNeuralArchitectureV2_10M()
        let result = optimizedGateAudit(random, mode: "random_parameter_matched")
        let suffix = CommandLine.arguments.contains("--tf32-on-control") ? "tf32_on" : "tf32_off"
        try writeJSON(result, to: out.appendingPathComponent("random_gate_\(suffix).json"))
        print("Random model \(suffix): \(result["maximumRawAbsLogit"]!)")
        exit(0)
    }
    if CommandLine.arguments.contains("--canonical-audit") {
        let result = canonicalAudit(model)
        try writeJSON(result, to: out.appendingPathComponent("canonical_audit.json"))
        print("Canonical math audit: \(result["gateA2MathChecksPass"]!)")
        exit(0)
    }
    if CommandLine.arguments.contains("--objective-audit") {
        let result = optimizedObjectiveAudit(model)
        try writeJSON(result, to: out.appendingPathComponent("optimized_objective_audit.json"))
        print("Optimized objective audit: \(result["pass"]!)")
        exit(0)
    }
    if CommandLine.arguments.contains("--canonical-speed") {
        let result = canonicalSpeed(model)
        try writeJSON(result, to: out.appendingPathComponent("canonical_speed.json"))
        print("Canonical 64-byte continuation: \(result["totalSeconds"]!) seconds")
        exit(0)
    }
    let mode = CommandLine.arguments.first(where: { $0.hasPrefix("--projection=") })?.replacingOccurrences(of: "--projection=", with: "") ?? "fused"
    switch mode {
    case "fused": model.memoryV6.projectionExecution = .fused
    case "separateSequence": model.memoryV6.projectionExecution = .separateSequence
    case "separateToken": model.memoryV6.projectionExecution = .separateToken
    default: throw NSError(domain: "Invalid projection mode: \(mode)", code: 2)
    }
    if CommandLine.arguments.contains("--gate-a1") {
        let result = optimizedGateAudit(model, mode: mode)
        try writeJSON(result, to: out.appendingPathComponent("gate_a1_\(mode).json"))
        print("A1 \(mode): max raw logit \(result["maximumRawAbsLogit"]!)")
        exit(0)
    }
    if CommandLine.arguments.contains("--bpb") {
        let result = sampleBPB(model: model, scheduler: scheduler)
        try writeJSON(result, to: out.appendingPathComponent("sample_bpb_\(mode).json"))
        print("Sample BPB: full \(result["fullMetalBPB"]!), corrected step \(result["correctedStepBPB"]!)")
        exit(0)
    }
    let plain = Array("Hello, dünya! Testing 123.".utf8).map(Int32.init)
    let leading = [Int32(ByteEncoder.resetTokenId)] + PFLanguageConditioningEngine.prefixTokens(for: "en") + Array("Hello, world!".utf8).map(Int32.init)
    let middle = Array("hello".utf8).map(Int32.init) + [Int32(ByteEncoder.resetTokenId)] + Array("world".utf8).map(Int32.init)
    let dialogue = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: "What is two plus two?", language: "en", isFreshConversation: true)
    let suites: [(String, [Int32])] = [("plain", plain), ("leading_reset", leading),
                                      ("middle_reset", middle), ("dialogue", dialogue)]
    var reports: [[String: Any]] = []
    let memory = model.memoryV6
    for (label, tokens) in suites {
        var rows: [[String: Any]] = []
        var stepState: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        for t in tokens.indices {
            let prefix = Array(tokens[0...t])
            let xSeq = model.embedding[MLXArray(prefix).reshaped([1, prefix.count])]
            let mask = MLXArray(prefix.map { $0 == Int32(ByteEncoder.resetTokenId) ? Float(0) : Float(1) })
                .reshaped([1, prefix.count])
            let initState = memory.initialMemoryState(batchSize: 1)
            memory.useAcceleratedMetalKernels = true
            let (metalMemory, metalState) = memory.forwardSequenceFused(xSeq: xSeq, initialState: initState, resetMask: mask)
            let (metalLogits, _, _, _) = model.forwardSequence(tokens: MLXArray(prefix).reshaped([1, prefix.count]), isDocumentStart: true)
            memory.useAcceleratedMetalKernels = false
            let (seqMemory, seqState) = memory.forwardSequenceFused(xSeq: xSeq, initialState: initState, resetMask: mask)
            let (seqLogits, _, _, _) = model.forwardSequence(tokens: MLXArray(prefix).reshaped([1, prefix.count]), isDocumentStart: true)
            let previous = (tokens[t] == Int32(ByteEncoder.resetTokenId) || stepState == nil)
                ? memory.initialMemoryState(batchSize: 1) : stepState!
            let x = model.embedding[Int(tokens[t])].reshaped([1, model.embeddingDim])
            let projDiff = projectionDifferences(memory, xSeq: xSeq, position: t, x: x)
            let (stepMemory, directState) = memory.step(x: x, state: previous)
            let (stepLogits, nextState, _, _, _) = model.forwardStep(tokenID: tokens[t], state: stepState, allowEarlyExit: false)
            let key = tanh(matmul(x, memory.wKey)).reshaped([1, memory.keyDim, 1])
            let value = tanh(matmul(x, memory.wVal)).reshaped([1, 1, memory.valDim])
            let writeGate = sigmoid(matmul(x, memory.wWriteGate) + memory.bWriteGate).reshaped([1, 1, 1])
            let eltOuter = key * value
            let gemmOuter = matmul(key, value)
            let eltFirstState = eltOuter * writeGate
            stepState = nextState
            let mLogits = last(metalLogits, at: t, width: model.vocabSize)
            let sLogits = last(seqLogits, at: t, width: model.vocabSize)
            eval(mLogits, sLogits, stepLogits)
            let m = mLogits.asArray(Float.self), s = sLogits.asArray(Float.self), z = stepLogits.asArray(Float.self)
            let memM = last(metalMemory, at: t, width: memory.stateDim)
            let memS = last(seqMemory, at: t, width: memory.stateDim)
            let stages = stageDifferences(model, x: x, fullMemory: memM,
                                          stepMemory: stepMemory, fullLogits: mLogits,
                                          stepLogits: stepLogits)
            let row: [String: Any] = [
                "position": t, "token": tokens[t],
                "fusedVsSeparateProjections": projDiff,
                "elementwiseVsMatmulOuter": maxAbs(eltOuter, gemmOuter),
                "elementwiseFirstStateVsMetal": t == 0 ? maxAbs(eltFirstState, metalState.matrixMem) : -1,
                "elementwiseFirstStateVsStep": t == 0 ? maxAbs(eltFirstState, nextState.matrixMem) : -1,
                "metalVsSequentialStates": stateDistances(metalState, seqState),
                "sequentialVsStepStates": stateDistances(seqState, nextState),
                "stepDirectStateMax": stateDistances(directState, nextState).values.max() ?? 0,
                "metalVsSequentialMemoryOutput": maxAbs(memM, memS),
                "sequentialVsStepMemoryOutput": maxAbs(memS, stepMemory),
                "metalVsStepMemoryOutput": maxAbs(memM, stepMemory),
                "stagePropagation": stages,
                "metalVsStepLogitMax": maxAbsArray(m, z),
                "metalVsSequentialLogitMax": maxAbsArray(m, s),
                "sequentialVsStepLogitMax": maxAbsArray(s, z),
                "metalVsStepJSDNats": jsd(m, z),
                "metalArgmax": argmax(m), "stepArgmax": argmax(z),
                "metalTopTwoGap": topTwoGap(m), "stepTopTwoGap": topTwoGap(z),
            ]
            rows.append(row)
        }
        let maxLogit = rows.compactMap { $0["metalVsStepLogitMax"] as? Double }.max() ?? 0
        let maxJSD = rows.compactMap { $0["metalVsStepJSDNats"] as? Double }.max() ?? 0
        let mismatches = rows.filter { ($0["metalArgmax"] as? Int) != ($0["stepArgmax"] as? Int) }
        reports.append(["label": label, "tokens": tokens.map(Int.init), "positions": rows,
                        "maxAbsLogitDifference": maxLogit, "maxJSDNats": maxJSD,
                        "argmaxMismatchPositions": mismatches.compactMap { $0["position"] as? Int }])
        print("\(label): max logit \(maxLogit), max JSD \(maxJSD)")
    }
    let reference = doubleReference()
    let matrixReference = doubleMatrixReference()
    let allMax = reports.compactMap { $0["maxAbsLogitDifference"] as? Double }.max() ?? 0
    let result: [String: Any] = [
        "seed": 280_028, "checkpointStep": loader.globalStep,
        "thresholdMaxAbsLogit": 0.02, "trainedSuitePassed": allMax <= 0.02,
        "maximumAbsLogitDifference": allMax,
        "doublePrecisionRMSReference": reference,
        "doublePrecisionMatrixReference": matrixReference,
        "suites": reports,
    ]
    try writeJSON(result, to: out.appendingPathComponent("trace_\(mode).json"))
    print("Phase 28A initial equivalence: \(allMax <= 0.02 ? "PASS" : "FAIL")")
} catch {
    fputs("Phase 28 math audit failed: \(error)\n", stderr)
    exit(1)
}
