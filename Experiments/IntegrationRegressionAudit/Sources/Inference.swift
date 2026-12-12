import Foundation
import MLX
import PFByteEngine
import PFNeural

private func raw(_ array: MLXArray) -> [Float] {
    eval(array)
    return array.asArray(Float.self)
}

private func softmax(_ values: ArraySlice<Float>) -> [Double] {
    let m = Double(values.max() ?? 0)
    let e = values.map { exp(Double($0) - m) }
    let z = e.reduce(0,+)
    return e.map { $0/z }
}

private func metrics(_ left: [Float], _ right: [Float], vocab: Int) -> [String: Any] {
    precondition(left.count == right.count && left.count % vocab == 0)
    var maxAbs = 0.0, meanAbs = 0.0, maxRelative = 0.0, js = 0.0, disagree = 0
    for position in 0..<(left.count/vocab) {
        let lo = position*vocab, hi = lo+vocab
        let a = left[lo..<hi], b = right[lo..<hi]
        let pa = softmax(a), pb = softmax(b)
        let argA = a.enumerated().max(by: { $0.element < $1.element })!.offset
        let argB = b.enumerated().max(by: { $0.element < $1.element })!.offset
        disagree += argA == argB ? 0 : 1
        for i in 0..<vocab {
            let x = Double(left[lo+i]), y = Double(right[lo+i]), d = abs(x-y)
            maxAbs = max(maxAbs,d)
            meanAbs += d
            maxRelative = max(maxRelative,d/max(max(abs(x),abs(y)),1e-6))
            let mid = max((pa[i]+pb[i])/2,1e-300)
            js += 0.5*(pa[i]*log(max(pa[i],1e-300)/mid)+pb[i]*log(max(pb[i],1e-300)/mid))
        }
    }
    return ["maxAbsolute":maxAbs,"meanAbsolute":meanAbs/Double(left.count),
            "maxRelative":maxRelative,"meanJensenShannon":js/Double(left.count/vocab),
            "argmaxDisagreementCount":disagree]
}

private func stateMetrics(_ left: PFDeltaRuleMemoryV3.StateV3,
                          _ right: PFDeltaRuleMemoryV3.StateV3) -> [String: Double] {
    let a = PFUnifiedNeuralArchitectureV3_10M_Delta.packState(left)
    let b = PFUnifiedNeuralArchitectureV3_10M_Delta.packState(right)
    return Dictionary(uniqueKeysWithValues: a.keys.sorted().map { key in
        (key, auditMax(raw(a[key]!), raw(b[key]!)))
    })
}

private func stepSequence(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                          tokens: [Int32]) -> ([Float], PFDeltaRuleMemoryV3.StateV3) {
    var state: PFDeltaRuleMemoryV3.StateV3? = nil
    var logits: [Float] = []
    for token in tokens {
        let next = model.forwardStep(tokenID: token, state: state, allowEarlyExit: false)
        logits += raw(next.logits)
        state = next.nextState
    }
    return (logits,state!)
}

private func generate(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                      tokens: [Int32], maxBytes: Int = 12) -> [Int32] {
    var state: PFDeltaRuleMemoryV3.StateV3? = nil
    var logits: [Float] = []
    for token in tokens {
        let result = model.forwardStep(tokenID: token, state: state, allowEarlyExit: false)
        logits = raw(result.logits)
        state = result.nextState
    }
    var output: [Int32] = []
    for _ in 0..<maxBytes {
        let next = Int32(logits.enumerated().max(by: { $0.element < $1.element })!.offset)
        if next >= 256 { break }
        output.append(next)
        let result = model.forwardStep(tokenID: next, state: state, allowEarlyExit: false)
        logits = raw(result.logits)
        state = result.nextState
    }
    return output
}

func runInference(_ checkpoint: URL, seed: UInt64, label: String,
                  checkpointOutputRoot: URL? = nil) throws {
    let start = Date()
    let (model, loaded) = try auditLoadModel(checkpoint, seed: seed)
    model.memoryV3.useAcceleratedMetalKernels = true
    let prompts = [
        ("english", "Context: Ari's cat is blue. Question: What color is Ari's cat? Answer:"),
        ("turkish", "Bağlam: Ari'nin kedisi mavidir. Soru: Ari'nin kedisi hangi renktir? Yanıt:"),
        ("ordinary", "The mountain river moves through the valley while the morning light returns.")
    ]
    var rows: [[String: Any]] = []
    for (category, prompt) in prompts {
        let tokens = [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init)
        let fullResult = model.forwardSequence(tokens: auditArray(tokens), isDocumentStart: true)
        let full = raw(fullResult.logits)
        let (incremental, stepState) = stepSequence(model, tokens: tokens)
        let prefixCount = max(1,tokens.count-7)
        let prefix = raw(model.forwardSequence(tokens: auditArray(Array(tokens.prefix(prefixCount))),
                                               isDocumentStart: true).logits)
        let crossLengthPrefixDifference = auditMax(prefix,Array(full.prefix(prefix.count)))
        var changedFuture = tokens
        for index in prefixCount..<changedFuture.count { changedFuture[index] = 90 }
        let alternateFull = raw(model.forwardSequence(tokens: auditArray(changedFuture), isDocumentStart: true).logits)
        let futureLeakage = auditMax(Array(alternateFull.prefix(prefix.count)),Array(full.prefix(prefix.count)))
        let generation = generate(model,tokens:tokens)
        rows.append(["category":category,"prompt":prompt,"tokens":tokens,
                     "fullLogits":full,"incrementalLogits":incremental,
                     "fullIncremental":metrics(full,incremental,vocab:model.vocabSize),
                     "futurePrefixMaxDifference":futureLeakage,
                     "crossLengthPrefixNumericalDifference":crossLengthPrefixDifference,
                     "finalStateMaxDifference":stateMetrics(fullResult.finalState,stepState),
                     "generatedBytes":generation,
                     "generatedUTF8":String(decoding:generation.compactMap { UInt8(exactly:$0) },as:UTF8.self)])
    }
    let counterfactuals = ["Context: Ari's cat is blue. Question: What color is Ari's cat? Answer:",
                           "Context: Ari's cat is gold. Question: What color is Ari's cat? Answer:"]
    let first = counterfactuals.map { prompt -> [Float] in
        let ids = [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init)
        let arr = model.forwardSequence(tokens:auditArray(ids),isDocumentStart:true).logits
        return Array(raw(arr).suffix(model.vocabSize))
    }
    var outputCheckpoint: [String: Any] = ["saved":false]
    if let root=checkpointOutputRoot {
        let target=root.appendingPathComponent("latest")
        guard !FileManager.default.fileExists(atPath:target.path) else { throw AuditError("refusing to overwrite inference audit checkpoint") }
        let sourceMeta=try JSONSerialization.jsonObject(with:Data(contentsOf:checkpoint.appendingPathComponent("metadata.json"))) as! [String:Any]
        let sha=model.saveCheckpointBundle(to:target,category:"integration_inference_audit",
            globalStep:loaded.step,learningRate:1e-4,
            cumulativeSupervisedBytes:loaded.cumulativeBytes,
            validationNLL:(sourceMeta["latestValidationNLL"] as? NSNumber)?.floatValue ?? 0,
            optimizerData:loaded.optimizerData,optimizerFormat:"2_fp32_metal_adamw")
        outputCheckpoint=["saved":true,"path":target.path,"weightsSHA256":sha,
                          "sameWeightsAsInput":sha==loaded.weightsSHA256]
    }
    let result: [String: Any] = ["label":label,"seed":seed,"checkpointWeightSHA256":loaded.weightsSHA256,
        "checkpointStep":loaded.step,"tf32Enabled":false,"metalAccelerated":true,
        "prompts":rows,"firstDistinguishingByte":
            ["byteIDs":[Int("b".utf8.first!),Int("g".utf8.first!)],
             "blueContextLogits":[first[0][98],first[0][103]],
             "goldContextLogits":[first[1][98],first[1][103]]],
        "seconds":Date().timeIntervalSince(start),"memory":auditMemory(),
        "outputCheckpoint":outputCheckpoint]
    try auditWrite(result,to:"inference_\(label)_seed\(seed).json")
    print("INFER \(label) \(seed) full-step max \(rows.compactMap { ($0["fullIncremental"] as? [String:Any])?["maxAbsolute"] as? Double }.max() ?? 0)")
}

func runStrictReset(_ checkpoint: URL, label: String) throws {
    let (model,loaded) = try auditLoadModel(checkpoint,seed:290501)
    let reset = Int32(ByteEncoder.resetTokenId)
    let a = Array("Context: Entity0's box is blue.".utf8).map(Int32.init)
    let c = Array("Context: Entity0's box is gold.".utf8).map(Int32.init)
    let b = Array("Context: Entity9's box is green.".utf8).map(Int32.init)
    let joined=[reset]+a+[reset]+b, alternate=[reset]+c+[reset]+b, independent=[reset]+b
    var modes:[[String:Any]]=[]
    for (name,accelerated) in [("nativeMetal",true),("sequentialReference",false)] {
        model.memoryV3.useAcceleratedMetalKernels=accelerated
        let long=raw(model.forwardSequence(tokens:auditArray(joined),isDocumentStart:true).logits)
        let same=raw(model.forwardSequence(tokens:auditArray(alternate),isDocumentStart:true).logits)
        let fresh=raw(model.forwardSequence(tokens:auditArray(independent),isDocumentStart:true).logits)
        let count=fresh.count
        let cross=auditMax(Array(long.suffix(count)),fresh)
        let sameLength=auditMax(Array(long.suffix(count)),Array(same.suffix(count)))
        let splitState=model.forwardSequence(tokens:auditArray([reset]+a),isDocumentStart:true).finalState
        let split=raw(model.forwardSequence(tokens:auditArray(independent),initialState:splitState,isDocumentStart:false).logits)
        modes.append(["mode":name,"crossLengthRawLogitMax":cross,
                      "sameLengthDifferentPriorMax":sameLength,"splitAfterPriorMax":auditMax(split,fresh),
                      "strictCrossLengthPass":cross<=0.0001])
    }
    model.memoryV3.useAcceleratedMetalKernels=true
    let (longSteps,longState)=stepSequence(model,tokens:joined)
    let (freshSteps,freshState)=stepSequence(model,tokens:independent)
    let stepDiff=auditMax(Array(longSteps.suffix(freshSteps.count)),freshSteps)
    let stateDiff=stateMetrics(longState,freshState)
    try auditWrite(["label":label,"checkpointStep":loaded.step,"modes":modes,
        "independentStepMax":stepDiff,"independentFinalStateDifferences":stateDiff,
        "strictThreshold":0.0001,"historicalRawFullStepThreshold":0.02,
        "strictCrossLengthPass":modes.allSatisfy{$0["strictCrossLengthPass"] as? Bool == true},
        "strictIndependentResetPass":stepDiff<=0.0001 && stateDiff.values.allSatisfy{$0<=0.0001}],
        to:"reset_\(label).json")
    print("RESET \(label) cross \(modes.map{$0["crossLengthRawLogitMax"]!})")
}
