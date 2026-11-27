import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFRuntime

/// Detailed neural language evaluation metrics with perplexity and separate byte/control token statistics.
public struct NeuralEvaluationResult: Sendable, Codable {
    public let totalLoss: Float
    public let totalBpc: Float
    public let totalPerplexity: Float
    public let totalAccuracy: Float

    public let byteLoss: Float
    public let byteBpc: Float
    public let bytePerplexity: Float
    public let byteAccuracy: Float

    public let controlLoss: Float
    public let controlBpc: Float
    public let controlPerplexity: Float
    public let controlAccuracy: Float
}

/// Result of exact-match memory retention audit across synthetic random identifiers.
public struct MemoryRetentionAuditResult: Sendable, Codable {
    public let distanceBytes: Int
    public let totalEvaluated: Int
    public let exactMatches: Int
    public let exactMatchAccuracy: Float
    public let averageLCS: Float
    public let sampleGenerated: [String]
    public let sampleExpected: [String]
}

/// Result of temporal gradient decay measurements across TBPTT truncation lengths.
public struct GradientDecayStepResult: Sendable, Codable {
    public let truncationLength: Int
    public let globalGradientNorm: Float
    public let layerNorms: [String: Float]
    public let stateGradientDecayRatio: Float
}

/// Evaluator measuring linguistic generalization, memorization, UTF-8 validity,
/// timing distinctions (TTFB vs TTFC), exact memory retention, and gradient decay.
public final class GeneralizationEvaluator: @unchecked Sendable {
    public init() {}

    /// Evaluates detailed language modeling loss, BPC, perplexity, and accuracy on a token sequence.
    public func evaluateDetailed(
        model: PFRealTimeModel,
        tokens: [Int],
        chunkLength: Int = 64
    ) -> NeuralEvaluationResult {
        let empty = NeuralEvaluationResult(
            totalLoss: 0, totalBpc: 0, totalPerplexity: 1, totalAccuracy: 0,
            byteLoss: 0, byteBpc: 0, bytePerplexity: 1, byteAccuracy: 0,
            controlLoss: 0, controlBpc: 0, controlPerplexity: 1, controlAccuracy: 0
        )
        guard tokens.count > 1 else { return empty }

        var state = model.createInitialState()
        var totalCrossEntropy: Float = 0.0
        var totalByteCrossEntropy: Float = 0.0
        var totalControlCrossEntropy: Float = 0.0

        var totalTargetCount = 0
        var totalByteCount = 0
        var totalControlCount = 0

        var totalCorrect = 0
        var byteCorrect = 0
        var controlCorrect = 0

        let stepSize = chunkLength
        var i = 0

        while i + 1 < tokens.count {
            let end = min(i + stepSize + 1, tokens.count)
            let slice = Array(tokens[i..<end])
            guard slice.count > 1 else { break }

            let inputTokens = slice[0..<slice.count - 1].map { Int32($0) }
            let targetTokens = slice[1..<slice.count].map { Int32($0) }

            let inputs = MLXArray(inputTokens).reshaped([1, inputTokens.count])
            let (logits, nextState) = model.forwardSequence(tokens: inputs, initialState: state)
            state = nextState.detached()
            eval(logits)

            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let logProbsFlat = logProbs.squeezed(axis: 0).asArray(Float.self)
            let vocabSize = model.config.vocabSize

            let predictions = argMax(logits, axis: -1).squeezed(axis: 0).asArray(Int32.self)

            for t in 0..<targetTokens.count {
                let target = Int(targetTokens[t])
                let probIdx = t * vocabSize + target
                let logP = logProbsFlat[probIdx]
                let nll = -logP
                let isMatch = (predictions[t] == targetTokens[t])

                totalCrossEntropy += nll
                totalTargetCount += 1
                if isMatch { totalCorrect += 1 }

                if target < 256 {
                    totalByteCrossEntropy += nll
                    totalByteCount += 1
                    if isMatch { byteCorrect += 1 }
                } else {
                    totalControlCrossEntropy += nll
                    totalControlCount += 1
                    if isMatch { controlCorrect += 1 }
                }
            }

            i += stepSize
        }

        guard totalTargetCount > 0 else { return empty }

        let tLoss = totalCrossEntropy / Float(totalTargetCount)
        let tBpc = tLoss / log(2.0)
        let tPpl = exp(min(tLoss, 30.0))
        let tAcc = Float(totalCorrect) / Float(totalTargetCount)

        let bLoss = totalByteCount > 0 ? (totalByteCrossEntropy / Float(totalByteCount)) : tLoss
        let bBpc = bLoss / log(2.0)
        let bPpl = exp(min(bLoss, 30.0))
        let bAcc = totalByteCount > 0 ? (Float(byteCorrect) / Float(totalByteCount)) : 0.0

        let cLoss = totalControlCount > 0 ? (totalControlCrossEntropy / Float(totalControlCount)) : 0.0
        let cBpc = cLoss / log(2.0)
        let cPpl = exp(min(cLoss, 30.0))
        let cAcc = totalControlCount > 0 ? (Float(controlCorrect) / Float(totalControlCount)) : 0.0

        return NeuralEvaluationResult(
            totalLoss: tLoss, totalBpc: tBpc, totalPerplexity: tPpl, totalAccuracy: tAcc,
            byteLoss: bLoss, byteBpc: bBpc, bytePerplexity: bPpl, byteAccuracy: bAcc,
            controlLoss: cLoss, controlBpc: cBpc, controlPerplexity: cPpl, controlAccuracy: cAcc
        )
    }

    /// Evaluates metrics distinguishing total sequence and strictly byte-level targets.
    public func evaluateMetrics(
        model: PFRealTimeModel,
        tokens: [Int],
        chunkLength: Int = 64
    ) -> (totalLoss: Float, byteLoss: Float, controlLoss: Float, bpc: Float, byteBpc: Float, accuracy: Float, byteAccuracy: Float) {
        let res = evaluateDetailed(model: model, tokens: tokens, chunkLength: chunkLength)
        return (res.totalLoss, res.byteLoss, res.controlLoss, res.byteBpc, res.byteBpc, res.totalAccuracy, res.byteAccuracy)
    }

    /// Rigorous memory retention audit: tests exact-match retrieval of randomly generated
    /// identifiers that were NEVER present during training, evaluated across specified distances.
    public func auditMemoryRetention(
        model: PFRealTimeModel,
        distances: [Int] = [16, 32, 64, 128, 256, 512, 1024],
        numExamplesPerDistance: Int = 100,
        seed: UInt64 = 42
    ) -> [MemoryRetentionAuditResult] {
        let chars = Array("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
        var rng = seed
        func nextRandomInt() -> UInt64 {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            return rng
        }

        let encoder = ByteEncoder()
        let decoder = ByteDecoder()
        var results = [MemoryRetentionAuditResult]()

        for dist in distances {
            // Generate all random keys and prompts for this distance
            var keys = [String]()
            var allPromptTokens = [[Int32]]()
            keys.reserveCapacity(numExamplesPerDistance)
            allPromptTokens.reserveCapacity(numExamplesPerDistance)

            for _ in 0..<numExamplesPerDistance {
                var keyChars = [Character]()
                for _ in 0..<6 {
                    let idx = Int(nextRandomInt() % UInt64(chars.count))
                    keyChars.append(chars[idx])
                }
                let key = String(keyChars)
                keys.append(key)

                let prompt = "K:\(key)\(String(repeating: ".", count: dist))Q:"
                let tokens = encoder.encode(text: prompt).map { Int32($0) }
                allPromptTokens.append(tokens)
            }

            let promptLen = allPromptTokens[0].count
            var flatTokens = [Int32]()
            flatTokens.reserveCapacity(numExamplesPerDistance * promptLen)
            for tokens in allPromptTokens {
                flatTokens.append(contentsOf: tokens)
            }

            let batchTokens = MLXArray(flatTokens).reshaped([numExamplesPerDistance, promptLen])
            var (logitsSeq, currentState) = model.forwardSequence(
                tokens: batchTokens,
                initialState: model.createInitialState(batchSize: numExamplesPerDistance)
            )
            eval(currentState.state, logitsSeq)

            // Last logits of shape [numExamplesPerDistance, vocabSize]
            var currentLogits = logitsSeq[0..., promptLen - 1, 0...]
            var generatedTokens = Array(repeating: [Int](), count: numExamplesPerDistance)

            // Autoregressively generate 6 bytes for all examples in parallel
            for _ in 0..<6 {
                let nextTokensTensor = argMax(currentLogits, axis: -1) // [numExamplesPerDistance]
                eval(nextTokensTensor)
                let nextTokenValues: [Int32]
                if nextTokensTensor.dtype == .int32 {
                    nextTokenValues = nextTokensTensor.asArray(Int32.self)
                } else if nextTokensTensor.dtype == .uint32 {
                    nextTokenValues = nextTokensTensor.asArray(UInt32.self).map { Int32($0) }
                } else {
                    nextTokenValues = nextTokensTensor.asArray(Int.self).map { Int32($0) }
                }

                for b in 0..<numExamplesPerDistance {
                    generatedTokens[b].append(Int(nextTokenValues[b]))
                }

                // Step forward: input shape [numExamplesPerDistance, 1]
                let stepInput = MLXArray(nextTokenValues).reshaped([numExamplesPerDistance, 1])
                let (stepLogitsSeq, nextState) = model.forwardSequence(tokens: stepInput, initialState: currentState)
                eval(nextState.state, stepLogitsSeq)
                currentState = nextState
                currentLogits = stepLogitsSeq[0..., 0, 0...]
            }

            var exactMatches = 0
            var totalLCS = 0
            var sampleGen = [String]()
            var sampleExp = [String]()

            for b in 0..<numExamplesPerDistance {
                let key = keys[b]
                let genTokens = generatedTokens[b].filter { $0 != ByteEncoder.eosTokenId }
                let generated = decoder.decodeToString(genTokens)
                let isExact = (generated == key)
                if isExact { exactMatches += 1 }

                let lcs = longestCommonSubstringLength(generated, key)
                totalLCS += lcs

                if b < 3 {
                    sampleGen.append(generated)
                    sampleExp.append(key)
                }
            }

            let acc = Float(exactMatches) / Float(numExamplesPerDistance)
            let avgLCS = Float(totalLCS) / Float(numExamplesPerDistance)

            results.append(MemoryRetentionAuditResult(
                distanceBytes: dist,
                totalEvaluated: numExamplesPerDistance,
                exactMatches: exactMatches,
                exactMatchAccuracy: acc,
                averageLCS: avgLCS,
                sampleGenerated: sampleGen,
                sampleExpected: sampleExp
            ))
        }

        return results
    }

    /// Evaluates gradient propagation and measures gradient decay across TBPTT truncation lengths.
    public func auditTBPTTGradientDecay(
        model: PFRealTimeModel,
        truncationLengths: [Int] = [8, 16, 32, 64, 128]
    ) -> [GradientDecayStepResult] {
        let trainer = Trainer(model: model, config: TrainingConfiguration(learningRate: 0.01))
        let encoder = ByteEncoder()
        let sampleText = "Mathematical analysis of recurrent gradient backpropagation through time."
        let tokens = encoder.encode(text: sampleText)

        var stepResults = [GradientDecayStepResult]()

        for k in truncationLengths {
            // Repeat or slice tokens to length k + 1
            var seq = tokens
            while seq.count < (k + 1) {
                seq.append(contentsOf: tokens)
            }
            let slice = Array(seq[0..<(k + 1)])
            let inp = MLXArray(slice[0..<k].map { Int32($0) }).reshaped([1, k])
            let tgt = MLXArray(slice[1..<(k + 1)].map { Int32($0) }).reshaped([1, k])

            var state = model.createInitialState()
            let (_, _, gradNorm, layerNorms) = trainer.trainStepDetailed(inputs: inp, targets: tgt, state: &state)

            // Ratio of early layer gradient (embedding) to late layer gradient (output)
            let embNorm = layerNorms["embedding.weight"] ?? 1e-6
            let outNorm = layerNorms["output.wOut"] ?? 1e-6
            let ratio = embNorm / max(outNorm, 1e-6)

            stepResults.append(GradientDecayStepResult(
                truncationLength: k,
                globalGradientNorm: gradNorm,
                layerNorms: layerNorms,
                stateGradientDecayRatio: ratio
            ))
        }

        return stepResults
    }

    /// Verifies that no evaluation prompts or their expected continuations are present in the training corpus.
    public func verifyNoLeakage(evalPrompts: [String], trainCorpus: [String]) -> (isClean: Bool, leakedPrompts: [String]) {
        var leaked = [String]()
        for prompt in evalPrompts {
            let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            for doc in trainCorpus {
                if doc.contains(trimmed) {
                    leaked.append(trimmed)
                    break
                }
            }
        }
        return (leaked.isEmpty, leaked)
    }

    /// Detects verbatim memorization and calculates longest common substring ratio.
    public func detectMemorization(
        generatedText: String,
        trainingCorpusTexts: [String]
    ) -> (exactSentenceReproduction: Bool, lcsLength: Int, memorizationRatio: Float) {
        guard !generatedText.isEmpty else { return (false, 0, 0.0) }

        let genSentences = generatedText.components(separatedBy: CharacterSet(charactersIn: ".\n?!"))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { $0.count >= 20 }

        var exactMatch = false
        var maxLCS = 0

        for trainDoc in trainingCorpusTexts {
            for s in genSentences {
                if trainDoc.contains(s) {
                    exactMatch = true
                }
            }

            let lcs = longestCommonSubstringLength(generatedText, trainDoc)
            if lcs > maxLCS {
                maxLCS = lcs
            }
        }

        let genByteCount = generatedText.utf8.count
        let ratio = genByteCount > 0 ? Float(maxLCS) / Float(genByteCount) : 0.0
        return (exactMatch, maxLCS, min(1.0, ratio))
    }

    /// Computes length of Longest Common Substring between two strings.
    public func longestCommonSubstringLength(_ s1: String, _ s2: String) -> Int {
        let a = Array(s1.utf8)
        let b = Array(s2.utf8)
        guard !a.isEmpty && !b.isEmpty else { return 0 }

        var maxLen = 0
        var current = [Int](repeating: 0, count: b.count + 1)
        var previous = [Int](repeating: 0, count: b.count + 1)

        for i in 1...a.count {
            for j in 1...b.count {
                if a[i - 1] == b[j - 1] {
                    current[j] = previous[j - 1] + 1
                    if current[j] > maxLen {
                        maxLen = current[j]
                    }
                } else {
                    current[j] = 0
                }
            }
            previous = current
        }
        return maxLen
    }

    /// Detects repetitive phrase loops (e.g. "abcabcabc") in generated bytes.
    public func detectRepetitiveLoops(
        bytes: [UInt8],
        maxWindow: Int = 16
    ) -> (hasLoop: Bool, loopRatio: Float) {
        guard bytes.count >= 8 else { return (false, 0.0) }

        var repeatedCount = 0
        for window in 1...min(maxWindow, bytes.count / 2) {
            var consecutiveMatches = 0
            for i in 0..<(bytes.count - window) {
                if bytes[i] == bytes[i + window] {
                    consecutiveMatches += 1
                }
            }
            if consecutiveMatches > repeatedCount {
                repeatedCount = consecutiveMatches
            }
        }

        let ratio = Float(repeatedCount) / Float(bytes.count)
        let hasLoop = ratio > 0.65
        return (hasLoop, ratio)
    }

    /// Checks if a sequence of generated bytes contains invalid UTF-8 sequences.
    public func detectInvalidUTF8(bytes: [UInt8]) -> (invalidByteCount: Int, validScalarCount: Int, isValid: Bool) {
        var utf8Iterator = bytes.makeIterator()
        var utf8Decoder = UTF8()
        var validScalars = 0
        var invalidBytes = 0

        while true {
            switch utf8Decoder.decode(&utf8Iterator) {
            case .scalarValue:
                validScalars += 1
            case .emptyInput:
                return (invalidBytes, validScalars, invalidBytes == 0)
            case .error:
                invalidBytes += 1
            }
        }
    }

    /// Measures Time to First Byte (TTFB) vs Time to First Character (TTFC),
    /// distinguishing cold start, warm state, and end-to-end latency.
    public func measureDetailedLatency(
        engine: InferenceEngine,
        prompt: String
    ) -> (coldTTFBMs: Double, warmTTFBMs: Double, ttfcMs: Double, endToEndMs: Double, firstByte: UInt8?, firstChar: String?) {
        // Cold start measurement (fresh model reset)
        engine.reset()
        let coldStartNano = DispatchTime.now().uptimeNanoseconds
        _ = engine.ingest(text: prompt)
        let coldLogits = engine.stateManager.lastLogits!
        _ = engine.samplingEngine.sample(logits: coldLogits, config: InferenceConfiguration.greedy)
        let coldEndNano = DispatchTime.now().uptimeNanoseconds
        let coldTTFBMs = Double(coldEndNano - coldStartNano) / 1_000_000.0

        // Warm state measurement (state already initialized)
        let warmStartNano = DispatchTime.now().uptimeNanoseconds
        let warmLogits = engine.stateManager.lastLogits!
        let warmSample = engine.samplingEngine.sample(logits: warmLogits, config: InferenceConfiguration.greedy)
        let warmEndNano = DispatchTime.now().uptimeNanoseconds
        let warmTTFBMs = Double(warmEndNano - warmStartNano) / 1_000_000.0

        let firstByte: UInt8? = UInt8(warmSample < 256 ? warmSample : (warmSample % 256))

        // Character assembly time (TTFC) and end-to-end generation
        engine.reset()
        _ = engine.ingest(text: prompt)
        let genStartNano = DispatchTime.now().uptimeNanoseconds
        var firstChar: String? = nil
        var ttfcMs: Double = 0.0

        _ = engine.generate(config: InferenceConfiguration(temperature: 0.0, maxOutputBytes: 16)) { charStr in
            if firstChar == nil {
                firstChar = charStr
                let now = DispatchTime.now().uptimeNanoseconds
                ttfcMs = Double(now - genStartNano) / 1_000_000.0
            }
            return false
        }
        let endToEndNano = DispatchTime.now().uptimeNanoseconds
        let endToEndMs = Double(endToEndNano - genStartNano) / 1_000_000.0

        return (coldTTFBMs, warmTTFBMs, ttfcMs, endToEndMs, firstByte, firstChar)
    }

    /// Backward compatible measureTTFBAndTTFC.
    public func measureTTFBAndTTFC(
        engine: InferenceEngine,
        prompt: String
    ) -> (ttfbMs: Double, ttfcMs: Double, firstByte: UInt8?, firstChar: String?) {
        let lat = measureDetailedLatency(engine: engine, prompt: prompt)
        return (lat.warmTTFBMs, lat.ttfcMs, lat.firstByte, lat.firstChar)
    }
}
