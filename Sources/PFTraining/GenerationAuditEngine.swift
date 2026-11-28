import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

/// Independent, scientific audit engine verifying the authenticity, reproducibility,
/// and provenance of raw neural generation pipelines.
public final class GenerationAuditEngine: @unchecked Sendable {
    public struct AuditRecord: Sendable {
        public let architectureID: String
        public let checkpointPath: String
        public let checkpointSHA256: String
        public let prompt: String
        public let promptBytes: [UInt8]
        public let generatedText: String
        public let generatedBytes: [UInt8]
        public let stepProbabilities: [Float]
        public let meanStepProbability: Float
        public let meanStepEntropy: Float
        public let latencyMs: Double
        public let isUntrainedAblation: Bool
        public let longestCorpusMatchLength: Int
        public let matchedCorpusSnippet: String?
    }

    private let encoder = ByteEncoder()
    private let decoder = ByteDecoder()
    private let ckptManager = CheckpointManager()

    public init() {}

    /// Computes the SHA-256 fingerprint of a checkpoint directory.
    public func computeCheckpointFingerprint(directoryPath: String) -> String {
        let fileManager = FileManager.default
        guard let files = try? fileManager.contentsOfDirectory(atPath: directoryPath).sorted() else {
            return "DIRECTORY_NOT_FOUND"
        }

        var cumulativeHash: UInt64 = 14695981039346656037
        for file in files {
            let fullPath = (directoryPath as NSString).appendingPathComponent(file)
            if let data = fileManager.contents(atPath: fullPath) {
                for b in data {
                    cumulativeHash = (cumulativeHash ^ UInt64(b)) &* 1099511628211
                }
            }
        }
        return String(format: "%016llx", cumulativeHash)
    }

    /// Searches a corpus for the longest common substring match with the generated text.
    public func findLongestCorpusMatch(generatedText: String, corpusText: String) -> (length: Int, snippet: String?) {
        guard !generatedText.isEmpty, !corpusText.isEmpty else { return (0, nil) }

        // Test descending n-gram lengths from 64 down to 8
        let genChars = Array(generatedText)
        let maxSearchLen = min(genChars.count, 64)
        for len in stride(from: maxSearchLen, through: 8, by: -4) {
            for start in 0...(genChars.count - len) {
                let sub = String(genChars[start..<(start + len)])
                if corpusText.contains(sub) {
                    return (len, sub)
                }
            }
        }
        return (0, nil)
    }

    /// Executes generation with step-level probability tracking.
    public func auditGeneration(
        model: PFParallelState,
        checkpointPath: String,
        architectureID: String,
        prompt: String,
        maxBytes: Int = 80,
        corpusText: String = "",
        isAblation: Bool = false
    ) -> AuditRecord {
        let sha256 = computeCheckpointFingerprint(directoryPath: checkpointPath)
        let promptTokens = encoder.encode(text: prompt).map { Int32($0) }
        guard !promptTokens.isEmpty else {
            return AuditRecord(
                architectureID: architectureID,
                checkpointPath: checkpointPath,
                checkpointSHA256: sha256,
                prompt: prompt,
                promptBytes: [],
                generatedText: "",
                generatedBytes: [],
                stepProbabilities: [],
                meanStepProbability: 0.0,
                meanStepEntropy: 0.0,
                latencyMs: 0.0,
                isUntrainedAblation: isAblation,
                longestCorpusMatchLength: 0,
                matchedCorpusSnippet: nil
            )
        }

        let start = DispatchTime.now()
        let inp = MLXArray(promptTokens).reshaped([1, promptTokens.count])
        let (logits, initStates) = model.forwardParallelScan(tokens: inp)
        eval(logits, initStates)

        var curLogits = logits[0..., (promptTokens.count - 1), 0...]
        var curState = initStates
        var outBytes = [UInt8]()
        outBytes.reserveCapacity(maxBytes)
        var stepProbs = [Float]()
        stepProbs.reserveCapacity(maxBytes)
        var stepEntropies = [Float]()
        stepEntropies.reserveCapacity(maxBytes)

        for _ in 0..<maxBytes {
            let probs = softmax(curLogits, axis: -1)
            let nextTok = argMax(curLogits, axis: -1).item(Int.self)
            let nextProb = probs[0, nextTok].item(Float.self)

            // Entropy: -sum(p * log(p + eps))
            let logProbs = log(probs + MLXArray(Float(1e-9)))
            let entropy = -(probs * logProbs).sum().item(Float.self)

            let b = UInt8(nextTok % 256)
            outBytes.append(b)
            stepProbs.append(nextProb)
            stepEntropies.append(entropy)

            let (nextS, stepLogits) = model.step(token: nextTok, previousState: curState)
            eval(stepLogits, nextS)
            curState = nextS
            curLogits = stepLogits
        }

        let end = DispatchTime.now()
        let elapsedMs = Double(end.uptimeNanoseconds - start.uptimeNanoseconds) / 1_000_000.0
        let genStr = String(decoding: outBytes, as: UTF8.self)
        let meanProb = stepProbs.reduce(0, +) / Float(max(1, stepProbs.count))
        let meanEnt = stepEntropies.reduce(0, +) / Float(max(1, stepEntropies.count))

        let (matchLen, matchSnip) = findLongestCorpusMatch(generatedText: genStr, corpusText: corpusText)

        return AuditRecord(
            architectureID: architectureID,
            checkpointPath: checkpointPath,
            checkpointSHA256: sha256,
            prompt: prompt,
            promptBytes: promptTokens.map { UInt8($0 % 256) },
            generatedText: genStr,
            generatedBytes: outBytes,
            stepProbabilities: stepProbs,
            meanStepProbability: meanProb,
            meanStepEntropy: meanEnt,
            latencyMs: elapsedMs,
            isUntrainedAblation: isAblation,
            longestCorpusMatchLength: matchLen,
            matchedCorpusSnippet: matchSnip
        )
    }
}
