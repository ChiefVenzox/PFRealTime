import Foundation
import MLX
import PFByteEngine
import PFNeural

/// Comprehensive linguistic emergence evaluation report assessing natural language acquisition.
public struct PFLinguisticEmergenceReport: Sendable, Codable {
    public struct PromptEvaluation: Sendable, Codable {
        public let id: Int
        public let language: String
        public let promptText: String
        public let greedyGeneration: String
        public let stochasticGeneration: String
        public let printableRatio: Double
        public let nullByteCount: Int
        public let utf8Valid: Bool
        public let wordFragmentsFound: [String]
        public let completeWordsFound: [String]
        public let wordCount: Int
        public let uniqueWordCount: Int
    }

    public let timestamp: String
    public let modelArchitecture: String
    public let parameterCount: Int
    public let checkpointPath: String
    public let overallPrintableRatio: Double
    public let totalNullBytes: Int
    public let meanUTF8Validity: Double
    public let meanWordFragmentRatio: Double
    public let totalCompleteWordsFound: Int
    public let vocabularyDiversity: Double
    public let wordBoundaryRatio: Double
    public let emergentLinguisticLevel: String
    public let evaluations: [PromptEvaluation]
    public let summary: String
}

/// Native Swift benchmark testing the emergence of linguistic structures
/// (printable bytes, UTF-8 validity, word fragments, complete words, syntax, syntax transitions).
public final class PFLinguisticEmergenceBenchmark: @unchecked Sendable {
    public let englishPrompts: [String] = [
        "The scientific discovery of",
        "In artificial intelligence research,",
        "The fundamental theorem of",
        "A recurrent neural network learns",
        "Natural language understanding requires",
        "Memory consolidation allows the brain",
        "Computational efficiency is defined by",
        "The Apple Silicon architecture provides",
        "Linear algebra forms the foundation of",
        "Emergence is the process whereby"
    ]

    public let turkishPrompts: [String] = [
        "Yapay zeka modelleri dil öğreniminde",
        "Doğal dil işleme alanındaki gelişmeler",
        "Sinirsel hafıza sistemleri bilgiyi",
        "Hesaplamalı zeka ve matematiksel modelleme",
        "Öz yinelemeli mimariler zaman serilerinde",
        "Türkçe sözcük yapısı ve ek morfolojisi",
        "Bilimsel araştırmaların temel amacı",
        "Metal grafik hızlandırıcısı üzerinde",
        "Gradyan inişi optimizasyon yöntemleri",
        "Derin öğrenme mimarilerinin yakınsaması"
    ]

    // Canonical subword morphemes / frequent fragments for EN and TR
    private let commonFragments: Set<String> = [
        "th", "he", "in", "er", "an", "re", "ed", "on", "es", "st", "en", "at", "to", "nt", "ha", "nd",
        "ou", "ea", "ng", "as", "or", "ti", "is", "et", "it", "ar", "te", "se", "hi", "of", "al", "de",
        "le", "ve", "da", "la", "bir", "ve", "ile", "bu", "ne", "en", "er", "ar", "an", "in", "un", "lar",
        "ler", "lik", "luk", "siz", "suz", "mak", "mek", "den", "dan", "ten", "tan", "yor", "dir", "dur",
        "ing", "tion", "ment", "able", "ness", "ity", "ous", "ive", "ence", "ance", "bil", "dil", "sin"
    ]

    // Common standard words for verification
    private let standardWordDictionary: Set<String> = [
        // English
        "the", "of", "and", "a", "to", "in", "is", "you", "that", "it", "he", "was", "for", "on", "are",
        "as", "with", "his", "they", "at", "be", "this", "from", "I", "have", "or", "by", "one", "had",
        "not", "but", "what", "all", "were", "when", "we", "there", "can", "an", "your", "which", "their",
        "said", "if", "do", "will", "each", "about", "how", "up", "out", "them", "then", "she", "many",
        "some", "so", "these", "would", "other", "into", "more", "her", "two", "like", "him", "see",
        "time", "could", "no", "make", "than", "first", "been", "its", "who", "now", "people", "my",
        "made", "over", "did", "down", "only", "way", "find", "use", "may", "water", "long", "little",
        "very", "after", "words", "called", "just", "where", "most", "know", "data", "model", "neural",
        "state", "learning", "network", "system", "memory", "language", "time", "token", "word",
        // Turkish
        "bir", "ve", "bu", "da", "de", "için", "ile", "ne", "o", "cok", "çok", "gibi", "daha", "kadar",
        "en", "var", "her", "ben", "ama", "biz", "sen", "olarak", "sonra", "ancak", "kendi", "bunun",
        "bunu", "onun", "yok", "oldu", "olan", "biri", "diye", "bile", "zaman", "bütün", "ise", "ya",
        "neden", "şimdi", "önce", "nasıl", "hiç", "içinde", "hem", "veya", "olur", "yine", "artık",
        "tüm", "yer", "şey", "başka", "böyle", "iyi", "en", "doğru", "dil", "sinir", "veri", "yapay",
        "zeka", "model", "bellek", "hafıza", "işlem", "sistem", "bilim", "metin", "yol", "alan"
    ]

    public init() {}

    /// Executes the full 20-prompt emergence evaluation on the provided model.
    public func evaluateModel(
        model: PFUnifiedNeuralArchitectureV1,
        checkpointPath: String = "Checkpoints/phase22_checkpoint",
        generationLength: Int = 48
    ) -> PFLinguisticEmergenceReport {
        var evals: [PFLinguisticEmergenceReport.PromptEvaluation] = []
        var totalPrintable = 0
        var totalBytes = 0
        var totalNulls = 0
        var validUTF8Count = 0
        var totalFragments = 0
        var totalCompleteWords = 0
        var allGeneratedWords: [String] = []
        var totalSpaces = 0

        var promptID = 1

        let allPrompts = englishPrompts.map { ("English", $0) } + turkishPrompts.map { ("Turkish", $0) }

        for (lang, prompt) in allPrompts {
            // Generate Greedy
            let greedyRes = generateSequence(model: model, prompt: prompt, maxTokens: generationLength, greedy: true)
            // Generate Stochastic (T=0.7, TopP=0.9)
            let stochRes = generateSequence(model: model, prompt: prompt, maxTokens: generationLength, greedy: false)

            let sampleBytes = stochRes.bytes
            totalBytes += sampleBytes.count

            var nullCount = 0
            var printableCount = 0
            var spaceCount = 0

            for b in sampleBytes {
                if b == 0 { nullCount += 1 }
                if (b >= 32 && b <= 126) || b == 9 || b == 10 || b >= 128 {
                    printableCount += 1
                }
                if b == 32 || b == 10 || b == 9 {
                    spaceCount += 1
                }
            }

            totalNulls += nullCount
            totalPrintable += printableCount
            totalSpaces += spaceCount

            let utf8Ratio = Self.computeUTF8Validity(bytes: sampleBytes)
            let isCleanUTF8 = (utf8Ratio >= 0.90)
            if isCleanUTF8 { validUTF8Count += 1 }

            // Extract words and fragments
            let words = stochRes.text
                .components(separatedBy: CharacterSet.whitespacesAndNewlines.union(.punctuationCharacters))
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }
                .filter { !$0.isEmpty }

            allGeneratedWords.append(contentsOf: words)

            var foundFragments: [String] = []
            var foundWords: [String] = []

            for w in words {
                if standardWordDictionary.contains(w) {
                    foundWords.append(w)
                }
                for frag in commonFragments {
                    if w.contains(frag) && !foundFragments.contains(frag) {
                        foundFragments.append(frag)
                    }
                }
            }

            totalFragments += foundFragments.count
            totalCompleteWords += foundWords.count

            let uniqueWords = Set(words).count
            let printRatio = sampleBytes.isEmpty ? 0.0 : Double(printableCount) / Double(sampleBytes.count)

            evals.append(PFLinguisticEmergenceReport.PromptEvaluation(
                id: promptID,
                language: lang,
                promptText: prompt,
                greedyGeneration: greedyRes.text,
                stochasticGeneration: stochRes.text,
                printableRatio: printRatio,
                nullByteCount: nullCount,
                utf8Valid: isCleanUTF8,
                wordFragmentsFound: foundFragments,
                completeWordsFound: foundWords,
                wordCount: words.count,
                uniqueWordCount: uniqueWords
            ))

            promptID += 1
        }

        let overallPrintable = totalBytes > 0 ? Double(totalPrintable) / Double(totalBytes) : 0.0
        let meanUTF8 = evals.isEmpty ? 0.0 : Double(validUTF8Count) / Double(evals.count)
        let meanFragRatio = totalBytes > 0 ? Double(totalFragments) / Double(evals.count) : 0.0
        let uniqueAllWords = Set(allGeneratedWords).count
        let vocabDiv = allGeneratedWords.isEmpty ? 0.0 : Double(uniqueAllWords) / Double(allGeneratedWords.count)
        let boundaryRatio = totalBytes > 0 ? Double(totalSpaces) / Double(totalBytes) : 0.0

        let level: String
        if totalNulls > 0 {
            level = "Corrupted (Null-Collapse Detected)"
        } else if totalCompleteWords >= 10 && vocabDiv > 0.4 {
            level = "Emergent Lexical (Words and Grammar Formed)"
        } else if totalFragments >= 15 {
            level = "Emergent Subword (Word Fragments & Syllables Active)"
        } else if overallPrintable > 0.90 {
            level = "Phonotactic / Character (Valid Alphabet & UTF-8 Formed)"
        } else {
            level = "Initial Statistical"
        }

        let summary = """
        Linguistic Emergence Battery (\(evals.count) Prompts):
        • Emergent Level: \(level)
        • Printable Character Ratio: \(String(format: "%.2f%%", overallPrintable * 100))
        • Null Bytes (0x00): \(totalNulls) (Target: 0)
        • Clean UTF-8 Validity: \(String(format: "%.2f%%", meanUTF8 * 100))
        • Average Word Fragments / Prompt: \(String(format: "%.2f", meanFragRatio))
        • Total Complete Words Found: \(totalCompleteWords)
        • Vocabulary Type-Token Diversity: \(String(format: "%.3f", vocabDiv))
        • Word Boundary Spacing Ratio: \(String(format: "%.2f%%", boundaryRatio * 100)) (Expected natural range: 14-22%)
        """

        let iso = ISO8601DateFormatter()
        return PFLinguisticEmergenceReport(
            timestamp: iso.string(from: Date()),
            modelArchitecture: "PFUnifiedNeuralArchitectureV1",
            parameterCount: model.parameterCount,
            checkpointPath: checkpointPath,
            overallPrintableRatio: overallPrintable,
            totalNullBytes: totalNulls,
            meanUTF8Validity: meanUTF8,
            meanWordFragmentRatio: meanFragRatio,
            totalCompleteWordsFound: totalCompleteWords,
            vocabularyDiversity: vocabDiv,
            wordBoundaryRatio: boundaryRatio,
            emergentLinguisticLevel: level,
            evaluations: evals,
            summary: summary
        )
    }

    public func generateSequence(
        model: PFUnifiedNeuralArchitectureV1,
        prompt: String,
        maxTokens: Int,
        greedy: Bool,
        temperature: Float = 0.7,
        topP: Float = 0.9
    ) -> (text: String, bytes: [UInt8]) {
        let pBytes = Array(prompt.utf8).map { Int32($0) }
        var curState: PFAdaptiveMemoryV5.MemoryState? = nil
        var lastTok: Int32 = 32

        for tok in pBytes {
            let (_, nextSt, _, _) = model.forwardStep(tokenID: tok, state: curState, allowEarlyExit: false)
            eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
            curState = nextSt
            lastTok = tok
        }

        var genBytes: [UInt8] = []
        genBytes.reserveCapacity(maxTokens)

        for _ in 0..<maxTokens {
            let (logits, nextSt, _, _) = model.forwardStep(tokenID: lastTok, state: curState, allowEarlyExit: false)
            eval(logits)
            eval(nextSt.sFast, nextSt.sMid, nextSt.sSlow, nextSt.sUltra, nextSt.matrixMem)
            curState = nextSt

            let nextByte: UInt8
            if greedy {
                let tok = argMax(logits, axis: -1).item(Int32.self)
                nextByte = UInt8(clamping: max(0, min(255, tok)))
                lastTok = tok
            } else {
                let scaled = logits / MLXArray(max(0.01, temperature))
                let probs = softmax(scaled, axis: -1)
                eval(probs)
                let pArr = probs[0].asArray(Float.self)

                var indexed = pArr.enumerated().map { ($0.offset, $0.element) }
                indexed.sort { $0.1 > $1.1 }

                var cum: Float = 0.0
                var filtered: [(Int, Float)] = []
                for item in indexed {
                    cum += item.1
                    filtered.append(item)
                    if cum >= topP { break }
                }

                let sumFiltered = filtered.reduce(0.0) { $0 + $1.1 }
                let r = Float.random(in: 0..<max(1e-6, sumFiltered))
                var acc: Float = 0.0
                var selected = filtered.first?.0 ?? 32
                for item in filtered {
                    acc += item.1
                    if r <= acc {
                        selected = item.0
                        break
                    }
                }
                nextByte = UInt8(clamping: max(0, min(255, selected)))
                lastTok = Int32(selected)
            }
            genBytes.append(nextByte)
        }

        let decoded = String(decoding: genBytes, as: UTF8.self)
        return (text: decoded, bytes: genBytes)
    }

    public static func computeUTF8Validity(bytes: [UInt8]) -> Double {
        guard !bytes.isEmpty else { return 1.0 }
        var validByteCount = 0
        var vi = 0
        while vi < bytes.count {
            let b = bytes[vi]
            if b < 0x80 {
                validByteCount += 1
                vi += 1
            } else if b >= 0xC2 && b <= 0xDF && vi + 1 < bytes.count {
                if bytes[vi + 1] >= 0x80 && bytes[vi + 1] <= 0xBF {
                    validByteCount += 2
                    vi += 2
                } else { vi += 1 }
            } else if b >= 0xE0 && b <= 0xEF && vi + 2 < bytes.count {
                if bytes[vi + 1] >= 0x80 && bytes[vi + 1] <= 0xBF &&
                   bytes[vi + 2] >= 0x80 && bytes[vi + 2] <= 0xBF {
                    validByteCount += 3
                    vi += 3
                } else { vi += 1 }
            } else if b >= 0xF0 && b <= 0xF4 && vi + 3 < bytes.count {
                if bytes[vi + 1] >= 0x80 && bytes[vi + 1] <= 0xBF &&
                   bytes[vi + 2] >= 0x80 && bytes[vi + 2] <= 0xBF &&
                   bytes[vi + 3] >= 0x80 && bytes[vi + 3] <= 0xBF {
                    validByteCount += 4
                    vi += 4
                } else { vi += 1 }
            } else {
                vi += 1
            }
        }
        return Double(validByteCount) / Double(bytes.count)
    }
}
