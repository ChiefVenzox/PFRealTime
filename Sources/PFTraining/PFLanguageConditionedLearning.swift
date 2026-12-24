import Foundation
import MLX
import MLXRandom
import CryptoKit
import PFCore
import PFByteEngine
import PFNeural

// MARK: - 1. Language Conditioning Within Native 264-Symbol Vocabulary (Section 10)

public enum LanguageConditioningMode: String, Codable, Sendable {
    case unconditioned = "unconditioned"
    case autoDetect = "auto"
    case english = "en"
    case turkish = "tr"
}

public enum PFLanguageConditioningEngine {
    /// Explicit native 264-symbol prefixes: `[263 (<SYSTEM_CONTEXT>)] + UTF-8("LANG=EN\n" | "LANG=TR\n")`.
    /// Zero vocabulary expansion (`V = 264` preserved) and zero hardcoded output character filtering.
    public static let englishPrefixTokens: [Int32] = [Int32(263)] + Array("LANG=EN\n".utf8).map { Int32($0) }
    public static let turkishPrefixTokens: [Int32] = [Int32(263)] + Array("LANG=TR\n".utf8).map { Int32($0) }

    public static func prefixTokens(for language: String) -> [Int32] {
        (language.lowercased() == "tr") ? turkishPrefixTokens : englishPrefixTokens
    }

    public static func inferPromptLanguage(_ prompt: String) -> String {
        let trScalars: Set<UnicodeScalar> = ["ğ", "Ğ", "ü", "Ü", "ş", "Ş", "ı", "İ", "ö", "Ö", "ç", "Ç"]
        for sc in prompt.unicodeScalars where trScalars.contains(sc) { return "tr" }
        let words = Set(prompt.lowercased().split { !$0.isLetter }.map(String.init))
        let trWords: Set<String> = ["merhaba", "benim", "nedir", "nasıl", "nasılsın", "neden", "bir", "bana", "zamanlar", "bilgisayar", "matematik", "yapay", "zeka", "su", "bitkiler", "bugün"]
        if !words.intersection(trWords).isEmpty { return "tr" }
        return "en"
    }

    /// Evaluates language consistency and mid-sequence EN/TR code-switching frequency without filtering output bytes.
    public static func analyzeOutputLanguage(text: String, expectedLanguage: String) -> (detectedLanguage: String, isConsistent: Bool, codeSwitchEvents: Int, switchRatePer100Bytes: Double, turkishSuffixRatio: Double) {
        let words = text.lowercased().split { !$0.isLetter }.map(String.init)
        guard !words.isEmpty else { return (expectedLanguage, true, 0, 0.0, 0.0) }

        let enMarkers: Set<String> = ["the", "and", "of", "to", "in", "is", "that", "for", "with", "as", "from", "are", "was", "this", "which", "have", "can", "when", "where", "what"]
        let trMarkers: Set<String> = ["ve", "bir", "bu", "için", "ile", "olarak", "olan", "daha", "gibi", "kadar", "ancak", "değil", "çok", "var", "her", "ya", "da", "ise", "göre"]
        let trChars: Set<Character> = ["ğ", "ü", "ş", "ı", "ö", "ç"]
        let trSuffixes = ["lar", "ler", "dan", "den", "nın", "nin", "dır", "dir", "tir", "tır", "ması", "mesi", "lık", "lik", "arak", "erek"]

        var enCount = 0
        var trCount = 0
        var trSufHits = 0
        var lastLangTag: Int = 0 // 1 = EN, 2 = TR
        var switches = 0

        for w in words {
            let hasTRChar = w.contains(where: { trChars.contains($0) })
            let hasTRSuf = w.count >= 5 && trSuffixes.contains(where: { w.hasSuffix($0) })
            if hasTRSuf { trSufHits += 1 }

            var curTag = 0
            if hasTRChar || trMarkers.contains(w) || hasTRSuf {
                trCount += 1
                curTag = 2
            } else if enMarkers.contains(w) {
                enCount += 1
                curTag = 1
            }

            if curTag != 0 {
                if lastLangTag != 0 && curTag != lastLangTag {
                    switches += 1
                }
                lastLangTag = curTag
            }
        }

        let detected: String
        if trCount == 0 && enCount == 0 {
            detected = expectedLanguage
        } else {
            detected = (trCount >= enCount) ? "tr" : "en"
        }
        let consistent: Bool
        if expectedLanguage == "tr" {
            consistent = (trCount >= max(1, enCount * 2))
        } else {
            consistent = (enCount >= max(1, trCount * 2))
        }
        let rate = (Double(switches) / Double(max(1, text.utf8.count))) * 100.0
        let sufRatio = Double(trSufHits) / Double(max(1, words.count))
        return (detected, consistent, switches, rate, sufRatio)
    }
}

// MARK: - 2. Phase 26 7-Domain Balanced Scheduler with Anti-Oversampling Caps (Section 8)

public struct Phase26MixtureConfiguration: Codable, Sendable {
    public var englishWeight: Double
    public var turkishWeight: Double
    public var domainWeights: [String: Double]
    public var maxOversamplingMultiplier: Double // Prevents tiny buckets from repeating thousands of times
    public var languagePrefixProbability: Double // Probability of prepending <SYSTEM_CONTEXT>LANG=EN|TR\n
    public var randomSeed: UInt64

    public init(
        englishWeight: Double = 0.50,
        turkishWeight: Double = 0.50,
        domainWeights: [String: Double] = [
            Phase26KnowledgeDomain.general.rawValue: 0.25,
            Phase26KnowledgeDomain.scientific.rawValue: 0.20,
            Phase26KnowledgeDomain.literature.rawValue: 0.15,
            Phase26KnowledgeDomain.dialogue.rawValue: 0.15,
            Phase26KnowledgeDomain.mathematics.rawValue: 0.10,
            Phase26KnowledgeDomain.technical.rawValue: 0.10,
            Phase26KnowledgeDomain.historical.rawValue: 0.05
        ],
        maxOversamplingMultiplier: Double = 6.0,
        languagePrefixProbability: Double = 0.80,
        randomSeed: UInt64 = 26001
    ) {
        self.englishWeight = englishWeight
        self.turkishWeight = turkishWeight
        self.domainWeights = domainWeights
        self.maxOversamplingMultiplier = maxOversamplingMultiplier
        self.languagePrefixProbability = languagePrefixProbability
        self.randomSeed = randomSeed
    }
}

public struct Phase26SchedulerSnapshot: Codable, Sendable {
    public struct LaneState: Codable, Sendable {
        public var bucketKey: String
        public var docPointer: Int
        public var byteOffset: Int
        public var activeDocID: String
        public var language: String
        public var domain: String
    }

    public let datasetVersion: String
    public let mixture: Phase26MixtureConfiguration
    public let rngState: UInt64
    public let trainBuckets: [String: [String]]
    public let laneStates: [LaneState]
    public let bucketPointers: [String: Int]
    public let bucketEpochs: [String: Int]
    public let supervisedBytesByBucket: [String: Int]
    public let cumulativeSupervisedBytes: Int
    public let uniqueExposedDocIDs: [String]
    public let uniqueExposedBytes: Int
    public let globalEpoch: Int
}

public final class PFPhase26CorpusScheduler: @unchecked Sendable {
    public let baseDirectory: URL
    public let datasetVersion: String
    public private(set) var mixture: Phase26MixtureConfiguration
    public let allRecords: [Phase26DocumentRecord]

    private var recordsByID: [String: Phase26DocumentRecord] = [:]
    private var trainBuckets: [String: [String]] = [:]
    private var bucketPhysicalBytes: [String: Int] = [:]
    private var bucketEffectiveTargetShares: [String: Double] = [:]
    private var bucketPointers: [String: Int] = [:]
    private var bucketEpochs: [String: Int] = [:]
    public private(set) var supervisedBytesByBucket: [String: Int] = [:]

    private var rngState: UInt64
    private var lanes: [Phase26SchedulerSnapshot.LaneState] = []
    private var smallLRU: [String: [UInt8]] = [:]

    public private(set) var cumulativeSupervisedBytes: Int = 0
    private var uniqueExposedDocSet: Set<String> = []
    public private(set) var uniqueExposedBytes: Int = 0
    public private(set) var globalEpoch: Int = 0
    public private(set) var lastBatchLanguage: String = "en"
    public private(set) var lastBatchDomain: String = "general"

    private let totalPhysicalTrainBytes: Int

    public init(
        baseDirectory: URL = URL(fileURLWithPath: "Datasets/corpus_phase26"),
        datasetVersion: String = "corpus_phase26_v1",
        records: [Phase26DocumentRecord],
        mixture: Phase26MixtureConfiguration = Phase26MixtureConfiguration(),
        numLanes: Int = 4
    ) {
        self.baseDirectory = baseDirectory
        self.datasetVersion = datasetVersion
        self.allRecords = records
        self.mixture = mixture
        self.rngState = mixture.randomSeed

        var physSum = 0
        var grouped: [String: [String]] = [:]
        var bPhys: [String: Int] = [:]

        for r in records {
            recordsByID[r.id] = r
            if r.partition == .train {
                let key = "\(r.language)_\(r.domain.rawValue)"
                grouped[key, default: []].append(r.id)
                bPhys[key, default: 0] += r.cleanedByteCount
                physSum += r.cleanedByteCount
            }
        }
        self.totalPhysicalTrainBytes = max(1, physSum)
        self.bucketPhysicalBytes = bPhys

        for key in grouped.keys.sorted() {
            var ids = grouped[key]!
            shuffle(&ids)
            trainBuckets[key] = ids
            bucketPointers[key] = 0
            bucketEpochs[key] = 0
            supervisedBytesByBucket[key] = 0
        }

        recomputeCappedTargets()
        initLanes(count: max(1, numLanes))
    }

    private func nextRand() -> UInt64 {
        rngState &+= 0x9e3779b97f4a7c15
        var z = rngState
        z = (z ^ (z &>> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z &>> 27)) &* 0x94d049bb133111eb
        return z ^ (z &>> 31)
    }

    private func shuffle(_ arr: inout [String]) {
        guard arr.count > 1 else { return }
        for i in stride(from: arr.count - 1, to: 0, by: -1) {
            let j = Int(nextRand() % UInt64(i + 1))
            arr.swapAt(i, j)
        }
    }

    /// Computes effective target shares while capping oversampling at `maxOversamplingMultiplier * physicalShare`!
    private func recomputeCappedTargets() {
        var capped: [String: Double] = [:]
        var sum = 0.0
        for key in trainBuckets.keys {
            guard !(trainBuckets[key]?.isEmpty ?? true) else { continue }
            let parts = key.split(separator: "_", maxSplits: 1)
            let lang = String(parts[0])
            let dom = parts.count > 1 ? String(parts[1]) : "general"
            let langW = (lang == "tr") ? mixture.turkishWeight : mixture.englishWeight
            let domW = mixture.domainWeights[dom] ?? 0.10
            let desired = max(0.0005, langW * domW)
            let physShare = Double(bucketPhysicalBytes[key] ?? 1) / Double(totalPhysicalTrainBytes)
            let maxAllowed = max(0.002, physShare * mixture.maxOversamplingMultiplier)
            let effective = min(desired, maxAllowed)
            capped[key] = effective
            sum += effective
        }
        bucketEffectiveTargetShares.removeAll()
        for (k, v) in capped {
            bucketEffectiveTargetShares[k] = sum > 0 ? (v / sum) : (1.0 / Double(max(1, capped.count)))
        }
    }

    public func updateMixture(_ newMixture: Phase26MixtureConfiguration) {
        self.mixture = newMixture
        recomputeCappedTargets()
    }

    private func selectNextBucket() -> String {
        let keys = bucketEffectiveTargetShares.keys.sorted()
        guard !keys.isEmpty else { return "" }
        let denom = Double(max(1, cumulativeSupervisedBytes))
        var best = keys[0]
        var bestDeficit = -Double.infinity
        for k in keys {
            let target = bucketEffectiveTargetShares[k] ?? 0.0
            let actual = Double(supervisedBytesByBucket[k] ?? 0) / denom
            let jitter = Double(nextRand() % 1000) * 1e-7
            let def = (target - actual) + jitter
            if def > bestDeficit {
                bestDeficit = def
                best = k
            }
        }
        return best
    }

    private func popDoc(from bucketKey: String) -> (docID: String, ptr: Int, lang: String, dom: String) {
        guard var ids = trainBuckets[bucketKey], !ids.isEmpty else { return ("", 0, "en", "general") }
        var ptr = bucketPointers[bucketKey] ?? 0
        if ptr >= ids.count {
            shuffle(&ids)
            trainBuckets[bucketKey] = ids
            ptr = 0
            bucketEpochs[bucketKey] = (bucketEpochs[bucketKey] ?? 0) + 1
            globalEpoch = bucketEpochs.values.min() ?? 0
        }
        let dID = ids[ptr]
        bucketPointers[bucketKey] = ptr + 1
        let rec = recordsByID[dID]
        if !uniqueExposedDocSet.contains(dID), let r = rec {
            uniqueExposedDocSet.insert(dID)
            uniqueExposedBytes += r.cleanedByteCount
        }
        return (dID, ptr, rec?.language ?? "en", rec?.domain.rawValue ?? "general")
    }

    private func initLanes(count: Int) {
        lanes.removeAll()
        for _ in 0..<count {
            let bKey = selectNextBucket()
            let p = popDoc(from: bKey)
            lanes.append(.init(bucketKey: bKey, docPointer: p.ptr, byteOffset: 0, activeDocID: p.docID, language: p.lang, domain: p.dom))
        }
    }

    private func encodeDocTokens(docID: String) -> (tokens: [Int32], mask: [Float], lang: String, dom: String) {
        guard let rec = recordsByID[docID] else {
            let fallback = Array("PFRealTime neural stream.\n".utf8).map { Int32($0) }
            return (fallback, [Float](repeating: 1.0, count: fallback.count), "en", "general")
        }
        let rawBytes: [UInt8]
        if let cached = smallLRU[docID] {
            rawBytes = cached
        } else {
            let loaded = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: rec, baseDirectory: baseDirectory)
            if smallLRU.count > 32 { smallLRU.removeAll(keepingCapacity: true) }
            smallLRU[docID] = loaded
            rawBytes = loaded
        }

        var toks: [Int32] = []
        var mask: [Float] = []
        toks.reserveCapacity(rawBytes.count + 24)
        mask.reserveCapacity(rawBytes.count + 24)

        // Prepend <SYSTEM_CONTEXT>LANG=EN|TR\n with lossMask = 0 deterministically per (docID, mixture.randomSeed)
        // without mutating `rngState` so cold-restart checkpoint continuation is 100% deterministic mid-document!
        var docHash: UInt64 = 14695981039346656037 ^ mixture.randomSeed
        for b in docID.utf8 {
            docHash ^= UInt64(b)
            docHash &*= 1099511628211
        }
        let usePrefix = (Double(docHash % 10_000) / 10_000.0) < mixture.languagePrefixProbability
        if usePrefix {
            let pref = PFLanguageConditioningEngine.prefixTokens(for: rec.language)
            toks.append(contentsOf: pref)
            mask.append(contentsOf: [Float](repeating: 0.0, count: pref.count))
        }

        // For dialogue documents, convert User:/Kullanıcı: & Assistant:/Asistan: turns into native
        // <USER_TURN> (261, mask=0) and <ASSISTANT_TURN> (262, mask=1) + <EOS> (257, mask=1)!
        if rec.domain == .dialogue, let str = String(bytes: rawBytes, encoding: .utf8) {
            var inAssistant = false
            let lines = str.components(separatedBy: .newlines)
            for ln in lines {
                let trimmed = ln.trimmingCharacters(in: .whitespaces)
                if trimmed.isEmpty { continue }
                if trimmed.hasPrefix("User:") || trimmed.hasPrefix("Kullanıcı:") {
                    if inAssistant {
                        toks.append(Int32(ByteEncoder.eosTokenId))
                        mask.append(1.0)
                    }
                    inAssistant = false
                    let body = trimmed.replacingOccurrences(of: "User:", with: "")
                        .replacingOccurrences(of: "Kullanıcı:", with: "")
                        .trimmingCharacters(in: .whitespaces)
                    toks.append(261) // <USER_TURN>
                    mask.append(0.0)
                    for b in (body + "\n").utf8 {
                        toks.append(Int32(b))
                        mask.append(0.0) // User turn conditions state without receiving loss!
                    }
                } else if trimmed.hasPrefix("Assistant:") || trimmed.hasPrefix("Asistan:") {
                    inAssistant = true
                    let body = trimmed.replacingOccurrences(of: "Assistant:", with: "")
                        .replacingOccurrences(of: "Asistan:", with: "")
                        .trimmingCharacters(in: .whitespaces)
                    toks.append(262) // <ASSISTANT_TURN>
                    mask.append(0.0)
                    for b in (body + "\n").utf8 {
                        toks.append(Int32(b))
                        mask.append(1.0) // Assistant response receives full next-byte supervision!
                    }
                } else {
                    for b in (trimmed + "\n").utf8 {
                        toks.append(Int32(b))
                        mask.append(inAssistant ? 1.0 : 0.0)
                    }
                }
            }
            if inAssistant {
                toks.append(Int32(ByteEncoder.eosTokenId))
                mask.append(1.0)
            }
            if mask.reduce(0, +) < 4 {
                // Fallback if unstructured dialogue text had no role labels
                mask = [Float](repeating: 1.0, count: toks.count)
                if usePrefix {
                    for i in 0..<min(9, mask.count) { mask[i] = 0.0 }
                }
            }
        } else {
            for b in rawBytes {
                toks.append(Int32(b))
                mask.append(1.0)
            }
            toks.append(Int32(ByteEncoder.eosTokenId))
            mask.append(1.0)
        }

        return (toks, mask, rec.language, rec.domain.rawValue)
    }

    private var encodedLaneBuffers: [Int: (tokens: [Int32], mask: [Float], lang: String, dom: String)] = [:]

    /// Yields `[batchSize, sequenceLength + 1]` tokens + corresponding `lossMask` + actual supervised target byte count!
    public func nextSupervisedBatch(batchSize: Int, sequenceLength: Int) -> (tokens: MLXArray, lossMask: MLXArray, targetSupervisedBytes: Int, isInitialStart: Bool) {
        let reqLen = sequenceLength + 1
        while lanes.count < batchSize {
            let bKey = selectNextBucket()
            let p = popDoc(from: bKey)
            lanes.append(.init(bucketKey: bKey, docPointer: p.ptr, byteOffset: 0, activeDocID: p.docID, language: p.lang, domain: p.dom))
        }

        let isInit = (cumulativeSupervisedBytes == 0)
        var flatTokens: [Int32] = []
        var flatMasks: [Float] = []
        flatTokens.reserveCapacity(batchSize * reqLen)
        flatMasks.reserveCapacity(batchSize * reqLen)
        var targetCount = 0

        for laneIdx in 0..<batchSize {
            var lane = lanes[laneIdx]
            var rowToks: [Int32] = []
            var rowMask: [Float] = []
            rowToks.reserveCapacity(reqLen)
            rowMask.reserveCapacity(reqLen)

            while rowToks.count < reqLen {
                if lane.activeDocID.isEmpty {
                    let bKey = selectNextBucket()
                    let p = popDoc(from: bKey)
                    lane = .init(bucketKey: bKey, docPointer: p.ptr, byteOffset: 0, activeDocID: p.docID, language: p.lang, domain: p.dom)
                    encodedLaneBuffers[laneIdx] = nil
                }
                let buf: (tokens: [Int32], mask: [Float], lang: String, dom: String)
                if let existing = encodedLaneBuffers[laneIdx] {
                    buf = existing
                } else {
                    let built = encodeDocTokens(docID: lane.activeDocID)
                    encodedLaneBuffers[laneIdx] = built
                    buf = built
                }

                if lane.byteOffset == 0 && !rowToks.isEmpty {
                    rowToks.append(Int32(ByteEncoder.resetTokenId)) // 258 <DOC_RESET>
                    rowMask.append(0.0) // Never supervise predicting <DOC_RESET> itself!
                    if rowToks.count >= reqLen { break }
                }

                let remDoc = buf.tokens.count - lane.byteOffset
                let needed = reqLen - rowToks.count
                let take = min(remDoc, needed)
                if take > 0 {
                    let sliceRange = lane.byteOffset..<(lane.byteOffset + take)
                    rowToks.append(contentsOf: buf.tokens[sliceRange])
                    rowMask.append(contentsOf: buf.mask[sliceRange])
                    lane.byteOffset += take
                    lastBatchLanguage = buf.lang
                    lastBatchDomain = buf.dom
                }

                if lane.byteOffset >= buf.tokens.count {
                    let bKey = selectNextBucket()
                    let p = popDoc(from: bKey)
                    lane = .init(bucketKey: bKey, docPointer: p.ptr, byteOffset: 0, activeDocID: p.docID, language: p.lang, domain: p.dom)
                    encodedLaneBuffers[laneIdx] = nil
                }
            }

            // Count actual supervised target tokens (positions 1..<reqLen where mask > 0.5)
            var laneTargets = 0
            for pos in 1..<reqLen where rowMask[pos] > 0.5 {
                laneTargets += 1
            }
            targetCount += laneTargets
            supervisedBytesByBucket[lane.bucketKey, default: 0] += laneTargets
            cumulativeSupervisedBytes += laneTargets

            lanes[laneIdx] = lane
            flatTokens.append(contentsOf: rowToks)
            flatMasks.append(contentsOf: rowMask)
        }

        let tokArr = MLXArray(flatTokens).reshaped([batchSize, reqLen])
        let maskArr = MLXArray(flatMasks).reshaped([batchSize, reqLen])
        return (tokArr, maskArr, targetCount, isInit)
    }

    /// Collects disjoint held-out validation or test sequences strided evenly across ALL matching documents in the partition!
    public func collectPartitionBytes(partition: CorpusPartition, language: String? = nil, domain: Phase26KnowledgeDomain? = nil, maxBytes: Int = 16_384) -> [Int32] {
        let matching = allRecords.filter { r in
            guard r.partition == partition else { return false }
            if let l = language, r.language != l { return false }
            if let d = domain, r.domain != d { return false }
            return true
        }
        guard !matching.isEmpty else { return [] }
        var out: [Int32] = []
        out.reserveCapacity(maxBytes)
        let targetDocs = min(matching.count, max(8, maxBytes / 512))
        let step = max(1, matching.count / targetDocs)
        let perDocCap = max(256, maxBytes / targetDocs + 64)
        var idx = 0
        while idx < matching.count && out.count < maxBytes {
            let r = matching[idx]
            if !out.isEmpty { out.append(Int32(ByteEncoder.resetTokenId)) }
            if mixture.languagePrefixProbability > 0 {
                out.append(contentsOf: PFLanguageConditioningEngine.prefixTokens(for: r.language))
            }
            let bytes = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: r, baseDirectory: baseDirectory)
            for b in bytes.prefix(perDocCap) {
                out.append(Int32(b))
                if out.count >= maxBytes { return out }
            }
            idx += step
        }
        return out
    }

    public func exportSnapshot() -> Phase26SchedulerSnapshot {
        Phase26SchedulerSnapshot(
            datasetVersion: datasetVersion,
            mixture: mixture,
            rngState: rngState,
            trainBuckets: trainBuckets,
            laneStates: lanes,
            bucketPointers: bucketPointers,
            bucketEpochs: bucketEpochs,
            supervisedBytesByBucket: supervisedBytesByBucket,
            cumulativeSupervisedBytes: cumulativeSupervisedBytes,
            uniqueExposedDocIDs: Array(uniqueExposedDocSet).sorted(),
            uniqueExposedBytes: uniqueExposedBytes,
            globalEpoch: globalEpoch
        )
    }

    public func restoreSnapshot(_ snap: Phase26SchedulerSnapshot) -> Bool {
        guard snap.datasetVersion == self.datasetVersion else {
            return false // Incompatible dataset version cursor rejected safely!
        }
        self.mixture = snap.mixture
        self.rngState = snap.rngState
        if !snap.trainBuckets.isEmpty {
            self.trainBuckets = snap.trainBuckets
        }
        self.lanes = snap.laneStates
        self.bucketPointers = snap.bucketPointers
        self.bucketEpochs = snap.bucketEpochs
        self.supervisedBytesByBucket = snap.supervisedBytesByBucket
        self.cumulativeSupervisedBytes = snap.cumulativeSupervisedBytes
        self.uniqueExposedDocSet = Set(snap.uniqueExposedDocIDs)
        self.uniqueExposedBytes = snap.uniqueExposedBytes
        self.globalEpoch = snap.globalEpoch
        self.encodedLaneBuffers.removeAll()
        recomputeCappedTargets()
        return true
    }
}

// MARK: - 3. 4-Stage Evidence-Based Curriculum Controller (Section 20)

public enum Phase26CurriculumStage: String, Codable, Sendable, CaseIterable {
    case stageA_FoundationLanguage = "Stage_A_Foundation_Language"
    case stageB_StructuredKnowledge = "Stage_B_Structured_Knowledge"
    case stageC_ContextualLearning = "Stage_C_Contextual_Learning"
    case stageD_ConversationalConsolidation = "Stage_D_Conversational_Consolidation"
}

public struct PFPhase26CurriculumController: Sendable {
    public private(set) var currentStage: Phase26CurriculumStage = .stageA_FoundationLanguage
    public var stageReadinessValBPBThresholds: [Phase26CurriculumStage: Float] = [
        .stageA_FoundationLanguage: 3.35,
        .stageB_StructuredKnowledge: 3.20,
        .stageC_ContextualLearning: 3.12
    ]

    public init(initialStage: Phase26CurriculumStage = .stageA_FoundationLanguage) {
        self.currentStage = initialStage
    }

    public func mixtureForStage(_ stage: Phase26CurriculumStage, seed: UInt64 = 26001) -> Phase26MixtureConfiguration {
        switch stage {
        case .stageA_FoundationLanguage:
            return Phase26MixtureConfiguration(domainWeights: [
                "general": 0.40, "literature": 0.25, "scientific": 0.20, "historical": 0.08,
                "dialogue": 0.03, "mathematics": 0.02, "technical": 0.02
            ], randomSeed: seed)
        case .stageB_StructuredKnowledge:
            return Phase26MixtureConfiguration(domainWeights: [
                "scientific": 0.26, "mathematics": 0.22, "technical": 0.22, "historical": 0.10,
                "general": 0.12, "literature": 0.05, "dialogue": 0.03
            ], randomSeed: seed &+ 1)
        case .stageC_ContextualLearning:
            return Phase26MixtureConfiguration(domainWeights: [
                "mathematics": 0.22, "scientific": 0.22, "technical": 0.18, "dialogue": 0.16,
                "general": 0.12, "literature": 0.06, "historical": 0.04
            ], randomSeed: seed &+ 2)
        case .stageD_ConversationalConsolidation:
            return Phase26MixtureConfiguration(domainWeights: [
                "dialogue": 0.22, "general": 0.26, "scientific": 0.18, "literature": 0.14,
                "mathematics": 0.08, "technical": 0.07, "historical": 0.05
            ], randomSeed: seed &+ 3)
        }
    }

    /// Evaluates evidence-based readiness (validation BPB + finite stable gradient norm) rather than blind step counts.
    public mutating func evaluateAdvancement(observedValBPB: Float, recentMeanGradNorm: Float) -> (advanced: Bool, newStage: Phase26CurriculumStage) {
        guard recentMeanGradNorm.isFinite && recentMeanGradNorm < 8.0 else {
            return (false, currentStage)
        }
        guard let threshold = stageReadinessValBPBThresholds[currentStage], observedValBPB <= threshold else {
            return (false, currentStage)
        }
        switch currentStage {
        case .stageA_FoundationLanguage: currentStage = .stageB_StructuredKnowledge
        case .stageB_StructuredKnowledge: currentStage = .stageC_ContextualLearning
        case .stageC_ContextualLearning: currentStage = .stageD_ConversationalConsolidation
        case .stageD_ConversationalConsolidation: return (false, currentStage)
        }
        return (true, currentStage)
    }
}

// MARK: - 4. Hardware-Aware Resource Monitor & Throughput Grid Benchmark (Sections 13 & 14)

public struct HardwareMemorySnapshot: Codable, Sendable {
    public let processRSS_MB: Double
    public let mlxActiveMemory_MB: Double
    public let mlxCacheMemory_MB: Double
    public let mlxPeakMemory_MB: Double
    public let thermalState: String
}

public enum PFHardwareResourceMonitor {
    public static func captureSnapshot() -> HardwareMemorySnapshot {
        let rssBytes = MemoryTracker.currentResidentMemoryBytes()
        let activeMB = Double(Memory.activeMemory) / (1024.0 * 1024.0)
        let cacheMB = Double(Memory.cacheMemory) / (1024.0 * 1024.0)
        let peakMB = Double(Memory.peakMemory) / (1024.0 * 1024.0)
        let rssMB = Double(rssBytes) / (1024.0 * 1024.0)
        let therm: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: therm = "nominal"
        case .fair: therm = "fair"
        case .serious: therm = "serious"
        case .critical: therm = "critical"
        @unknown default: therm = "unknown"
        }
        return HardwareMemorySnapshot(
            processRSS_MB: rssMB,
            mlxActiveMemory_MB: activeMB,
            mlxCacheMemory_MB: cacheMB,
            mlxPeakMemory_MB: peakMB,
            thermalState: therm
        )
    }
}

public struct ThroughputConfigBenchmarkEntry: Codable, Sendable {
    public let batchSize: Int
    public let chunkSize: Int
    public let metalScanEnabled: Bool
    public let stepsMeasured: Int
    public let targetBytesProcessed: Int
    public let meanStepMs: Double
    public let activeGPUThroughputBs: Double
    public let effectiveWallThroughputBs: Double
    public let processRSS_MB: Double
    public let mlxPeakMemory_MB: Double
    public let numericallyStable: Bool

    public init(
        batchSize: Int, chunkSize: Int, metalScanEnabled: Bool, stepsMeasured: Int,
        targetBytesProcessed: Int, meanStepMs: Double, activeGPUThroughputBs: Double,
        effectiveWallThroughputBs: Double, processRSS_MB: Double, mlxPeakMemory_MB: Double,
        numericallyStable: Bool
    ) {
        self.batchSize = batchSize
        self.chunkSize = chunkSize
        self.metalScanEnabled = metalScanEnabled
        self.stepsMeasured = stepsMeasured
        self.targetBytesProcessed = targetBytesProcessed
        self.meanStepMs = meanStepMs
        self.activeGPUThroughputBs = activeGPUThroughputBs
        self.effectiveWallThroughputBs = effectiveWallThroughputBs
        self.processRSS_MB = processRSS_MB
        self.mlxPeakMemory_MB = mlxPeakMemory_MB
        self.numericallyStable = numericallyStable
    }
}

// MARK: - 5. Production Dataset Migration & Learning Engine V4 (Sections 22 & 27)

public enum Phase26MigrationMode: String, Codable, Sendable {
    case exactSameDatasetContinuation = "1_exact_same_dataset_continuation"
    case datasetAdaptationWeightsOnly = "2_dataset_adaptation_weights_only"
    case fullStateCompatibleOptimizerMigration = "3_full_state_compatible_optimizer_migration"
    case freshRandomInitialization = "4_fresh_random_initialization"
}

public enum Phase26OptimizerKind: String, Codable, Sendable {
    case metal8Bit = "metal-8bit"
    case fp32AdamWCapped20 = "fp32-capped20"
    case fp32AdamWUncapped = "fp32-uncapped"
}

public struct Phase26TelemetryLine: Codable, Sendable {
    public let timestamp: String
    public let elapsedWallSeconds: Double
    public let remainingSeconds: Double
    public let globalStep: Int
    public let sessionSteps: Int
    public let cumulativeSupervisedBytes: Int
    public let sessionSupervisedBytes: Int
    public let uniqueExposedBytes: Int
    public let corpusEpoch: Int
    public let currentLanguage: String
    public let currentDomain: String
    public let currentBatchTrainNLL: Float
    public let movingAverageTrainNLL: Float
    public let validationNLL: Float
    public let englishValidationNLL: Float
    public let turkishValidationNLL: Float
    public let validationBPB: Float
    public let validationPerplexity: Float
    public let effectiveThroughputBs: Double
    public let activeGPUThroughputBs: Double
    public let gradientNorm: Float
    public let learningRate: Float
    public let processRSS_MB: Double
    public let mlxActiveMB: Double
    public let mlxCacheMB: Double
    public let checkpointStatus: String
}

public struct Phase26CheckpointMetadata: Codable, Sendable {
    public let schemaVersion: Int
    public let category: CheckpointCategory
    public let migrationMode: Phase26MigrationMode
    public let sourceDatasetVersion: String
    public let activeDatasetVersion: String
    public let recurrentStateResetOnMigration: Bool
    public let architecture: String
    public let parameterCount: Int
    public let weightsSHA256: String
    public let hasOptimizerState: Bool
    public let optimizerFormat: String?
    public let hasRecurrentState: Bool
    public let hasSchedulerState: Bool
    public let globalStep: Int
    public let cumulativeSupervisedBytes: Int
    public let uniqueExposedBytes: Int
    public let accumulatedDurationSeconds: Double
    public let batchSize: Int
    public let chunkSize: Int
    public let baseLearningRate: Float
    public let minLearningRate: Float
    public let currentLearningRate: Float
    public let bestValidationNLL: Float
    public let latestValidationNLL: Float
    public let englishValidationNLL: Float
    public let turkishValidationNLL: Float
    public let timestamp: String
}

public struct Phase26TrainingRunResult: Codable, Sendable {
    public let architecture: String
    public let parameterCount: Int
    public let migrationMode: Phase26MigrationMode
    public let batchSize: Int
    public let chunkSize: Int
    public let metalScanEnabled: Bool
    public let startStep: Int
    public let endStep: Int
    public let sessionSteps: Int
    public let sessionSupervisedBytes: Int
    public let cumulativeSupervisedBytes: Int
    public let uniqueExposedBytes: Int
    public let wallClockSeconds: Double
    public let activeGPUSeconds: Double
    public let meanForwardBackwardMs: Double
    public let meanOptimizerMs: Double
    public let effectiveThroughputBs: Double
    public let activeGPUThroughputBs: Double
    public let initialBatchTrainNLL: Float
    public let finalMovingAvgTrainNLL: Float
    public let initialValNLL: Float
    public let finalValNLL: Float
    public let bestValNLL: Float
    public let englishValNLL: Float
    public let turkishValNLL: Float
    public let finalValBPB: Float
    public let finalValPerplexity: Float
    public let meanGradNorm: Float
    public let memorySnapshot: HardwareMemorySnapshot
    public let numericalAnomalies: Int
    public let gracefulShutdownTriggered: Bool
    public let latestCheckpointDir: String?
    public let bestCheckpointDir: String?
}

public final class PFSustainedLearningEngineV4: @unchecked Sendable {
    public let model: PFUnifiedNeuralArchitectureV2_10M
    public let scheduler: PFPhase26CorpusScheduler
    public var batchSize: Int
    public var chunkSize: Int
    public var baseLR: Float
    public var minLR: Float
    public var warmupSteps: Int
    public var maxSessionSteps: Int
    public var maxDurationSeconds: Double
    public var validationEverySteps: Int
    public var checkpointEverySteps: Int
    public var historicalEverySteps: Int
    public var logEverySteps: Int
    public let shutdownController: PFGracefulShutdownController

    public private(set) var globalStep: Int = 0
    public private(set) var sessionStartStep: Int = 0
    public private(set) var cumulativeSupervisedBytes: Int = 0
    public private(set) var accumulatedDurationSeconds: Double = 0.0
    public private(set) var migrationMode: Phase26MigrationMode = .freshRandomInitialization
    public private(set) var sourceDatasetVersion: String = "none"
    public private(set) var recurrentResetOnMigration: Bool = true

    public private(set) var bestValNLL: Float = Float.infinity
    public private(set) var latestValNLL: Float = 5.5759
    public private(set) var latestENValNLL: Float = 5.5759
    public private(set) var latestTRValNLL: Float = 5.5759
    public private(set) var movingAvgTrainNLL: Float = 5.5759
    public private(set) var numericalAnomalies: Int = 0

    public let metalOptimizer: PFMetalOptimizerV2
    public let optimizerKind: Phase26OptimizerKind
    public let fp32Optimizer: PFFP32MetalAdamW?
    public var recurrentState: PFAdaptiveMemoryV6.MemoryStateV6? = nil

    public func recordExternalOptimizationStep(supervisedBytes: Int) {
        globalStep += 1
        cumulativeSupervisedBytes += max(0, supervisedBytes)
    }

    public init(
        model: PFUnifiedNeuralArchitectureV2_10M,
        scheduler: PFPhase26CorpusScheduler,
        batchSize: Int = 8,
        chunkSize: Int = 256,
        baseLR: Float = 3e-4,
        minLR: Float = 3e-5,
        warmupSteps: Int = 30,
        maxSessionSteps: Int = 5_000,
        maxDurationSeconds: Double = 600.0,
        validationEverySteps: Int = 50,
        checkpointEverySteps: Int = 100,
        historicalEverySteps: Int = 500,
        logEverySteps: Int = 10,
        shutdownController: PFGracefulShutdownController = PFGracefulShutdownController(),
        optimizerKind: Phase26OptimizerKind = .metal8Bit
    ) {
        self.model = model
        self.scheduler = scheduler
        self.batchSize = batchSize
        self.chunkSize = chunkSize
        self.baseLR = baseLR
        self.minLR = minLR
        self.warmupSteps = warmupSteps
        self.maxSessionSteps = maxSessionSteps
        self.maxDurationSeconds = maxDurationSeconds
        self.validationEverySteps = validationEverySteps
        self.checkpointEverySteps = checkpointEverySteps
        self.historicalEverySteps = historicalEverySteps
        self.logEverySteps = logEverySteps
        self.shutdownController = shutdownController
        self.metalOptimizer = PFMetalOptimizerV2(learningRate: baseLR, weightDecay: 1e-4, blockSize: 64)
        self.optimizerKind = optimizerKind
        self.fp32Optimizer = optimizerKind != .metal8Bit
            ? PFFP32MetalAdamW(learningRate: baseLR, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 1e-4,
                               maxNormalizedStep: optimizerKind == .fp32AdamWCapped20 ? 20.0 : nil)
            : nil
    }

    public func scheduledLearningRate(sessionStep: Int, elapsedSeconds: Double = 0.0) -> Float {
        if sessionStep < warmupSteps {
            let p = Float(sessionStep) / Float(max(1, warmupSteps))
            return minLR + p * (baseLR - minLR)
        }
        let stepProg = Float(sessionStep - warmupSteps) / Float(max(1, maxSessionSteps - warmupSteps))
        let timeProg = maxDurationSeconds > 1.0 ? Float(elapsedSeconds / maxDurationSeconds) : 0.0
        let clamped = min(1.0, max(0.0, max(stepProg, timeProg)))
        let cosVal = 0.5 * (1.0 + cos(Float.pi * clamped))
        return minLR + cosVal * (baseLR - minLR)
    }

    /// Resolve an explicit bundle or a training run containing checkpoint categories.
    public static func checkpointDirectory(in root: URL, categories: [String] = ["", "best_validation", "latest", "graceful_shutdown"]) -> URL? {
        for category in categories {
            let candidate = category.isEmpty ? root : root.appendingPathComponent(category)
            if FileManager.default.fileExists(atPath: candidate.appendingPathComponent("weights.bin").path) {
                return candidate
            }
        }
        return nil
    }

    /// Migrates or restores from a Phase 25 or Phase 26 checkpoint directory with explicit dataset-version semantics.
    public func migrateOrRestore(from checkpointDir: URL, preserveOptimizerState: Bool = true) throws -> Phase26MigrationMode {
        guard let resolvedDir = Self.checkpointDirectory(in: checkpointDir) else {
            throw NSError(domain: "PFPhase26Migration", code: 404, userInfo: [
                NSLocalizedDescriptionKey: "Missing weights.bin under '\(checkpointDir.path)'. Restore a complete V2 checkpoint before continuing."
            ])
        }
        let weightsURL = resolvedDir.appendingPathComponent("weights.bin")
        let shapesURL = resolvedDir.appendingPathComponent("shapes.json")
        let wData = try Data(contentsOf: weightsURL)
        let metaURL = resolvedDir.appendingPathComponent("metadata.json")
        let metadata = FileManager.default.fileExists(atPath: metaURL.path) ? try Data(contentsOf: metaURL) : nil
        if let metadata, let header = try JSONSerialization.jsonObject(with: metadata) as? [String: Any],
           let expectedSHA = header["weightsSHA256"] as? String {
            let actualSHA = SHA256.hash(data: wData).map { String(format: "%02x", $0) }.joined()
            guard actualSHA.caseInsensitiveCompare(expectedSHA) == .orderedSame else {
                throw NSError(domain: "PFPhase26Migration", code: -5, userInfo: [
                    NSLocalizedDescriptionKey: "Weights checksum mismatch in '\(resolvedDir.path)'. Restore a complete checkpoint."
                ])
            }
        }
        let sData = try Data(contentsOf: shapesURL)
        guard let pDict = try PropertyListSerialization.propertyList(from: wData, format: nil) as? [String: [Float]],
              let sDict = try JSONSerialization.jsonObject(with: sData) as? [String: [Int]] else {
            throw NSError(domain: "PFPhase26Migration", code: -1, userInfo: [NSLocalizedDescriptionKey: "Invalid weights/shapes payload"])
        }

        var loadedParams = model.parameters
        for (k, existing) in loadedParams {
            guard let vals = pDict[k], let sh = sDict[k], sh == existing.shape, vals.count == existing.size else {
                throw NSError(domain: "PFPhase26Migration", code: -2, userInfo: [NSLocalizedDescriptionKey: "Shape mismatch for tensor \(k)"])
            }
            // Numerical integrity check
            if vals.contains(where: { !$0.isFinite }) {
                throw NSError(domain: "PFPhase26Migration", code: -3, userInfo: [NSLocalizedDescriptionKey: "Non-finite parameter in \(k)"])
            }
            loadedParams[k] = MLXArray(vals).reshaped(sh)
        }
        eval(Array(loadedParams.values))
        model.parameters = loadedParams

        // Inspect metadata (Phase 26 or Phase 25 schema)
        var loadedOptimizer = false
        let fp32OptURL = resolvedDir.appendingPathComponent("optimizer_fp32.bin")
        let optURL = resolvedDir.appendingPathComponent("optimizer_8bit.bin")
        if preserveOptimizerState {
            if let fp32 = fp32Optimizer, let oData = try? Data(contentsOf: fp32OptURL) {
                loadedOptimizer = fp32.restoreBinaryState(oData)
            } else if let oData = try? Data(contentsOf: optURL) {
                loadedOptimizer = metalOptimizer.restoreFromAnyData(oData)
                if loadedOptimizer, let fp32 = fp32Optimizer {
                    fp32.beta1 = metalOptimizer.beta1
                    fp32.beta2 = metalOptimizer.beta2
                    fp32.eps = metalOptimizer.eps
                    fp32.weightDecay = metalOptimizer.weightDecay
                    fp32.seedCompatibleMoments(from: metalOptimizer, targetShapes: loadedParams.mapValues(\.shape))
                }
            }
        }

        if let mData = metadata,
           let p26Meta = try? JSONDecoder().decode(Phase26CheckpointMetadata.self, from: mData) {
            if preserveOptimizerState && p26Meta.hasOptimizerState && !loadedOptimizer {
                throw NSError(domain: "PFPhase26Migration", code: -4, userInfo: [NSLocalizedDescriptionKey: "Checkpoint optimizer state is missing or incompatible with \(optimizerKind.rawValue)"])
            }
            self.globalStep = p26Meta.globalStep
            self.sessionStartStep = p26Meta.globalStep
            self.cumulativeSupervisedBytes = p26Meta.cumulativeSupervisedBytes
            self.accumulatedDurationSeconds = p26Meta.accumulatedDurationSeconds
            self.sourceDatasetVersion = p26Meta.activeDatasetVersion

            let schedURL = resolvedDir.appendingPathComponent("scheduler_state.json")
            var sameDatasetRestored = false
            if p26Meta.activeDatasetVersion == scheduler.datasetVersion,
               let scData = try? Data(contentsOf: schedURL),
               let scSnap = try? JSONDecoder().decode(Phase26SchedulerSnapshot.self, from: scData) {
                sameDatasetRestored = scheduler.restoreSnapshot(scSnap)
            }

            if sameDatasetRestored && loadedOptimizer {
                // Restore recurrent state only if batch size matches and dataset cursor is continuous
                let recURL = resolvedDir.appendingPathComponent("recurrent_state.bin")
                if p26Meta.batchSize == self.batchSize,
                   let rData = try? Data(contentsOf: recURL),
                   let rDict = try? PropertyListSerialization.propertyList(from: rData, format: nil) as? [String: [Float]] {
                    let st = model.memoryV6.initialMemoryState(batchSize: batchSize)
                    var packed = PFUnifiedNeuralArchitectureV2_10M.packState(st)
                    for (rk, rv) in packed {
                        if let fv = rDict[rk], fv.count == rv.size {
                            packed[rk] = MLXArray(fv).reshaped(rv.shape)
                        }
                    }
                    eval(Array(packed.values))
                    self.recurrentState = model.unpackState(packed, batchSize: batchSize)
                    self.recurrentResetOnMigration = false
                }
                self.bestValNLL = p26Meta.bestValidationNLL
                self.latestValNLL = p26Meta.latestValidationNLL
                self.migrationMode = .exactSameDatasetContinuation
                return .exactSameDatasetContinuation
            } else {
                self.recurrentState = nil
                self.recurrentResetOnMigration = true
                self.migrationMode = loadedOptimizer ? .fullStateCompatibleOptimizerMigration : .datasetAdaptationWeightsOnly
                return self.migrationMode
            }
        } else if let mData = metadata,
                  let p25Meta = try? JSONDecoder().decode(Phase25CompleteCheckpointMetadata.self, from: mData) {
            // Explicit Phase 25 -> Phase 26 Dataset-Version Migration!
            // Preserve step & cumulative supervised exposure history, preserve compatible 8-bit optimizer moments,
            // DO NOT restore incompatible Phase 25 document cursors, and reset recurrent state cleanly!
            self.globalStep = p25Meta.step
            self.sessionStartStep = p25Meta.step
            self.cumulativeSupervisedBytes = p25Meta.cumulativeSupervisedBytes
            self.accumulatedDurationSeconds = p25Meta.accumulatedDurationSeconds
            self.sourceDatasetVersion = "corpus_phase25"
            self.recurrentState = nil
            self.recurrentResetOnMigration = true
            self.migrationMode = loadedOptimizer ? .fullStateCompatibleOptimizerMigration : .datasetAdaptationWeightsOnly
            return self.migrationMode
        }

        self.migrationMode = loadedOptimizer ? .fullStateCompatibleOptimizerMigration : .datasetAdaptationWeightsOnly
        return self.migrationMode
    }

    public func evaluateBilingualValidation(maxBytesPerLang: Int = 8_192) -> (combinedNLL: Float, enNLL: Float, trNLL: Float) {
        func evalStream(_ toks: [Int32]) -> Float {
            let win = min(chunkSize, max(64, toks.count - 1))
            guard toks.count > win else { return 5.5759 }
            var sumLoss: Float = 0.0
            var count = 0
            var st: PFAdaptiveMemoryV6.MemoryStateV6? = nil
            var off = 0
            while off + win + 1 <= toks.count {
                let slice = Array(toks[off..<(off + win + 1)])
                let arr = MLXArray(slice).reshaped([1, win + 1])
                // Mask out <DOC_RESET> (258) and <SYSTEM_CONTEXT> prefix (263 + 8 bytes) on validation targets!
                var mVals = [Float](repeating: 1.0, count: win + 1)
                var skipRem = 0
                for idx in 0..<(win + 1) {
                    if slice[idx] == 258 {
                        mVals[idx] = 0.0
                    } else if slice[idx] == 263 {
                        skipRem = 9
                    }
                    if skipRem > 0 {
                        mVals[idx] = 0.0
                        skipRem -= 1
                    }
                }
                let mArr = MLXArray(mVals).reshaped([1, win + 1])
                let (l, nextSt) = model.loss(tokens: arr, lossMask: mArr, initialState: st, isDocumentStart: off == 0)
                eval(l, nextSt.sFast, nextSt.sUltra, nextSt.matrixMem)
                let v = l.item(Float.self)
                if v.isFinite {
                    sumLoss += v
                    count += 1
                }
                st = (
                    sFast: stopGradient(nextSt.sFast), sMid: stopGradient(nextSt.sMid),
                    sPhrase: stopGradient(nextSt.sPhrase), sSlow: stopGradient(nextSt.sSlow),
                    sUltra: stopGradient(nextSt.sUltra), matrixMem: stopGradient(nextSt.matrixMem)
                )
                off += win
            }
            return count > 0 ? (sumLoss / Float(count)) : 5.5759
        }

        let enToks = scheduler.collectPartitionBytes(partition: .validation, language: "en", maxBytes: maxBytesPerLang)
        let trToks = scheduler.collectPartitionBytes(partition: .validation, language: "tr", maxBytes: maxBytesPerLang)
        let enLoss = evalStream(enToks)
        let trLoss = evalStream(trToks)
        let comb = (enToks.isEmpty ? trLoss : (trToks.isEmpty ? enLoss : 0.5 * (enLoss + trLoss)))
        self.latestENValNLL = enLoss
        self.latestTRValNLL = trLoss
        self.latestValNLL = comb
        if comb < bestValNLL { bestValNLL = comb }
        return (comb, enLoss, trLoss)
    }

    /// Saves atomic `.staging_<uuid>` checkpoint bundle with the selected optimizer state.
    @discardableResult
    public func saveAtomicCheckpoint(rootDir: URL, category: CheckpointCategory, currentLR: Float) throws -> URL {
        let fm = FileManager.default
        let targetDir: URL
        switch category {
        case .latest: targetDir = rootDir.appendingPathComponent("latest")
        case .bestValidation: targetDir = rootDir.appendingPathComponent("best_validation")
        case .gracefulShutdown: targetDir = rootDir.appendingPathComponent("graceful_shutdown")
        case .historical: targetDir = rootDir.appendingPathComponent("historical/step_\(globalStep)")
        }
        let stagingDir = rootDir.appendingPathComponent(".staging_\(category.rawValue)_\(UUID().uuidString)")
        try fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)

        let pMap = model.parameters
        eval(Array(pMap.values))
        var paramFloats: [String: [Float]] = [:]
        var shapesMap: [String: [Int]] = [:]
        for k in pMap.keys.sorted() {
            let arr = pMap[k]!
            paramFloats[k] = arr.asArray(Float.self)
            shapesMap[k] = arr.shape
        }

        let wData = try PropertyListSerialization.data(fromPropertyList: paramFloats, format: .binary, options: 0)
        let wSHA = SHA256.hash(data: wData).compactMap { String(format: "%02x", $0) }.joined()
        try wData.write(to: stagingDir.appendingPathComponent("weights.bin"))
        try JSONSerialization.data(withJSONObject: shapesMap, options: [.sortedKeys]).write(to: stagingDir.appendingPathComponent("shapes.json"))

        if let fp32 = fp32Optimizer {
            guard let optData = fp32.exportBinaryState() else {
                throw NSError(domain: "PFPhase26Checkpoint", code: -1, userInfo: [NSLocalizedDescriptionKey: "Could not encode FP32 optimizer state"])
            }
            try optData.write(to: stagingDir.appendingPathComponent("optimizer_fp32.bin"))
        } else {
            let optData = try metalOptimizer.exportCompactBinaryData()
            try optData.write(to: stagingDir.appendingPathComponent("optimizer_8bit.bin"))
        }

        var hasRec = false
        if let rs = recurrentState {
            let packed = PFUnifiedNeuralArchitectureV2_10M.packState(rs)
            eval(Array(packed.values))
            var rFloats: [String: [Float]] = [:]
            for (rk, rv) in packed { rFloats[rk] = rv.asArray(Float.self) }
            let rData = try PropertyListSerialization.data(fromPropertyList: rFloats, format: .binary, options: 0)
            try rData.write(to: stagingDir.appendingPathComponent("recurrent_state.bin"))
            hasRec = true
        }

        let scEnc = JSONEncoder()
        scEnc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try scEnc.encode(scheduler.exportSnapshot()).write(to: stagingDir.appendingPathComponent("scheduler_state.json"))

        let meta = Phase26CheckpointMetadata(
            schemaVersion: 26,
            category: category,
            migrationMode: migrationMode,
            sourceDatasetVersion: sourceDatasetVersion,
            activeDatasetVersion: scheduler.datasetVersion,
            recurrentStateResetOnMigration: recurrentResetOnMigration,
            architecture: model.architectureIdentifier,
            parameterCount: model.parameterCount,
            weightsSHA256: wSHA,
            hasOptimizerState: true,
            optimizerFormat: optimizerKind.rawValue,
            hasRecurrentState: hasRec,
            hasSchedulerState: true,
            globalStep: globalStep,
            cumulativeSupervisedBytes: cumulativeSupervisedBytes,
            uniqueExposedBytes: scheduler.uniqueExposedBytes,
            accumulatedDurationSeconds: accumulatedDurationSeconds,
            batchSize: batchSize,
            chunkSize: chunkSize,
            baseLearningRate: baseLR,
            minLearningRate: minLR,
            currentLearningRate: currentLR,
            bestValidationNLL: bestValNLL.isFinite ? bestValNLL : latestValNLL,
            latestValidationNLL: latestValNLL,
            englishValidationNLL: latestENValNLL,
            turkishValidationNLL: latestTRValNLL,
            timestamp: ISO8601DateFormatter().string(from: Date())
        )
        try scEnc.encode(meta).write(to: stagingDir.appendingPathComponent("metadata.json"))

        try fm.createDirectory(at: targetDir.deletingLastPathComponent(), withIntermediateDirectories: true)
        if fm.fileExists(atPath: targetDir.path) {
            let oldBackup = rootDir.appendingPathComponent(".prev_\(category.rawValue)_\(UUID().uuidString)")
            try fm.moveItem(at: targetDir, to: oldBackup)
            try fm.moveItem(at: stagingDir, to: targetDir)
            try? fm.removeItem(at: oldBackup)
        } else {
            try fm.moveItem(at: stagingDir, to: targetDir)
        }
        return targetDir
    }

    /// Executes sustained GPU-accelerated training with machine-readable JSONL telemetry and graceful shutdown.
    public func runTrainingSession(checkpointRootDir: URL?, installSignals: Bool = true) -> Phase26TrainingRunResult {
        if installSignals { shutdownController.installSignalHandlers() }
        let tStart = DispatchTime.now()
        let startStep = globalStep
        self.sessionStartStep = startStep

        let initVal = evaluateBilingualValidation()
        let prevBestAtSessionStart = bestValNLL
        self.movingAvgTrainNLL = initVal.combinedNLL

        var sessionSteps = 0
        var sessionBytes = 0
        var sumFwdBwdMs = 0.0
        var sumOptMs = 0.0
        var sumGradNorm: Float = 0.0
        var initialBatchLoss: Float = 0.0
        var peakRSS = 0.0
        var latestSavedPath: String? = nil
        var bestSavedPath: String? = nil

        var jsonlURL: URL? = nil
        var humanLogURL: URL? = nil
        if let root = checkpointRootDir {
            try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            jsonlURL = root.appendingPathComponent("production_telemetry.jsonl")
            humanLogURL = root.appendingPathComponent("production_training.log")
        }

        let paramKeys = Array(model.parameters.keys).sorted()

        while sessionSteps < maxSessionSteps {
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9
            if elapsed >= maxDurationSeconds || shutdownController.isShutdownRequested {
                break
            }

            let lr = scheduledLearningRate(sessionStep: sessionSteps, elapsedSeconds: elapsed)
            let batch = scheduler.nextSupervisedBatch(batchSize: batchSize, sequenceLength: chunkSize)

            let t0 = DispatchTime.now()
            let curParams = model.parameters
            let pVals = paramKeys.map { curParams[$0]! }
            let curState = batch.isInitialStart ? nil : recurrentState
            var nextStHolder: PFAdaptiveMemoryV6.MemoryStateV6? = nil

            let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var d: [String: MLXArray] = [:]
                d.reserveCapacity(paramKeys.count)
                for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                self.model.parameters = d
                let (l, nextSt) = self.model.loss(
                    tokens: batch.tokens,
                    lossMask: batch.lossMask,
                    initialState: curState,
                    isDocumentStart: batch.isInitialStart
                )
                nextStHolder = nextSt
                return [l]
            }, argumentNumbers: Array(0..<pVals.count))

            let (lossArr, gradList) = vg(pVals)
            var gradDict: [String: MLXArray] = [:]
            gradDict.reserveCapacity(paramKeys.count)
            for (i, k) in paramKeys.enumerated() { gradDict[k] = gradList[i] }

            let (clippedGrads, normArr) = GradientEngine.clipGradientsGPU(gradDict, maxNorm: 1.0)
            eval([lossArr[0], normArr] + Array(clippedGrads.values))
            let t1 = DispatchTime.now()

            let batchLoss = lossArr[0].item(Float.self)
            let gNorm = normArr.item(Float.self)
            guard batchLoss.isFinite && gNorm.isFinite else {
                numericalAnomalies += 1
                recurrentState = nil
                model.parameters = curParams
                continue
            }

            if let ns = nextStHolder {
                eval(ns.sFast, ns.sMid, ns.sPhrase, ns.sSlow, ns.sUltra, ns.matrixMem)
                recurrentState = (
                    sFast: stopGradient(ns.sFast), sMid: stopGradient(ns.sMid),
                    sPhrase: stopGradient(ns.sPhrase), sSlow: stopGradient(ns.sSlow),
                    sUltra: stopGradient(ns.sUltra), matrixMem: stopGradient(ns.matrixMem)
                )
            }

            let tOpt0 = DispatchTime.now()
            var updatedParams = curParams
            if let fp32 = fp32Optimizer {
                fp32.learningRate = lr
                fp32.update(parameters: &updatedParams, gradients: clippedGrads)
            } else {
                metalOptimizer.learningRate = lr
                metalOptimizer.update(parameters: &updatedParams, gradients: clippedGrads)
            }
            model.parameters = updatedParams
            let tOpt1 = DispatchTime.now()

            let fwdBwdMs = Double(t1.uptimeNanoseconds - t0.uptimeNanoseconds) / 1e6
            let optMs = Double(tOpt1.uptimeNanoseconds - tOpt0.uptimeNanoseconds) / 1e6
            sumFwdBwdMs += fwdBwdMs
            sumOptMs += optMs
            sumGradNorm += gNorm

            globalStep += 1
            sessionSteps += 1
            sessionBytes += batch.targetSupervisedBytes
            cumulativeSupervisedBytes += batch.targetSupervisedBytes

            if sessionSteps == 1 {
                initialBatchLoss = batchLoss
                movingAvgTrainNLL = batchLoss
            } else {
                movingAvgTrainNLL = 0.95 * movingAvgTrainNLL + 0.05 * batchLoss
            }

            // Periodic memory cache hygiene to prevent MLX cache creep on 24 GiB unified RAM
            if sessionSteps % 40 == 0 {
                let snap = PFHardwareResourceMonitor.captureSnapshot()
                peakRSS = max(peakRSS, snap.processRSS_MB)
                if snap.mlxCacheMemory_MB > 3072.0 {
                    Memory.clearCache()
                }
            }

            var ckptStatus = "none"
            if sessionSteps % validationEverySteps == 0 {
                let prevBest = bestValNLL
                let valRes = evaluateBilingualValidation()
                if let root = checkpointRootDir, valRes.combinedNLL <= prevBest {
                    if let saved = try? saveAtomicCheckpoint(rootDir: root, category: .bestValidation, currentLR: lr) {
                        bestSavedPath = saved.path
                        ckptStatus = "saved_best_validation"
                    }
                }
            }

            if let root = checkpointRootDir, sessionSteps % checkpointEverySteps == 0 {
                if let saved = try? saveAtomicCheckpoint(rootDir: root, category: .latest, currentLR: lr) {
                    latestSavedPath = saved.path
                    if ckptStatus == "none" { ckptStatus = "saved_latest" }
                }
            }

            if let root = checkpointRootDir, sessionSteps % historicalEverySteps == 0 {
                _ = try? saveAtomicCheckpoint(rootDir: root, category: .historical, currentLR: lr)
            }

            if sessionSteps % logEverySteps == 0 || sessionSteps == 1 {
                let nowWall = Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9
                let activeSec = (sumFwdBwdMs + sumOptMs) / 1000.0
                let effBs = nowWall > 0 ? (Double(sessionBytes) / nowWall) : 0.0
                let gpuBs = activeSec > 0 ? (Double(sessionBytes) / activeSec) : 0.0
                let mem = PFHardwareResourceMonitor.captureSnapshot()
                peakRSS = max(peakRSS, mem.processRSS_MB)
                let valBPB = latestValNLL / Float(log(2.0))
                let valPPL = exp(min(12.0, latestValNLL))

                let telem = Phase26TelemetryLine(
                    timestamp: ISO8601DateFormatter().string(from: Date()),
                    elapsedWallSeconds: nowWall,
                    remainingSeconds: max(0.0, maxDurationSeconds - nowWall),
                    globalStep: globalStep,
                    sessionSteps: sessionSteps,
                    cumulativeSupervisedBytes: cumulativeSupervisedBytes,
                    sessionSupervisedBytes: sessionBytes,
                    uniqueExposedBytes: scheduler.uniqueExposedBytes,
                    corpusEpoch: scheduler.globalEpoch,
                    currentLanguage: scheduler.lastBatchLanguage,
                    currentDomain: scheduler.lastBatchDomain,
                    currentBatchTrainNLL: batchLoss,
                    movingAverageTrainNLL: movingAvgTrainNLL,
                    validationNLL: latestValNLL,
                    englishValidationNLL: latestENValNLL,
                    turkishValidationNLL: latestTRValNLL,
                    validationBPB: valBPB,
                    validationPerplexity: valPPL,
                    effectiveThroughputBs: effBs,
                    activeGPUThroughputBs: gpuBs,
                    gradientNorm: gNorm,
                    learningRate: lr,
                    processRSS_MB: mem.processRSS_MB,
                    mlxActiveMB: mem.mlxActiveMemory_MB,
                    mlxCacheMB: mem.mlxCacheMemory_MB,
                    checkpointStatus: ckptStatus
                )
                if let jURL = jsonlURL, let jData = try? JSONEncoder().encode(telem) {
                    appendLine(to: jURL, data: jData + Data([0x0A]))
                }
                if let hURL = humanLogURL {
                    let msg = String(format: "[%@] Step %d (+%d) | BatchNLL %.4f | AvgNLL %.4f | Val %.4f (EN %.4f, TR %.4f, BPB %.3f) | Eff %.0f B/s (GPU %.0f B/s) | RSS %.0f MB (MLX %.0f MB)\n",
                                     telem.timestamp, globalStep, sessionSteps, batchLoss, movingAvgTrainNLL,
                                     latestValNLL, latestENValNLL, latestTRValNLL, valBPB,
                                     effBs, gpuBs, mem.processRSS_MB, mem.mlxActiveMemory_MB)
                    appendLine(to: hURL, data: Data(msg.utf8))
                }
            }
        }

        let finalWall = Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9
        accumulatedDurationSeconds += finalWall
        let finalVal = evaluateBilingualValidation()
        let finalLR = scheduledLearningRate(sessionStep: sessionSteps)

        let wasSignal = shutdownController.isShutdownRequested
        if let root = checkpointRootDir {
            if wasSignal {
                if let saved = try? saveAtomicCheckpoint(rootDir: root, category: .gracefulShutdown, currentLR: finalLR) {
                    latestSavedPath = saved.path
                }
            }
            if let saved = try? saveAtomicCheckpoint(rootDir: root, category: .latest, currentLR: finalLR) {
                latestSavedPath = saved.path
            }
            let bestWeightsAlreadyOnDisk = FileManager.default.fileExists(atPath: root.appendingPathComponent("best_validation/weights.bin").path)
            if !bestWeightsAlreadyOnDisk || (finalVal.combinedNLL <= bestValNLL && finalVal.combinedNLL <= prevBestAtSessionStart) {
                if let saved = try? saveAtomicCheckpoint(rootDir: root, category: .bestValidation, currentLR: finalLR) {
                    bestSavedPath = saved.path
                }
            } else if bestWeightsAlreadyOnDisk {
                bestSavedPath = root.appendingPathComponent("best_validation").path
            }
        }

        let activeSec = (sumFwdBwdMs + sumOptMs) / 1000.0
        let memFinal = PFHardwareResourceMonitor.captureSnapshot()
        let resolvedMem = HardwareMemorySnapshot(
            processRSS_MB: max(peakRSS, memFinal.processRSS_MB),
            mlxActiveMemory_MB: memFinal.mlxActiveMemory_MB,
            mlxCacheMemory_MB: memFinal.mlxCacheMemory_MB,
            mlxPeakMemory_MB: memFinal.mlxPeakMemory_MB,
            thermalState: memFinal.thermalState
        )

        return Phase26TrainingRunResult(
            architecture: model.architectureIdentifier,
            parameterCount: model.parameterCount,
            migrationMode: migrationMode,
            batchSize: batchSize,
            chunkSize: chunkSize,
            metalScanEnabled: model.memoryV6.useAcceleratedMetalKernels,
            startStep: startStep,
            endStep: globalStep,
            sessionSteps: sessionSteps,
            sessionSupervisedBytes: sessionBytes,
            cumulativeSupervisedBytes: cumulativeSupervisedBytes,
            uniqueExposedBytes: scheduler.uniqueExposedBytes,
            wallClockSeconds: finalWall,
            activeGPUSeconds: activeSec,
            meanForwardBackwardMs: sumFwdBwdMs / Double(max(1, sessionSteps)),
            meanOptimizerMs: sumOptMs / Double(max(1, sessionSteps)),
            effectiveThroughputBs: finalWall > 0 ? (Double(sessionBytes) / finalWall) : 0.0,
            activeGPUThroughputBs: activeSec > 0 ? (Double(sessionBytes) / activeSec) : 0.0,
            initialBatchTrainNLL: initialBatchLoss,
            finalMovingAvgTrainNLL: movingAvgTrainNLL,
            initialValNLL: initVal.combinedNLL,
            finalValNLL: finalVal.combinedNLL,
            bestValNLL: bestValNLL,
            englishValNLL: finalVal.enNLL,
            turkishValNLL: finalVal.trNLL,
            finalValBPB: finalVal.combinedNLL / Float(log(2.0)),
            finalValPerplexity: exp(min(12.0, finalVal.combinedNLL)),
            meanGradNorm: sumGradNorm / Float(max(1, sessionSteps)),
            memorySnapshot: resolvedMem,
            numericalAnomalies: numericalAnomalies,
            gracefulShutdownTriggered: wasSignal,
            latestCheckpointDir: latestSavedPath,
            bestCheckpointDir: bestSavedPath
        )
    }

    private func appendLine(to url: URL, data: Data) {
        let fm = FileManager.default
        if !fm.fileExists(atPath: url.path) {
            try? data.write(to: url)
        } else if let fh = try? FileHandle(forWritingTo: url) {
            defer { try? fh.close() }
            _ = try? fh.seekToEnd()
            try? fh.write(contentsOf: data)
        }
    }
}
