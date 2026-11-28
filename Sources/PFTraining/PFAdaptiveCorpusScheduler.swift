import Foundation
import PFCore
import PFByteEngine

/// Experimental mixture configuration for balanced bilingual & multi-domain neural learning.
public struct CorpusMixtureConfiguration: Codable, Sendable {
    public var englishWeight: Double
    public var turkishWeight: Double
    public var domainWeights: [String: Double]
    public var randomSeed: UInt64

    /// Default Phase 25 experimental balanced distribution:
    /// 25% General, 20% Dialogue, 15% Literature, 15% Scientific, 15% Technical, 10% Mathematics,
    /// and 50% English / 50% Turkish language target balance.
    public init(
        englishWeight: Double = 0.50,
        turkishWeight: Double = 0.50,
        domainWeights: [String: Double] = [
            Phase25KnowledgeDomain.general.rawValue: 0.25,
            Phase25KnowledgeDomain.dialogue.rawValue: 0.20,
            Phase25KnowledgeDomain.literature.rawValue: 0.15,
            Phase25KnowledgeDomain.scientific.rawValue: 0.15,
            Phase25KnowledgeDomain.technical.rawValue: 0.15,
            Phase25KnowledgeDomain.mathematics.rawValue: 0.10
        ],
        randomSeed: UInt64 = 25001
    ) {
        self.englishWeight = englishWeight
        self.turkishWeight = turkishWeight
        self.domainWeights = domainWeights
        self.randomSeed = randomSeed
    }
}

/// Complete serializable cursor & exposure state for PFAdaptiveCorpusScheduler.
public struct AdaptiveSchedulerSnapshot: Codable, Sendable {
    public struct LaneCursor: Codable, Sendable {
        public var bucketKey: String
        public var docIndexInBucket: Int
        public var byteOffset: Int
        public var activeDocID: String
    }

    public let mixture: CorpusMixtureConfiguration
    public let rngState: UInt64
    public let shuffledBucketDocIDs: [String: [String]]
    public let bucketNextDocPointer: [String: Int]
    public let bucketEpochs: [String: Int]
    public let laneCursors: [LaneCursor]
    public let cumulativeBytesByBucket: [String: Int]
    public let cumulativeSupervisedBytes: Int
    public let uniqueExposedDocIDs: [String]
    public let uniqueExposedBytes: Int
    public let globalEpochCount: Int
}

/// PFAdaptiveCorpusScheduler: Native Swift Balanced Bilingual & Multi-Domain Streaming Scheduler.
/// Prevents prolonged domain specialization (e.g. consecutive man-page overfitting) via
/// deterministic deficit-weighted mixture scheduling across (language, domain) buckets,
/// while strictly preserving sequential byte order within each document and injecting
/// `<DOC_RESET>` (258) at every document boundary.
public final class PFAdaptiveCorpusScheduler: @unchecked Sendable {
    public let baseDirectory: URL
    public private(set) var mixture: CorpusMixtureConfiguration
    public let allRecords: [Phase25DocumentRecord]

    private var recordsByID: [String: Phase25DocumentRecord] = [:]
    private var trainBuckets: [String: [String]] = [:] // key: "en_general", etc. -> shuffled doc IDs
    private var bucketTargetShares: [String: Double] = [:]
    private var bucketDocPointers: [String: Int] = [:]
    private var bucketEpochs: [String: Int] = [:]
    private var cumulativeBytesByBucket: [String: Int] = [:]

    private var rngState: UInt64
    private var laneCursors: [AdaptiveSchedulerSnapshot.LaneCursor] = []
    private var docCache: [String: [UInt8]] = [:] // Bounded LRU-style cache of active documents

    public private(set) var cumulativeSupervisedBytes: Int = 0
    private var uniqueExposedSet: Set<String> = []
    public private(set) var uniqueExposedBytes: Int = 0
    public private(set) var globalEpochCount: Int = 0

    public init(
        baseDirectory: URL = URL(fileURLWithPath: "Datasets/corpus_phase25"),
        records: [Phase25DocumentRecord],
        mixture: CorpusMixtureConfiguration = CorpusMixtureConfiguration(),
        numParallelLanes: Int = 4
    ) {
        self.baseDirectory = baseDirectory
        self.allRecords = records
        self.mixture = mixture
        self.rngState = mixture.randomSeed

        for r in records {
            recordsByID[r.id] = r
        }

        // Group train documents into (language, domain) buckets
        var grouped: [String: [String]] = [:]
        for r in records where r.partition == .train {
            let key = "\(r.language)_\(r.domain.rawValue)"
            grouped[key, default: []].append(r.id)
        }

        // Deterministically shuffle each bucket
        for key in grouped.keys.sorted() {
            var ids = grouped[key]!
            shuffleDeterministically(&ids)
            trainBuckets[key] = ids
            bucketDocPointers[key] = 0
            bucketEpochs[key] = 0
            cumulativeBytesByBucket[key] = 0
        }

        recomputeTargetShares()
        initializeLanes(count: max(1, numParallelLanes))
    }

    private func nextRandomUInt64() -> UInt64 {
        rngState &+= 0x9e3779b97f4a7c15
        var z = rngState
        z = (z ^ (z &>> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z &>> 27)) &* 0x94d049bb133111eb
        return z ^ (z &>> 31)
    }

    private func shuffleDeterministically(_ array: inout [String]) {
        guard array.count > 1 else { return }
        for i in stride(from: array.count - 1, to: 0, by: -1) {
            let j = Int(nextRandomUInt64() % UInt64(i + 1))
            array.swapAt(i, j)
        }
    }

    private func recomputeTargetShares() {
        var rawShares: [String: Double] = [:]
        var sumShares: Double = 0.0
        for key in trainBuckets.keys {
            guard !(trainBuckets[key]?.isEmpty ?? true) else { continue }
            let parts = key.split(separator: "_", maxSplits: 1)
            let lang = String(parts[0])
            let dom = parts.count > 1 ? String(parts[1]) : "general"
            let langW = (lang == "tr") ? mixture.turkishWeight : mixture.englishWeight
            let domW = mixture.domainWeights[dom] ?? 0.15
            let w = max(0.001, langW * domW)
            rawShares[key] = w
            sumShares += w
        }
        bucketTargetShares.removeAll()
        for (k, w) in rawShares {
            bucketTargetShares[k] = sumShares > 0 ? (w / sumShares) : (1.0 / Double(max(1, rawShares.count)))
        }
    }

    public func updateMixture(_ newMixture: CorpusMixtureConfiguration) {
        self.mixture = newMixture
        recomputeTargetShares()
    }

    /// Selects the next bucket with largest deficit `(targetShare - actualByteShare)` to guarantee
    /// smooth, balanced bilingual and multi-domain exposure at every stage of training!
    private func selectNextDeficitBucket() -> String {
        let keys = bucketTargetShares.keys.sorted()
        guard !keys.isEmpty else { return "" }

        let totalStreamed = Double(max(1, cumulativeSupervisedBytes))
        var bestKey = keys[0]
        var bestDeficit = -Double.infinity

        for k in keys {
            let target = bucketTargetShares[k] ?? 0.0
            let actual = Double(cumulativeBytesByBucket[k] ?? 0) / totalStreamed
            // Small deterministic jitter breaks ties cleanly
            let jitter = Double(nextRandomUInt64() % 1000) * 1e-7
            let deficit = (target - actual) + jitter
            if deficit > bestDeficit {
                bestDeficit = deficit
                bestKey = k
            }
        }
        return bestKey
    }

    private func popNextDocFromBucket(_ bucketKey: String) -> (docID: String, idxInBucket: Int) {
        guard var ids = trainBuckets[bucketKey], !ids.isEmpty else {
            return ("", 0)
        }
        var ptr = bucketDocPointers[bucketKey] ?? 0
        if ptr >= ids.count {
            shuffleDeterministically(&ids)
            trainBuckets[bucketKey] = ids
            ptr = 0
            let ep = (bucketEpochs[bucketKey] ?? 0) + 1
            bucketEpochs[bucketKey] = ep
            globalEpochCount = bucketEpochs.values.min() ?? 0
        }
        let docID = ids[ptr]
        bucketDocPointers[bucketKey] = ptr + 1

        if !uniqueExposedSet.contains(docID), let rec = recordsByID[docID] {
            uniqueExposedSet.insert(docID)
            uniqueExposedBytes += rec.cleanedByteCount
        }
        return (docID, ptr)
    }

    private func initializeLanes(count: Int) {
        laneCursors.removeAll()
        for _ in 0..<count {
            let bKey = selectNextDeficitBucket()
            let (dID, idx) = popNextDocFromBucket(bKey)
            laneCursors.append(AdaptiveSchedulerSnapshot.LaneCursor(
                bucketKey: bKey,
                docIndexInBucket: idx,
                byteOffset: 0,
                activeDocID: dID
            ))
        }
    }

    private func loadDocBytes(_ docID: String) -> [UInt8] {
        if let cached = docCache[docID] { return cached }
        guard let rec = recordsByID[docID] else { return Array("PFRealTime fallback text.\n".utf8) }
        let url = baseDirectory.appendingPathComponent(rec.relativeFilePath)
        if let data = try? Data(contentsOf: url), !data.isEmpty {
            let bytes = Array(data)
            if docCache.count > 64 {
                docCache.removeAll(keepingCapacity: true)
            }
            docCache[docID] = bytes
            return bytes
        }
        return Array("PFRealTime empty document.\n".utf8)
    }

    /// Streams a multi-lane batch `[batchSize, sequenceLength]` of continuous sequential document bytes
    /// with `<DOC_RESET>` (258) injected cleanly at every document transition!
    public func nextTrainBatch(batchSize: Int, sequenceLength: Int) -> (tokens: [[Int32]], isBatchStart: Bool) {
        while laneCursors.count < batchSize {
            let bKey = selectNextDeficitBucket()
            let (dID, idx) = popNextDocFromBucket(bKey)
            laneCursors.append(AdaptiveSchedulerSnapshot.LaneCursor(
                bucketKey: bKey, docIndexInBucket: idx, byteOffset: 0, activeDocID: dID
            ))
        }

        let isInitial = (cumulativeSupervisedBytes == 0)
        var batch: [[Int32]] = []
        batch.reserveCapacity(batchSize)

        for lane in 0..<batchSize {
            var cursor = laneCursors[lane]
            var row: [Int32] = []
            row.reserveCapacity(sequenceLength)

            while row.count < sequenceLength {
                if cursor.activeDocID.isEmpty {
                    let bKey = selectNextDeficitBucket()
                    let (dID, idx) = popNextDocFromBucket(bKey)
                    cursor = AdaptiveSchedulerSnapshot.LaneCursor(bucketKey: bKey, docIndexInBucket: idx, byteOffset: 0, activeDocID: dID)
                    if dID.isEmpty {
                        row.append(Int32(32))
                        continue
                    }
                }

                let bytes = loadDocBytes(cursor.activeDocID)
                let rem = bytes.count - cursor.byteOffset
                let need = sequenceLength - row.count

                if rem > 0 {
                    let take = min(rem, need)
                    for i in 0..<take {
                        row.append(Int32(bytes[cursor.byteOffset + i]))
                    }
                    cursor.byteOffset += take
                    cumulativeSupervisedBytes += take
                    cumulativeBytesByBucket[cursor.bucketKey, default: 0] += take
                }

                if cursor.byteOffset >= bytes.count {
                    if row.count < sequenceLength {
                        row.append(Int32(ByteEncoder.resetTokenId))
                    }
                    let nextKey = selectNextDeficitBucket()
                    let (nextID, nextIdx) = popNextDocFromBucket(nextKey)
                    cursor = AdaptiveSchedulerSnapshot.LaneCursor(
                        bucketKey: nextKey,
                        docIndexInBucket: nextIdx,
                        byteOffset: 0,
                        activeDocID: nextID
                    )
                }
            }

            laneCursors[lane] = cursor
            batch.append(row)
        }

        return (batch, isInitial)
    }

    // MARK: - Validation & Test Partition Accessors (Overall, Language-Specific, and 8 Domain Partitions)

    public func getPartitionTokens(
        partition: CorpusPartition,
        language: String? = nil,
        evalSubPartition: String? = nil,
        maxBytes: Int = 24_000
    ) -> [Int] {
        var out: [Int] = []
        out.reserveCapacity(min(maxBytes, 32_768))

        let matching = allRecords.filter { rec in
            guard rec.partition == partition else { return false }
            if let l = language, rec.language != l { return false }
            if let sub = evalSubPartition, rec.evalSubPartition != sub { return false }
            return true
        }

        for rec in matching {
            let url = baseDirectory.appendingPathComponent(rec.relativeFilePath)
            guard let data = try? Data(contentsOf: url) else { continue }
            for b in data {
                out.append(Int(b))
                if out.count >= maxBytes { return out }
            }
            out.append(ByteEncoder.resetTokenId)
            if out.count >= maxBytes { return out }
        }
        return out
    }

    public func actualStreamedDistribution() -> (englishShare: Double, turkishShare: Double, domainShares: [String: Double]) {
        let total = Double(max(1, cumulativeSupervisedBytes))
        var en: Int = 0
        var tr: Int = 0
        var doms: [String: Int] = [:]
        for (key, count) in cumulativeBytesByBucket {
            let parts = key.split(separator: "_", maxSplits: 1)
            let lang = String(parts[0])
            let dom = parts.count > 1 ? String(parts[1]) : "general"
            if lang == "tr" { tr += count } else { en += count }
            doms[dom, default: 0] += count
        }
        var domShares: [String: Double] = [:]
        for (d, c) in doms { domShares[d] = Double(c) / total }
        return (Double(en) / total, Double(tr) / total, domShares)
    }

    // MARK: - Complete Snapshot Serialization & Restoration

    public func exportSnapshot() -> AdaptiveSchedulerSnapshot {
        AdaptiveSchedulerSnapshot(
            mixture: mixture,
            rngState: rngState,
            shuffledBucketDocIDs: trainBuckets,
            bucketNextDocPointer: bucketDocPointers,
            bucketEpochs: bucketEpochs,
            laneCursors: laneCursors,
            cumulativeBytesByBucket: cumulativeBytesByBucket,
            cumulativeSupervisedBytes: cumulativeSupervisedBytes,
            uniqueExposedDocIDs: Array(uniqueExposedSet).sorted(),
            uniqueExposedBytes: uniqueExposedBytes,
            globalEpochCount: globalEpochCount
        )
    }

    public func restoreSnapshot(_ snap: AdaptiveSchedulerSnapshot) {
        self.mixture = snap.mixture
        self.rngState = snap.rngState
        for (k, v) in snap.shuffledBucketDocIDs where trainBuckets[k] != nil {
            trainBuckets[k] = v
        }
        self.bucketDocPointers = snap.bucketNextDocPointer
        self.bucketEpochs = snap.bucketEpochs
        self.laneCursors = snap.laneCursors
        self.cumulativeBytesByBucket = snap.cumulativeBytesByBucket
        self.cumulativeSupervisedBytes = snap.cumulativeSupervisedBytes
        self.uniqueExposedSet = Set(snap.uniqueExposedDocIDs)
        self.uniqueExposedBytes = snap.uniqueExposedBytes
        self.globalEpochCount = snap.globalEpochCount
        recomputeTargetShares()
    }
}
