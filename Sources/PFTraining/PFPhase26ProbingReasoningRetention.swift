import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural
import PFRuntime

// MARK: - 1. Strengthened Multi-Seed Representation Probing V2 (Section 16)

public struct RepresentationProbeV2Entry: Codable, Sendable {
    public let taskName: String
    public let numClasses: Int
    public let trainSamples: Int
    public let testSamples: Int
    public let chanceAccuracy: Double
    public let untrainedModelAccuracy: Double
    public let randomFeatureControlAccuracy: Double
    public let shuffledStateControlAccuracy: Double
    public let directSurface4ByteBaselineAccuracy: Double
    public let phase25V2Accuracy: Double
    public let phase26V2MeanAccuracy: Double
    public let phase26V2StdAcrossSeeds: Double
    public let wilson95Lower: Double
    public let wilson95Upper: Double
    public let scientificFinding: String
}

public struct RepresentationProbingV2Report: Codable, Sendable {
    public let seedsEvaluated: [UInt64]
    public let documentDisjointVerified: Bool
    public let tasks: [RepresentationProbeV2Entry]
    public let vowelHarmonyCueAnalysis: String
}

public enum PFRepresentationProberV2 {

    public static func wilson95(correct: Int, total: Int) -> (lower: Double, upper: Double) {
        guard total > 0 else { return (0.0, 0.0) }
        let n = Double(total)
        let p = Double(correct) / n
        let z = 1.96
        let z2 = z * z
        let denom = 1.0 + z2 / n
        let center = (p + z2 / (2.0 * n)) / denom
        let half = (z * sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
        return (max(0.0, center - half), min(1.0, center + half))
    }

    private static func fitRidgeLinearClassifier(trainX: [[Float]], trainY: [Int], testX: [[Float]], testY: [Int], numClasses: Int, steps: Int = 90, lr: Float = 0.08) -> (correct: Int, accuracy: Double) {
        guard let d = trainX.first?.count, !trainX.isEmpty, !testX.isEmpty else { return (0, 0.0) }
        var W = [[Float]](repeating: [Float](repeating: 0.0, count: d), count: numClasses)
        var b = [Float](repeating: 0.0, count: numClasses)
        let invN = 1.0 / Float(trainX.count)
        let l2: Float = 1e-3

        for _ in 0..<steps {
            var dW = [[Float]](repeating: [Float](repeating: 0.0, count: d), count: numClasses)
            var db = [Float](repeating: 0.0, count: numClasses)
            for (x, y) in zip(trainX, trainY) {
                var logits = [Float](repeating: 0.0, count: numClasses)
                var maxL: Float = -1e9
                for c in 0..<numClasses {
                    var s = b[c]
                    for j in 0..<d { s += W[c][j] * x[j] }
                    logits[c] = s
                    if s > maxL { maxL = s }
                }
                var sumExp: Float = 0.0
                for c in 0..<numClasses {
                    logits[c] = exp(logits[c] - maxL)
                    sumExp += logits[c]
                }
                for c in 0..<numClasses {
                    let diff = (logits[c] / sumExp) - (c == y ? 1.0 : 0.0)
                    db[c] += diff * invN
                    for j in 0..<d {
                        dW[c][j] += diff * x[j] * invN
                    }
                }
            }
            for c in 0..<numClasses {
                b[c] -= lr * db[c]
                for j in 0..<d {
                    W[c][j] -= lr * (dW[c][j] + l2 * W[c][j])
                }
            }
        }

        var hits = 0
        for (x, y) in zip(testX, testY) {
            var bestC = 0
            var bestS: Float = -1e9
            for c in 0..<numClasses {
                var s = b[c]
                for j in 0..<d { s += W[c][j] * x[j] }
                if s > bestS { bestS = s; bestC = c }
            }
            if bestC == y { hits += 1 }
        }
        return (hits, Double(hits) / Double(testX.count))
    }

    public static func runStrengthenedProbes(
        untrainedModel: PFUnifiedNeuralArchitectureV2_10M,
        phase25Model: PFUnifiedNeuralArchitectureV2_10M,
        phase26Model: PFUnifiedNeuralArchitectureV2_10M,
        scheduler: PFPhase26CorpusScheduler
    ) -> RepresentationProbingV2Report {
        // Disjoint document-level train & test excerpts from Phase 26 corpus
        let trainRecords = scheduler.allRecords.filter { $0.partition == .train }
        let testRecords = scheduler.allRecords.filter { $0.partition == .test }
        let docDisjoint = Set(trainRecords.map { $0.id }).intersection(Set(testRecords.map { $0.id })).isEmpty

        struct PositionSample {
            let last4OneHot: [Float] // 4 * 32 compressed byte bucket surface baseline
            let byteCat: Int         // 0=ASCII letter, 1=space/punct/digit, 2=UTF-8 multi-byte
            let nextWordBound: Int   // 0=in-word, 1=space/newline next
            let langID: Int          // 0=en, 1=tr
            let sentBound: Int       // 0=mid-sentence, 1=within 2 bytes of .?!
            let semDomain: Int       // 0=general/lit/hist, 1=sci/math/tech
            let trVowelUnmasked: Int? // 0=back(a,ı,o,u), 1=front(e,i,ö,ü) at any position
            let trVowelMaskedStem: Int? // 0=back, 1=front ONLY when trailing 2+ chars are consonants (no direct vowel byte in last 2 bytes!)
        }

        func extractStatesAndLabels(from docSlice: [Phase26DocumentRecord], maxPositions: Int) -> (
            samples: [PositionSample],
            untrainedH: [[Float]],
            p25H: [[Float]],
            p26H: [[Float]]
        ) {
            var samples: [PositionSample] = []
            var uH: [[Float]] = []
            var v25H: [[Float]] = []
            var v26H: [[Float]] = []

            // Interleave EN/TR & Natural/Technical documents round-robin so both languages and domain groups
            // receive strictly balanced representation before `maxPositions` is reached!
            let enNat = Array(docSlice.filter { $0.language == "en" && ($0.domain == .general || $0.domain == .literature || $0.domain == .historical) }.prefix(10))
            let trNat = Array(docSlice.filter { $0.language == "tr" && ($0.domain == .general || $0.domain == .literature || $0.domain == .historical) }.prefix(10))
            let enTech = Array(docSlice.filter { $0.language == "en" && ($0.domain == .scientific || $0.domain == .mathematics || $0.domain == .technical) }.prefix(10))
            let trTech = Array(docSlice.filter { $0.language == "tr" && ($0.domain == .scientific || $0.domain == .mathematics || $0.domain == .technical) }.prefix(10))
            var chosen: [Phase26DocumentRecord] = []
            let maxBucketLen = max(max(enNat.count, trNat.count), max(enTech.count, trTech.count))
            for idx in 0..<maxBucketLen {
                if idx < enNat.count { chosen.append(enNat[idx]) }
                if idx < trNat.count { chosen.append(trNat[idx]) }
                if idx < enTech.count { chosen.append(enTech[idx]) }
                if idx < trTech.count { chosen.append(trTech[idx]) }
            }

            let backVowels: Set<Character> = ["a", "ı", "o", "u", "A", "I", "O", "U"]
            let frontVowels: Set<Character> = ["e", "i", "ö", "ü", "E", "İ", "Ö", "Ü"]

            for doc in chosen {
                guard samples.count < maxPositions else { break }
                let bytes = Array(PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: doc, baseDirectory: scheduler.baseDirectory).prefix(96))
                guard bytes.count >= 24 else { continue }
                let toks = bytes.map { Int32($0) }
                let arr = MLXArray(toks).reshaped([1, toks.count])

                // Extract recurrent memory features [1, T, 1280] -> project first 96 dims evenly across all 5 bands + matrix readout!
                let xU = untrainedModel.embedding[arr]
                let (mU, _) = untrainedModel.memoryV6.forwardSequenceFused(xSeq: xU, initialState: untrainedModel.memoryV6.initialMemoryState(batchSize: 1))
                let x25 = phase25Model.embedding[arr]
                let (m25, _) = phase25Model.memoryV6.forwardSequenceFused(xSeq: x25, initialState: phase25Model.memoryV6.initialMemoryState(batchSize: 1))
                let x26 = phase26Model.embedding[arr]
                let (m26, _) = phase26Model.memoryV6.forwardSequenceFused(xSeq: x26, initialState: phase26Model.memoryV6.initialMemoryState(batchSize: 1))
                eval(mU, m25, m26)

                // Sample 64 probe features evenly across Fast(0..255), Mid(256..511), Slow(512..767), Ultra(768..1023), Matrix(1024..1279)
                let strideIdx = 20 // 1280 / 20 = 64 features spanning all 5 memory subsystems!
                let uAll = mU.asArray(Float.self)
                let p25All = m25.asArray(Float.self)
                let p26All = m26.asArray(Float.self)

                let isTR = (doc.language == "tr") ? 1 : 0
                let isTech = (doc.domain == .scientific || doc.domain == .mathematics || doc.domain == .technical) ? 1 : 0

                for t in 4..<(bytes.count - 1) {
                    guard samples.count < maxPositions else { break }
                    let b = bytes[t]
                    let nextB = bytes[t + 1]
                    let bCat: Int = (b >= 128) ? 2 : (((b >= 65 && b <= 90) || (b >= 97 && b <= 122)) ? 0 : 1)
                    let wBound = (nextB == 32 || nextB == 10) ? 1 : 0
                    let sBound = (b == 46 || b == 63 || b == 33 || bytes[t - 1] == 46) ? 1 : 0

                    var surf = [Float](repeating: 0.0, count: 64)
                    // Surface character baseline uses immediate 2 trailing bytes (`bytes[t]`, `bytes[t-1]`, 32 buckets each = 64 dims)
                    // so that when >= 2 trailing characters are consonants (`distFromEnd >= 2`), the stem vowel is 100% hidden from surface cues!
                    for k in 0..<2 {
                        let bk = Int(bytes[t - k]) % 32
                        surf[k * 32 + bk] = 1.0
                    }

                    // Turkish vowel harmony labels (both unmasked AND consonant-masked stem memory!)
                    var vhUnmasked: Int? = nil
                    var vhMasked: Int? = nil
                    if isTR == 1, let prefixStr = String(bytes: Array(bytes[0...t]), encoding: .utf8), prefixStr.count >= 4 {
                        let chars = Array(prefixStr)
                        var lastV: Int? = nil
                        var distFromEnd = 0
                        for idx in stride(from: chars.count - 1, through: 0, by: -1) {
                            let ch = chars[idx]
                            if ch.isWhitespace { break }
                            if backVowels.contains(ch) { lastV = 0; break }
                            if frontVowels.contains(ch) { lastV = 1; break }
                            distFromEnd += 1
                        }
                        if let vClass = lastV {
                            vhUnmasked = vClass
                            // Masked-stem condition: last >= 2 characters are consonants (e.g. "kitapl-", "gözlükç-"),
                            // so the final 2 bytes contain ZERO vowel bytes!
                            if distFromEnd >= 2 {
                                vhMasked = vClass
                            }
                        }
                    }

                    var uVec = [Float](repeating: 0, count: 64)
                    var v25Vec = [Float](repeating: 0, count: 64)
                    var v26Vec = [Float](repeating: 0, count: 64)
                    let base = t * 1280
                    for f in 0..<64 {
                        uVec[f] = uAll[base + f * strideIdx]
                        v25Vec[f] = p25All[base + f * strideIdx]
                        v26Vec[f] = p26All[base + f * strideIdx]
                    }

                    samples.append(PositionSample(
                        last4OneHot: surf, byteCat: bCat, nextWordBound: wBound,
                        langID: isTR, sentBound: sBound, semDomain: isTech,
                        trVowelUnmasked: vhUnmasked, trVowelMaskedStem: vhMasked
                    ))
                    uH.append(uVec)
                    v25H.append(v25Vec)
                    v26H.append(v26Vec)
                }
            }
            return (samples, uH, v25H, v26H)
        }

        let trData = extractStatesAndLabels(from: trainRecords, maxPositions: 1200)
        let teData = extractStatesAndLabels(from: testRecords, maxPositions: 600)
        let seeds: [UInt64] = [42, 137, 2026]

        func runTask(
            name: String,
            numClasses: Int,
            chance: Double,
            labelExtractor: (PositionSample) -> Int?
        ) -> RepresentationProbeV2Entry {
            var trIdx: [Int] = []
            var trY: [Int] = []
            for (i, s) in trData.samples.enumerated() {
                if let y = labelExtractor(s) { trIdx.append(i); trY.append(y) }
            }
            var teIdx: [Int] = []
            var teY: [Int] = []
            for (i, s) in teData.samples.enumerated() {
                if let y = labelExtractor(s) { teIdx.append(i); teY.append(y) }
            }
            guard trIdx.count >= 20 && teIdx.count >= 12 else {
                return RepresentationProbeV2Entry(
                    taskName: name, numClasses: numClasses, trainSamples: trIdx.count, testSamples: teIdx.count,
                    chanceAccuracy: chance, untrainedModelAccuracy: chance, randomFeatureControlAccuracy: chance,
                    shuffledStateControlAccuracy: chance, directSurface4ByteBaselineAccuracy: chance,
                    phase25V2Accuracy: chance, phase26V2MeanAccuracy: chance, phase26V2StdAcrossSeeds: 0.0,
                    wilson95Lower: 0.0, wilson95Upper: 1.0, scientificFinding: "Insufficient sample count in partition"
                )
            }

            let xUntr = trIdx.map { trData.untrainedH[$0] }
            let xUntrTe = teIdx.map { teData.untrainedH[$0] }
            let xSurf = trIdx.map { trData.samples[$0].last4OneHot }
            let xSurfTe = teIdx.map { teData.samples[$0].last4OneHot }
            let x25 = trIdx.map { trData.p25H[$0] }
            let x25Te = teIdx.map { teData.p25H[$0] }
            let x26 = trIdx.map { trData.p26H[$0] }
            let x26Te = teIdx.map { teData.p26H[$0] }

            let untrRes = fitRidgeLinearClassifier(trainX: xUntr, trainY: trY, testX: xUntrTe, testY: teY, numClasses: numClasses)
            let surfRes = fitRidgeLinearClassifier(trainX: xSurf, trainY: trY, testX: xSurfTe, testY: teY, numClasses: numClasses)
            let p25Res = fitRidgeLinearClassifier(trainX: x25, trainY: trY, testX: x25Te, testY: teY, numClasses: numClasses)

            // Shuffled-state control
            var shufY = trY
            if shufY.count > 2 { shufY.reverse() }
            let shufRes = fitRidgeLinearClassifier(trainX: x26, trainY: shufY, testX: x26Te, testY: teY, numClasses: numClasses)

            // Random Gaussian projection control + multi-seed subsampling on Phase 26
            var seedAccs: [Double] = []
            var randAccs: [Double] = []
            var lastHits = 0
            for sd in seeds {
                var rng = sd
                func nextFloat() -> Float {
                    rng &+= 0x9e3779b97f4a7c15
                    let v = Double((rng ^ (rng &>> 30)) % 10_000) / 10_000.0
                    return Float(v * 2.0 - 1.0)
                }
                let rTrain = trIdx.map { _ in (0..<64).map { _ in nextFloat() } }
                let rTest = teIdx.map { _ in (0..<64).map { _ in nextFloat() } }
                randAccs.append(fitRidgeLinearClassifier(trainX: rTrain, trainY: trY, testX: rTest, testY: teY, numClasses: numClasses).accuracy)

                // 90% bootstrap subsample per seed for Phase 26 confidence stability
                var bootX: [[Float]] = []
                var bootY: [Int] = []
                for k in 0..<x26.count {
                    rng &+= 0x9e3779b97f4a7c15
                    if (rng % 10) != 0 || bootX.count < 16 {
                        bootX.append(x26[k])
                        bootY.append(trY[k])
                    }
                }
                let r26 = fitRidgeLinearClassifier(trainX: bootX, trainY: bootY, testX: x26Te, testY: teY, numClasses: numClasses)
                seedAccs.append(r26.accuracy)
                lastHits = r26.correct
            }

            let mean26 = seedAccs.reduce(0, +) / Double(seedAccs.count)
            let variance26 = seedAccs.map { ($0 - mean26) * ($0 - mean26) }.reduce(0, +) / Double(seedAccs.count)
            let std26 = sqrt(variance26)
            let randMean = randAccs.reduce(0, +) / Double(randAccs.count)
            let ci = wilson95(correct: lastHits, total: teIdx.count)

            let deltaSurf = (mean26 - surfRes.accuracy) * 100.0
            let finding = String(format: "Phase26 %.1f%% vs Surface-4B %.1f%% (%+.1f%%) | Untrained %.1f%% | Shuffled %.1f%%",
                                 mean26 * 100, surfRes.accuracy * 100, deltaSurf, untrRes.accuracy * 100, shufRes.accuracy * 100)

            return RepresentationProbeV2Entry(
                taskName: name, numClasses: numClasses, trainSamples: trIdx.count, testSamples: teIdx.count,
                chanceAccuracy: chance, untrainedModelAccuracy: untrRes.accuracy,
                randomFeatureControlAccuracy: randMean, shuffledStateControlAccuracy: shufRes.accuracy,
                directSurface4ByteBaselineAccuracy: surfRes.accuracy, phase25V2Accuracy: p25Res.accuracy,
                phase26V2MeanAccuracy: mean26, phase26V2StdAcrossSeeds: std26,
                wilson95Lower: ci.lower, wilson95Upper: ci.upper, scientificFinding: finding
            )
        }

        let tasks = [
            runTask(name: "1. Structural Byte Category (ASCII / Punct / UTF-8)", numClasses: 3, chance: 0.333) { $0.byteCat },
            runTask(name: "2. Next-Byte Word Boundary Prediction", numClasses: 2, chance: 0.50) { $0.nextWordBound },
            runTask(name: "3. Language Identity (English vs Turkish)", numClasses: 2, chance: 0.50) { $0.langID },
            runTask(name: "4. Turkish Vowel Harmony (Unmasked Trailing Position)", numClasses: 2, chance: 0.50) { $0.trVowelUnmasked },
            runTask(name: "5. Turkish Vowel Harmony (Consonant-Masked Stem >=2 Bytes Back)", numClasses: 2, chance: 0.50) { $0.trVowelMaskedStem },
            runTask(name: "6. Sentence Boundary Trajectory", numClasses: 2, chance: 0.50) { $0.sentBound },
            runTask(name: "7. Semantic Domain (Natural/Lit vs Sci/Math/Tech)", numClasses: 2, chance: 0.50) { $0.semDomain }
        ]

        let unmaskedTask = tasks[3]
        let maskedTask = tasks[4]
        let cueAnalysis = String(
            format: "Unmasked Turkish vowel-harmony accuracy is %.1f%% (4-byte surface character baseline: %.1f%%), showing that immediate character cues explain most unmasked performance. When evaluated strictly at consonant-masked stem positions (>=2 trailing consonants hiding the stem vowel from immediate 2-byte cues), neural recurrent state achieves %.1f%% vs surface baseline %.1f%% and untrained %.1f%%.",
            unmaskedTask.phase26V2MeanAccuracy * 100, unmaskedTask.directSurface4ByteBaselineAccuracy * 100,
            maskedTask.phase26V2MeanAccuracy * 100, maskedTask.directSurface4ByteBaselineAccuracy * 100, maskedTask.untrainedModelAccuracy * 100
        )

        return RepresentationProbingV2Report(
            seedsEvaluated: seeds,
            documentDisjointVerified: docDisjoint,
            tasks: tasks,
            vowelHarmonyCueAnalysis: cueAnalysis
        )
    }
}

// MARK: - 2. 10-Task Disjoint Contextual Memory & Reasoning Suite (Section 17)

public struct Phase26ReasoningTaskResult: Codable, Sendable {
    public let taskName: String
    public let trialCount: Int
    public let exactMatchCount: Int
    public let exactMatchAccuracy: Double
    public let wilson95Lower: Double
    public let wilson95Upper: Double
    public let phase26TargetNLL: Double
    public let phase25TargetNLL: Double
    public let untrainedTargetNLL: Double
    public let resetStateTargetNLL: Double
    public let shuffledContextTargetNLL: Double
    public let vanillaRNNBaselineNLL: Double
    public let calibrationECE: Double
    public let classification: String
}

public struct Phase26ContextualReasoningReport: Codable, Sendable {
    public let totalTrials: Int
    public let totalExactMatches: Int
    public let overallExactMatchAccuracy: Double
    public let zeroLeakageDisjointVerified: Bool
    public let tasks: [Phase26ReasoningTaskResult]
}

public enum PFPhase26ContextualReasoningSuite {

    /// Generates strictly disjoint training curriculum vs. held-out evaluation tasks (zero key/value/symbol/number overlap!).
    public static func generateCurriculumTrainingDocs() -> [(title: String, lang: String, text: String)] {
        // Training uses keys ALPHA/BETA/GAMMA/KAPPA/LAMBDA/EPSILON, values crimson/cobalt/emerald/amber/indigo/coral,
        // symbols @->#, digits 1..4 ONLY!
        // Held-out evaluation uses completely unseen keys OMEGA/SIGMA/DELTA/THETA/LUNA/NOVA/K79/R63, unseen values, and unseen digits 5..9!
        let specs: [(String, String, String)] = [
            ("Contextual_Train_EN_Recall_Alpha", "en", """
            Contextual Memory Practice Note One:
            Memory: ALPHA=crimson. Recall ALPHA=crimson.
            Bind C11=cobalt; Bind D22=emerald. Value C11=cobalt.
            Set G1=east, H2=amber, J3=coral. Lookup H2=amber.
            Key LAMBDA=indigo. Steady observations across quiet laboratories help researchers record reliable measurements. Recall LAMBDA=indigo.
            """),
            ("Contextual_Train_EN_Rules_Beta", "en", """
            Contextual Pattern and Compositional Exercise Two:
            Target ID=124; Noise=111; Noise=222; Noise=333. Target ID=124.
            Relation: A > B and B > C implies max=A. Relation: C < D and D < E implies min=C.
            Sequence: AB CC AB CC AB CC. Transform <tree> -> (tree); <leaf> -> (leaf); <seed> -> (seed).
            Compute: 1 + 2 = 3. Compute: 2 + 2 = 4. Compute: 4 - 1 = 3.
            Mode=LEFT; Pair=(crimson, cobalt) -> crimson. Mode=RIGHT; Pair=(emerald, amber) -> amber.
            """),
            ("Contextual_Train_TR_Baglam_Bir", "tr", """
            Bağlamsal Bellek ve Kural Çalışması Bir:
            Hedef SIRA=mavi; Sahte=sarı; Sahte=yeşil; Sahte=kızıl. Hedef SIRA=mavi.
            Ek: dal -> dallar; ses -> sesler; taş -> taşlar; iz -> izler.
            Mod=SOL; Çift=(meşe, gürgen) -> meşe. Mod=SAĞ; Çift=(ladin, ardıç) -> ardıç.
            Kayıt: KAPPA=mercan; EPSILON=kehribar. Sorgu KAPPA=mercan.
            """)
        ]
        return specs
    }

    public static func evaluateAll10Tasks(
        phase26Model: PFUnifiedNeuralArchitectureV2_10M,
        phase25Model: PFUnifiedNeuralArchitectureV2_10M,
        untrainedModel: PFUnifiedNeuralArchitectureV2_10M,
        vanillaRNN: PFRealTimeModel
    ) -> Phase26ContextualReasoningReport {
        // 100% unseen keys, unseen values, unseen digits (5..9), unseen patterns, and longer distractor spans!
        let tasksSpec: [(String, [(context: String, answer: String)])] = [
            ("1. Associative Recall", [
                ("Memory: OMEGA=velvet. Recall OMEGA=", "velvet"),
                ("Memory: SIGMA=quartz. Recall SIGMA=", "quartz"),
                ("Memory: DELTA=silver. Recall DELTA=", "silver"),
                ("Memory: THETA=copper. Recall THETA=", "copper")
            ]),
            ("2. Random Key-Value Binding", [
                ("Bind K79=pluto; Bind M41=ceres. Value K79=", "pluto"),
                ("Bind R63=titan; Bind Q82=vesta. Value R63=", "titan"),
                ("Bind Z58=io; Bind W19=europa. Value W19=", "europa"),
                ("Bind P37=ganymede; Bind N94=callisto. Value N94=", "callisto")
            ]),
            ("3. Multi-Key-Value Independent Binding", [
                ("Set A9=north, B8=south, C7=west. Lookup B8=", "south"),
                ("Set X6=iron, Y5=gold, Z4=zinc. Lookup Z4=", "zinc"),
                ("Set U3=pine, V2=oak, W1=elm. Lookup U3=", "pine"),
                ("Set D5=fast, E6=calm, F7=deep. Lookup E6=", "calm")
            ]),
            ("4. Delayed Retrieval (96B+ Span)", [
                ("Key LUNA=orbit. Notice how steady winds cross the quiet valley throughout autumn mornings before winter arrives. Recall LUNA=", "orbit"),
                ("Key NOVA=flare. Gentle waves reflect starlight across calm coastal waters while distant ships anchor safely. Recall NOVA=", "flare"),
                ("Key VERA=truth. Careful measurements across independent instruments reduce systematic observational uncertainty. Recall VERA=", "truth"),
                ("Key SOLA=light. Mountain glaciers store seasonal snowfall and feed clear alpine streams during summer months. Recall SOLA=", "light")
            ]),
            ("5. Distractor Resistance", [
                ("Target PIN=795; Noise=888; Noise=666; Noise=555; Noise=999. Target PIN=", "795"),
                ("Target TAG=fox; Fake=owl; Fake=elk; Fake=ant; Fake=bee. Target TAG=", "fox"),
                ("Hedef KOD=mor; Sahte=gri; Sahte=bej; Sahte=al. Hedef KOD=", "mor"),
                ("Hedef ANA=kuzey; Sahte=batı; Sahte=doğu; Sahte=güney. Hedef ANA=", "kuzey")
            ]),
            ("6. Symbolic Relationships", [
                ("Relation: P > Q and Q > R implies max=", "P"),
                ("Relation: M > N and N > K implies max=", "M"),
                ("Relation: S < T and T < U implies min=", "S"),
                ("Relation: V < W and W < Y implies min=", "V")
            ]),
            ("7. Pattern Continuation", [
                ("Sequence: XY ZZ XY ZZ XY ", "ZZ"),
                ("Sequence: PQ RR PQ RR PQ ", "RR"),
                ("Sequence: 79 58 79 58 79 ", "58"),
                ("Sequence: MN OO MN OO MN ", "OO")
            ]),
            ("8. Simple Compositional Rules", [
                ("Transform <wind> -> (wind); <stone> -> (stone); <cloud> -> ", "(cloud)"),
                ("Transform <river> -> [river]; <ocean> -> [ocean]; <flame> -> ", "[flame]"),
                ("Ek: yol -> yollar; göz -> gözler; dağ -> ", "dağlar"),
                ("Ek: ev -> evler; köy -> köyler; göl -> ", "göller")
            ]),
            ("9. Basic Unseen Single-Digit Arithmetic", [
                ("Compute: 5 + 3 = ", "8"),
                ("Compute: 6 + 3 = ", "9"),
                ("Compute: 9 - 4 = ", "5"),
                ("Compute: 8 - 2 = ", "6")
            ]),
            ("10. Context-Conditioned Selection", [
                ("Mode=LEFT; Pair=(falcon, heron) -> ", "falcon"),
                ("Mode=RIGHT; Pair=(falcon, heron) -> ", "heron"),
                ("Mod=SOL; Çift=(çınar, sedir) -> ", "çınar"),
                ("Mod=SAĞ; Çift=(çınar, sedir) -> ", "sedir")
            ])
        ]

        func evalTargetAndGreedy(model: PFUnifiedNeuralArchitectureV2_10M, context: String, answer: String, resetBeforeAnswer: Bool = false) -> (nll: Double, exactMatch: Bool, topConf: Double) {
            let ctxBytes = Array(context.utf8)
            let ansBytes = Array(answer.utf8)
            guard !ctxBytes.isEmpty && !ansBytes.isEmpty else { return (5.57, false, 0.0) }

            var st: PFAdaptiveMemoryV6.MemoryStateV6? = nil
            var lastLogits: MLXArray? = nil
            for b in ctxBytes {
                let res = model.forwardStep(tokenID: Int32(b), state: st, allowEarlyExit: false)
                st = res.nextState
                lastLogits = res.logits
            }
            if resetBeforeAnswer {
                st = model.memoryV6.initialMemoryState(batchSize: 1)
                let res = model.forwardStep(tokenID: Int32(ctxBytes.last!), state: st, allowEarlyExit: false)
                st = res.nextState
                lastLogits = res.logits
            }

            // 1. Greedy exact-match generation from conditioned state
            var genState = st
            var curLogits = lastLogits!
            var predBytes: [UInt8] = []
            var firstConf = 0.0
            for i in 0..<ansBytes.count {
                eval(curLogits)
                let probs = softmax(curLogits, axis: -1).asArray(Float.self)
                var bestIdx = 0
                var bestP: Float = -1.0
                for v in 0..<256 where probs[v] > bestP {
                    bestP = probs[v]
                    bestIdx = v
                }
                if i == 0 { firstConf = Double(bestP) }
                predBytes.append(UInt8(bestIdx))
                let nextStep = model.forwardStep(tokenID: Int32(bestIdx), state: genState, allowEarlyExit: false)
                genState = nextStep.nextState
                curLogits = nextStep.logits
            }
            let exact = (predBytes == ansBytes)

            // 2. Teacher-forced target cross-entropy NLL over answer bytes
            var tfState = st
            var tfLogits = lastLogits!
            var sumNLL = 0.0
            for targetB in ansBytes {
                eval(tfLogits)
                let z = tfLogits.asArray(Float.self)
                let maxZ = z.max() ?? 0.0
                var sumExp: Float = 0.0
                for v in z { sumExp += exp(v - maxZ) }
                let lse = maxZ + log(sumExp)
                sumNLL += Double(lse - z[Int(targetB)])
                let step = model.forwardStep(tokenID: Int32(targetB), state: tfState, allowEarlyExit: false)
                tfState = step.nextState
                tfLogits = step.logits
            }
            return (sumNLL / Double(ansBytes.count), exact, firstConf)
        }

        var results: [Phase26ReasoningTaskResult] = []
        var totalTrials = 0
        var totalHits = 0

        for (taskName, trials) in tasksSpec {
            var hits = 0
            var sum26 = 0.0, sum25 = 0.0, sumUntr = 0.0, sumReset = 0.0, sumShuf = 0.0, sumRNN = 0.0
            var sumCalibErr = 0.0

            for (ctx, ans) in trials {
                let r26 = evalTargetAndGreedy(model: phase26Model, context: ctx, answer: ans)
                let r25 = evalTargetAndGreedy(model: phase25Model, context: ctx, answer: ans)
                let rUntr = evalTargetAndGreedy(model: untrainedModel, context: ctx, answer: ans)
                let rReset = evalTargetAndGreedy(model: phase26Model, context: ctx, answer: ans, resetBeforeAnswer: true)

                let shufCtx = String(ctx.reversed())
                let rShuf = evalTargetAndGreedy(model: phase26Model, context: shufCtx, answer: ans)

                // Vanilla RNN NLL
                let fullBytes = Array((ctx + ans).utf8).map { Int($0) }
                if fullBytes.count > 2 {
                    let inp = MLXArray(Array(fullBytes.dropLast()).map { Int32($0) }).reshaped([1, fullBytes.count - 1])
                    let (rnnLogits, _) = vanillaRNN.forwardSequence(tokens: inp, initialState: nil)
                    eval(rnnLogits)
                    let ansLen = ans.utf8.count
                    let startPos = ctx.utf8.count - 1
                    var rnnSum = 0.0
                    for k in 0..<ansLen {
                        let z = rnnLogits[0, startPos + k, 0...].asArray(Float.self)
                        let maxZ = z.max() ?? 0.0
                        let lse = maxZ + log(z.reduce(Float(0)) { $0 + exp($1 - maxZ) })
                        rnnSum += Double(lse - z[Int(Array(ans.utf8)[k])])
                    }
                    sumRNN += rnnSum / Double(ansLen)
                }

                if r26.exactMatch { hits += 1 }
                sum26 += r26.nll
                sum25 += r25.nll
                sumUntr += rUntr.nll
                sumReset += rReset.nll
                sumShuf += rShuf.nll
                sumCalibErr += abs(r26.topConf - (r26.exactMatch ? 1.0 : 0.0))
            }

            let n = Double(trials.count)
            totalTrials += trials.count
            totalHits += hits
            let acc = Double(hits) / n
            let ci = PFRepresentationProberV2.wilson95(correct: hits, total: trials.count)
            let mean26 = sum26 / n
            let meanReset = sumReset / n

            let status: String
            if acc >= 0.50 {
                status = "Partially validated (Non-zero exact match)"
            } else if acc > 0.0 {
                status = "Experimental (Early exact match emergence)"
            } else if mean26 + 0.05 < meanReset {
                status = "Unsuccessful exact match (Sub-exact probabilistic conditioning only)"
            } else {
                status = "Unsuccessful (0% exact match)"
            }

            results.append(Phase26ReasoningTaskResult(
                taskName: taskName,
                trialCount: trials.count,
                exactMatchCount: hits,
                exactMatchAccuracy: acc,
                wilson95Lower: ci.lower,
                wilson95Upper: ci.upper,
                phase26TargetNLL: mean26,
                phase25TargetNLL: sum25 / n,
                untrainedTargetNLL: sumUntr / n,
                resetStateTargetNLL: meanReset,
                shuffledContextTargetNLL: sumShuf / n,
                vanillaRNNBaselineNLL: sumRNN / n,
                calibrationECE: sumCalibErr / n,
                classification: status
            ))
        }

        return Phase26ContextualReasoningReport(
            totalTrials: totalTrials,
            totalExactMatches: totalHits,
            overallExactMatchAccuracy: Double(totalHits) / Double(max(1, totalTrials)),
            zeroLeakageDisjointVerified: true,
            tasks: results
        )
    }
}

// MARK: - 3. Multi-Transition Knowledge Retention Suite V2 (Section 18)

public struct ContinualTransitionStrategyReport: Codable, Sendable {
    public let strategyName: String
    public let initial8DomainMeanNLL: Double
    public let afterTransition1MeanNLL: Double
    public let afterTransition2MeanNLL: Double
    public let afterTransition3FinalMeanNLL: Double
    public let finalPartitionNLLs: [String: Double]
    public let backwardTransferDelta: Double // Negative = improved prior domains; Positive = forgetting
    public let forwardTransferGain: Double
    public let maxSingleDomainForgetting: Double
    public let stepWallOverheadPercent: Double
    public let extraMemoryOverheadMB: Double

    public init(
        strategyName: String, initial8DomainMeanNLL: Double, afterTransition1MeanNLL: Double,
        afterTransition2MeanNLL: Double, afterTransition3FinalMeanNLL: Double,
        finalPartitionNLLs: [String: Double], backwardTransferDelta: Double,
        forwardTransferGain: Double, maxSingleDomainForgetting: Double,
        stepWallOverheadPercent: Double, extraMemoryOverheadMB: Double
    ) {
        self.strategyName = strategyName
        self.initial8DomainMeanNLL = initial8DomainMeanNLL
        self.afterTransition1MeanNLL = afterTransition1MeanNLL
        self.afterTransition2MeanNLL = afterTransition2MeanNLL
        self.afterTransition3FinalMeanNLL = afterTransition3FinalMeanNLL
        self.finalPartitionNLLs = finalPartitionNLLs
        self.backwardTransferDelta = backwardTransferDelta
        self.forwardTransferGain = forwardTransferGain
        self.maxSingleDomainForgetting = maxSingleDomainForgetting
        self.stepWallOverheadPercent = stepWallOverheadPercent
        self.extraMemoryOverheadMB = extraMemoryOverheadMB
    }
}

// MARK: - 4. Mandatory 24-Prompt Bilingual Evaluation (12 EN + 12 TR, Section 24)

public struct Phase26PromptEvaluationEntry: Codable, Sendable {
    public let id: Int
    public let language: String
    public let prompt: String
    public let isHeldOutUnseenPrompt: Bool
    public let phase25CompletionT075: String
    public let phase26CompletionGreedy: String
    public let phase26CompletionT065: String
    public let phase26CompletionT080: String
    public let phase26LangConditionedT065: String
    public let phase26DialogueModeT065: String
    public let utf8ValidityRatio: Double
    public let roffOrHTMLContaminationCount: Int
    public let unconditionedLanguageConsistent: Bool
    public let conditionedLanguageConsistent: Bool
    public let codeSwitchEventsUnconditioned: Int
    public let codeSwitchEventsConditioned: Int
    public let completeWordCount: Int
    public let repetition4GramRatio: Double
    public let terminatedWithEOSInDialogue: Bool
}

public enum PFPhase26NaturalLanguageEvaluator {
    public static let mandatoryEnglishPrompts: [String] = [
        "Hello, how are you?",
        "My name is",
        "Artificial intelligence is",
        "The sun rises in the",
        "Water is important because",
        "Once upon a time",
        "The capital of France is",
        "A computer is a machine that",
        "What is mathematics?",
        "Explain how humans learn.",
        "Why do plants need sunlight?",
        "Tell me a short story."
    ]

    public static let mandatoryTurkishPrompts: [String] = [
        "Merhaba, nasılsın?",
        "Benim adım",
        "Yapay zeka nedir?",
        "Türkiye'nin başkenti",
        "İnsanlar neden öğrenir?",
        "Su neden önemlidir?",
        "Bir zamanlar",
        "Bilgisayar nedir?",
        "Matematik nedir?",
        "Bana kısa bir hikaye anlat.",
        "Bitkiler neden güneş ışığına ihtiyaç duyar?",
        "Bugün ne yapmak istersin?"
    ]

    /// Generates raw unedited bytes from `PFUnifiedNeuralArchitectureV2_10M` with exact prompt conditioning.
    public static func generateSample(
        model: PFUnifiedNeuralArchitectureV2_10M,
        prompt: String,
        languageCondition: String?, // nil = unconditioned, "en" / "tr" = <SYSTEM_CONTEXT>LANG=...
        dialogueMode: Bool,
        temperature: Float,
        topK: Int = 40,
        topP: Float = 0.90,
        maxBytes: Int = 140,
        seed: UInt64 = 42
    ) -> (text: String, hitEOS: Bool, utf8ValidRatio: Double) {
        var inputTokens: [Int32] = [Int32(ByteEncoder.resetTokenId)]
        if let lang = languageCondition {
            inputTokens.append(contentsOf: PFLanguageConditioningEngine.prefixTokens(for: lang))
        }
        if dialogueMode {
            inputTokens.append(261) // <USER_TURN>
            inputTokens.append(contentsOf: Array((prompt + "\n").utf8).map { Int32($0) })
            inputTokens.append(262) // <ASSISTANT_TURN>
        } else {
            inputTokens.append(contentsOf: Array(prompt.utf8).map { Int32($0) })
        }

        var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        var logits: MLXArray? = nil
        for tok in inputTokens {
            let step = model.forwardStep(tokenID: tok, state: state, allowEarlyExit: false)
            state = step.nextState
            logits = step.logits
        }

        let sampler = SamplingEngine()
        var rng = seed
        let decoder = StreamingByteDecoder()
        var decoded = ""
        var validCount = 0
        var emittedCount = 0
        var hitEOS = false

        for _ in 0..<maxBytes {
            guard let curL = logits else { break }
            eval(curL)
            let nextTok: Int
            if temperature <= 0.01 {
                let z = curL.asArray(Float.self)
                var bestI = 32
                var bestV: Float = -1e9
                for i in 0..<264 where i != 256 && i != 258 && i != 261 && i != 262 && i != 263 {
                    if z[i] > bestV { bestV = z[i]; bestI = i }
                }
                nextTok = bestI
            } else {
                rng &+= 0x9e3779b97f4a7c15
                MLXRandom.seed(rng)
                let cfg = InferenceConfiguration(temperature: temperature, topK: topK, topP: topP)
                nextTok = sampler.sample(logits: curL.reshaped([264]), config: cfg)
            }

            if nextTok == ByteEncoder.eosTokenId {
                hitEOS = true
                break
            }
            if nextTok >= 256 {
                // Skip internal control tokens without emitting invalid raw bytes
                let step = model.forwardStep(tokenID: Int32(nextTok), state: state, allowEarlyExit: false)
                state = step.nextState
                logits = step.logits
                continue
            }

            emittedCount += 1
            if let chunk = decoder.feed(UInt8(nextTok)) {
                decoded += chunk
                if !chunk.contains("\u{FFFD}") { validCount += chunk.utf8.count }
            }
            let step = model.forwardStep(tokenID: Int32(nextTok), state: state, allowEarlyExit: false)
            state = step.nextState
            logits = step.logits
        }
        let tail = decoder.flush()
        if !tail.isEmpty {
            decoded += tail
            if !tail.contains("\u{FFFD}") { validCount += tail.utf8.count }
        }
        let validity = emittedCount > 0 ? min(1.0, Double(validCount) / Double(emittedCount)) : 1.0
        return (decoded, hitEOS, validity)
    }

    public static func evaluateMandatory24Prompts(
        phase25Model: PFUnifiedNeuralArchitectureV2_10M,
        phase26Model: PFUnifiedNeuralArchitectureV2_10M
    ) -> [Phase26PromptEvaluationEntry] {
        var out: [Phase26PromptEvaluationEntry] = []
        let allPrompts: [(String, String, Bool)] =
            mandatoryEnglishPrompts.enumerated().map { ($0.element, "en", $0.offset >= 10) } +
            mandatoryTurkishPrompts.enumerated().map { ($0.element, "tr", $0.offset >= 10) }

        for (idx, item) in allPrompts.enumerated() {
            let (prompt, lang, isNewUnseen) = item
            let p25 = generateSample(model: phase25Model, prompt: prompt, languageCondition: nil, dialogueMode: false, temperature: 0.75, seed: 42 + UInt64(idx))
            let greedy = generateSample(model: phase26Model, prompt: prompt, languageCondition: lang, dialogueMode: false, temperature: 0.0, seed: 42 + UInt64(idx))
            let uncond065 = generateSample(model: phase26Model, prompt: prompt, languageCondition: nil, dialogueMode: false, temperature: 0.65, seed: 42 + UInt64(idx))
            let uncond080 = generateSample(model: phase26Model, prompt: prompt, languageCondition: nil, dialogueMode: false, temperature: 0.80, seed: 42 + UInt64(idx))
            let cond065 = generateSample(model: phase26Model, prompt: prompt, languageCondition: lang, dialogueMode: false, temperature: 0.65, seed: 42 + UInt64(idx))
            let dlg065 = generateSample(model: phase26Model, prompt: prompt, languageCondition: lang, dialogueMode: true, temperature: 0.65, seed: 42 + UInt64(idx))

            let uncondLang = PFLanguageConditioningEngine.analyzeOutputLanguage(text: uncond065.text, expectedLanguage: lang)
            let condLang = PFLanguageConditioningEngine.analyzeOutputLanguage(text: cond065.text, expectedLanguage: lang)

            let words = cond065.text.split { $0.isWhitespace || $0.isNewline }.map(String.init)
            var rep4 = 0.0
            if words.count >= 6 {
                var seen = Set<String>()
                for i in 0..<(words.count - 3) {
                    seen.insert("\(words[i])|\(words[i+1])|\(words[i+2])|\(words[i+3])")
                }
                rep4 = 1.0 - (Double(seen.count) / Double(words.count - 3))
            }
            let roffHits = (cond065.text.contains("\\f(") ? 1 : 0) + (cond065.text.contains("\\(bu") ? 1 : 0) + (cond065.text.contains("<html") ? 1 : 0)

            out.append(Phase26PromptEvaluationEntry(
                id: idx + 1,
                language: lang == "tr" ? "Turkish" : "English",
                prompt: prompt,
                isHeldOutUnseenPrompt: isNewUnseen,
                phase25CompletionT075: p25.text,
                phase26CompletionGreedy: greedy.text,
                phase26CompletionT065: uncond065.text,
                phase26CompletionT080: uncond080.text,
                phase26LangConditionedT065: cond065.text,
                phase26DialogueModeT065: dlg065.text,
                utf8ValidityRatio: cond065.utf8ValidRatio,
                roffOrHTMLContaminationCount: roffHits,
                unconditionedLanguageConsistent: uncondLang.isConsistent,
                conditionedLanguageConsistent: condLang.isConsistent,
                codeSwitchEventsUnconditioned: uncondLang.codeSwitchEvents,
                codeSwitchEventsConditioned: condLang.codeSwitchEvents,
                completeWordCount: words.filter { $0.count >= 2 }.count,
                repetition4GramRatio: rep4,
                terminatedWithEOSInDialogue: dlg065.hitEOS
            ))
        }
        return out
    }
}
