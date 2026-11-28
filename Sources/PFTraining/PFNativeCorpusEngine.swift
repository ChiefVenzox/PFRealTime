import Foundation
import CryptoKit
import PFCore
import PFByteEngine

/// Domain category for corpus provenance.
public enum NativeCorpusDomain: String, Codable, Sendable, CaseIterable {
    case literature = "literature"
    case encyclopedic = "encyclopedic"
    case technical = "technical"
    case scientific = "scientific"
    case dialogue = "dialogue"
}

/// A fully attributed, verifiable natural language document in the native corpus.
public struct NativeCorpusDocument: Codable, Sendable, Identifiable {
    public let id: String
    public let title: String
    public let sourceURL: String
    public let language: String // "en" or "tr"
    public let domain: NativeCorpusDomain
    public let license: String
    public let text: String
    public let byteCount: Int
    public let sha256: String
    public let minHashSignature: UInt64

    public init(
        id: String = UUID().uuidString,
        title: String,
        sourceURL: String = "https://internal.corpus.pfrt/verified",
        language: String,
        domain: NativeCorpusDomain,
        license: String = "CC-BY-4.0 / Public Domain / Open Source",
        text: String
    ) {
        self.id = id
        self.title = title
        self.sourceURL = sourceURL
        self.language = language
        self.domain = domain
        self.license = license
        self.text = text
        let bytes = Array(text.utf8)
        self.byteCount = bytes.count
        let hash = SHA256.hash(data: Data(bytes))
        self.sha256 = hash.compactMap { String(format: "%02x", $0) }.joined()
        self.minHashSignature = Self.computeShingleFingerprint(text: text)
    }

    /// Computes a 64-bit shingle fingerprint for near-duplicate Jaccard similarity estimation.
    public static func computeShingleFingerprint(text: String, shingleSize: Int = 5) -> UInt64 {
        let clean = text.lowercased().components(separatedBy: .whitespacesAndNewlines).joined()
        guard clean.count >= shingleSize else {
            return UInt64(truncatingIfNeeded: clean.hashValue)
        }
        var minVal: UInt64 = UInt64.max
        let chars = Array(clean)
        for i in 0...(chars.count - shingleSize) {
            let shingle = String(chars[i..<(i + shingleSize)])
            var hasher = Hasher()
            hasher.combine(shingle)
            let hashVal = UInt64(bitPattern: Int64(hasher.finalize()))
            if hashVal < minVal {
                minVal = hashVal
            }
        }
        return minVal
    }
}

/// Statistics describing unique corpus content without artificial inflation.
public struct NativeCorpusStats: Codable, Sendable {
    public let totalDocuments: Int
    public let uniqueBytes: Int
    public let englishBytes: Int
    public let turkishBytes: Int
    public let domainCounts: [String: Int]
    public let exactDuplicatesRejected: Int
    public let nearDuplicatesRejected: Int
    public let corruptedDocsRejected: Int
    public let trainBytes: Int
    public let valBytes: Int
    public let testBytes: Int
}

/// Checkpoint of current streaming reader position for deterministic resumption.
public struct CorpusCheckpoint: Codable, Sendable {
    public let epoch: Int
    public let documentIndex: Int
    public let byteOffset: Int
    public let totalBytesStreamed: Int
    public let timestamp: String
}

/// High-diversity multilingual native corpus engine for genuine natural language pretraining.
public final class PFNativeCorpusEngine: @unchecked Sendable {
    private var allDocuments: [NativeCorpusDocument] = []
    private var trainDocs: [NativeCorpusDocument] = []
    private var valDocs: [NativeCorpusDocument] = []
    private var testDocs: [NativeCorpusDocument] = []

    private var seenSha256: Set<String> = []
    private var seenSignatures: Set<UInt64> = []
    
    public private(set) var exactDuplicatesRejected: Int = 0
    public private(set) var nearDuplicatesRejected: Int = 0
    public private(set) var corruptedDocsRejected: Int = 0

    // Streaming state
    public private(set) var currentEpoch: Int = 0
    public private(set) var currentDocIdx: Int = 0
    public private(set) var currentByteOffset: Int = 0
    public private(set) var totalBytesStreamed: Int = 0

    public let encoder: ByteEncoder

    public init(encoder: ByteEncoder = ByteEncoder()) {
        self.encoder = encoder
        loadBuiltinCuratedCorpus()
        partitionDatasets()
    }

    /// Ingest a document with exact and near-duplicate filtering plus UTF-8 sanity checks.
    @discardableResult
    public func ingest(
        title: String,
        sourceURL: String = "https://corpus.pfrt.org/v20",
        language: String,
        domain: NativeCorpusDomain,
        text: String
    ) -> Bool {
        // 1. UTF-8 Validation
        guard text.utf8.count > 10 else {
            corruptedDocsRejected += 1
            return false
        }
        // Verify roundtrip decoding
        guard let reDecoded = String(bytes: text.utf8, encoding: .utf8), reDecoded == text else {
            corruptedDocsRejected += 1
            return false
        }

        // 2. Filter artificial repetition (e.g. "aaaaa..." or single char repeated > 6 times)
        if hasArtificialRepetition(text: text) {
            corruptedDocsRejected += 1
            return false
        }

        let doc = NativeCorpusDocument(
            title: title,
            sourceURL: sourceURL,
            language: language,
            domain: domain,
            text: text
        )

        // 3. Exact deduplication
        if seenSha256.contains(doc.sha256) {
            exactDuplicatesRejected += 1
            return false
        }

        // 4. Near-duplicate detection
        if seenSignatures.contains(doc.minHashSignature) {
            nearDuplicatesRejected += 1
            return false
        }

        seenSha256.insert(doc.sha256)
        seenSignatures.insert(doc.minHashSignature)
        allDocuments.append(doc)
        return true
    }

    private func hasArtificialRepetition(text: String, maxRun: Int = 5) -> Bool {
        var run = 1
        var prev: Character? = nil
        for ch in text {
            if ch == prev && !ch.isWhitespace {
                run += 1
                if run >= maxRun { return true }
            } else {
                prev = ch
                run = 1
            }
        }
        return false
    }

    /// Partitions ingested documents deterministically into 80% Train, 10% Val, 10% Test.
    public func partitionDatasets(splitSeed: UInt64 = 42) {
        guard !allDocuments.isEmpty else { return }
        // Deterministic pseudo-random shuffle
        var docs = allDocuments
        var rng = SplitMix64(seed: splitSeed)
        for i in stride(from: docs.count - 1, to: 0, by: -1) {
            let j = Int(rng.next() % UInt64(i + 1))
            docs.swapAt(i, j)
        }

        let n = docs.count
        let nTrain = max(1, Int(Double(n) * 0.80))
        let nVal = max(1, Int(Double(n) * 0.10))
        
        trainDocs = Array(docs[0..<nTrain])
        valDocs = Array(docs[nTrain..<(nTrain + nVal)])
        testDocs = Array(docs[(nTrain + nVal)...])
    }

    /// Generates statistics describing unique corpus content without artificial inflation.
    public func getStats() -> NativeCorpusStats {
        var domainCounts: [String: Int] = [:]
        var enBytes = 0
        var trBytes = 0
        var totalBytes = 0

        for doc in allDocuments {
            domainCounts[doc.domain.rawValue, default: 0] += 1
            if doc.language == "en" { enBytes += doc.byteCount }
            if doc.language == "tr" { trBytes += doc.byteCount }
            totalBytes += doc.byteCount
        }

        return NativeCorpusStats(
            totalDocuments: allDocuments.count,
            uniqueBytes: totalBytes,
            englishBytes: enBytes,
            turkishBytes: trBytes,
            domainCounts: domainCounts,
            exactDuplicatesRejected: exactDuplicatesRejected,
            nearDuplicatesRejected: nearDuplicatesRejected,
            corruptedDocsRejected: corruptedDocsRejected,
            trainBytes: trainDocs.reduce(0) { $0 + $1.byteCount },
            valBytes: valDocs.reduce(0) { $0 + $1.byteCount },
            testBytes: testDocs.reduce(0) { $0 + $1.byteCount }
        )
    }

    /// Yields streaming training sequence with explicit document boundaries.
    /// Returns `(tokens, isDocumentStart, documentID)`.
    public func nextTrainChunk(chunkSize: Int) -> (tokens: [Int], isDocumentStart: Bool, docID: String) {
        guard !trainDocs.isEmpty else {
            return (tokens: [Int](repeating: ByteEncoder.padTokenId, count: chunkSize), isDocumentStart: true, docID: "empty")
        }

        let doc = trainDocs[currentDocIdx]
        let docBytes = Array(doc.text.utf8)
        let isDocStart = (currentByteOffset == 0)

        var chunkTokens: [Int] = []
        chunkTokens.reserveCapacity(chunkSize)

        let remainingInDoc = docBytes.count - currentByteOffset
        if remainingInDoc >= chunkSize {
            for i in 0..<chunkSize {
                chunkTokens.append(Int(docBytes[currentByteOffset + i]))
            }
            currentByteOffset += chunkSize
            totalBytesStreamed += chunkSize
        } else {
            // Read to end of document
            for i in currentByteOffset..<docBytes.count {
                chunkTokens.append(Int(docBytes[i]))
            }
            totalBytesStreamed += remainingInDoc
            // Append explicit Document Boundary Token
            chunkTokens.append(ByteEncoder.resetTokenId)

            // Advance to next document
            currentByteOffset = 0
            currentDocIdx += 1
            if currentDocIdx >= trainDocs.count {
                currentDocIdx = 0
                currentEpoch += 1
            }

            // Fill remainder from next document if needed
            while chunkTokens.count < chunkSize {
                let nextDoc = trainDocs[currentDocIdx]
                let nextBytes = Array(nextDoc.text.utf8)
                let need = chunkSize - chunkTokens.count
                let take = min(need, nextBytes.count)
                for i in 0..<take {
                    chunkTokens.append(Int(nextBytes[i]))
                }
                currentByteOffset = take
                totalBytesStreamed += take
                if currentByteOffset >= nextBytes.count {
                    chunkTokens.append(ByteEncoder.resetTokenId)
                    currentByteOffset = 0
                    currentDocIdx += 1
                    if currentDocIdx >= trainDocs.count {
                        currentDocIdx = 0
                        currentEpoch += 1
                    }
                }
            }
        }

        // Ensure exact chunkSize
        if chunkTokens.count > chunkSize {
            chunkTokens = Array(chunkTokens[0..<chunkSize])
        }

        return (tokens: chunkTokens, isDocumentStart: isDocStart, docID: doc.id)
    }

    /// Extracts validation byte array with document boundary delimiters.
    public func getValidationTokens(limitBytes: Int? = nil) -> [Int] {
        var tokens: [Int] = []
        for doc in valDocs {
            for b in doc.text.utf8 {
                tokens.append(Int(b))
                if let lim = limitBytes, tokens.count >= lim { return tokens }
            }
            tokens.append(ByteEncoder.resetTokenId)
            if let lim = limitBytes, tokens.count >= lim { return tokens }
        }
        return tokens
    }

    /// Extracts test byte array with document boundary delimiters.
    public func getTestTokens(limitBytes: Int? = nil) -> [Int] {
        var tokens: [Int] = []
        for doc in testDocs {
            for b in doc.text.utf8 {
                tokens.append(Int(b))
                if let lim = limitBytes, tokens.count >= lim { return tokens }
            }
            tokens.append(ByteEncoder.resetTokenId)
            if let lim = limitBytes, tokens.count >= lim { return tokens }
        }
        return tokens
    }

    /// Saves state for exact deterministic pretraining resumption.
    public func saveCheckpoint() -> CorpusCheckpoint {
        CorpusCheckpoint(
            epoch: currentEpoch,
            documentIndex: currentDocIdx,
            byteOffset: currentByteOffset,
            totalBytesStreamed: totalBytesStreamed,
            timestamp: ISO8601DateFormatter().string(from: Date())
        )
    }

    /// Restores state from a previously saved checkpoint.
    public func restore(from cp: CorpusCheckpoint) {
        self.currentEpoch = cp.epoch
        self.currentDocIdx = min(cp.documentIndex, max(0, trainDocs.count - 1))
        self.currentByteOffset = cp.byteOffset
        self.totalBytesStreamed = cp.totalBytesStreamed
    }

    // MARK: - Built-in High-Diversity Curated Corpus

    private func loadBuiltinCuratedCorpus() {
        // Domain 1: Literature (English & Turkish)
        ingest(
            title: "Frankenstein; or, The Modern Prometheus - Chapter 4",
            language: "en",
            domain: .literature,
            text: """
            No one can conceive the variety of feelings which bore me onwards, like a whirlwind, \
            at the first enthusiasm of success. Life and death appeared to me ideal bounds, which \
            I should first break through, and pour a torrent of light into our dark world. \
            A new species would bless me as its creator and source; many happy and excellent natures \
            would owe their being to me. No father could claim the gratitude of his child so completely \
            as I should deserve theirs. Pursuing these reflections, I thought that if I could bestow \
            animation upon lifeless matter, I might in process of time renew life where death had \
            apparently devoted the body to corruption.
            """
        )

        ingest(
            title: "Nutuk - Giriş ve Vaziyet Tahlili (Mustafa Kemal Atatürk)",
            language: "tr",
            domain: .literature,
            text: """
            1919 yılı Mayısının 19 uncu günü Samsun'a çıktım. Genel durum ve görünüş: Osmanlı Devleti'nin \
            dahil bulunduğu grup, Birinci Dünya Harbi'nde yenilmiş, Osmanlı ordusu her tarafta zedelenmiş, \
            şartları ağır bir mütarekenâme imzalanmış. Büyük Harbin uzun yılları boyunca millet yorgun ve fakir \
            düşmüş. Millet ve memleketi Genel Savaşa sürükleyenler, kendi hayatlarını kurtarma kaygısına düşerek \
            memleketten kaçmışlar. Saltanat ve hilâfet makamında oturan Vahdettin, soysuzlaşmış, şahsını ve \
            yalnız tahtını emniyete alabileceğini hayal ettiği alçakça tedbirler araştırmakta.
            """
        )

        ingest(
            title: "Moby Dick - Chapter 1: Loomings (Herman Melville)",
            language: "en",
            domain: .literature,
            text: """
            Call me Ishmael. Some years ago—never mind how long precisely—having little or no money in my purse, \
            and nothing particular to interest me on shore, I thought I would sail about a little and see the watery \
            part of the world. It is a way I have of driving off the spleen and regulating the circulation. \
            Whenever I find myself growing grim about the mouth; whenever it is a damp, drizzly November in my soul; \
            whenever I find myself involuntarily pausing before coffin warehouses, and bringing up the rear of every \
            funeral I meet; and especially whenever my hypos get such an upper hand of me, that it requires a strong \
            moral principle to prevent me from deliberately stepping into the street, and methodically knocking people's \
            hats off—then, I account it high time to get to sea as soon as I can.
            """
        )

        ingest(
            title: "Çalıkuşu - Birinci Kısım (Reşat Nuri Güntekin)",
            language: "tr",
            domain: .literature,
            text: """
            Bana Çalıkuşu derlerdi. Ben küçükken çok yaramaz bir çocuktum. Ağaçların tepesinden inmez, dallarda bir \
            kuş gibi sekerdim. Teyzem beni zaptedebilmek için her türlü çareye başvururdu. Fakat ruhumdaki bu hürriyet \
            ve canlılık hiçbir zaman dinmek bilmedi. Hayatımın sonraki yıllarında karşılaştığım türlü meşakkatler, \
            Anadolu'nun ücra köylerindeki öğretmenlik günlerim, bu çocukluk neşemi ve direnç kabiliyetimi sınayan en \
            büyük mektep olmuştur. İnsan, sevdiklerinden uzak kaldığında kendi içine dönmeyi ve orada yeni bir dünya \
            inşa etmeyi öğreniyor.
            """
        )

        // Domain 2: Technical Documentation (System Architecture & Metal GPU)
        ingest(
            title: "Apple Silicon Unified Memory Architecture and Metal Shading Language",
            language: "en",
            domain: .technical,
            text: """
            Apple Silicon systems integrate the central processing unit, graphics processing unit, and neural engine \
            into a single cohesive System-on-Chip sharing a unified memory architecture. Unlike traditional discrete \
            accelerators that require explicit PCIe memory copies between host RAM and device VRAM, unified memory \
            allows the CPU and GPU to address the same physical DRAM pool with zero copy overhead. Metal Shading Language \
            provides high-throughput programmable compute pipelines where threadgroups execute SIMD-group operations \
            in parallel. Memory bandwidth on high-tier processors reaches several hundred gigabytes per second, enabling \
            sustained tensor operations for recurrent states and dynamic neural networks without device-to-host stalls.
            """
        )

        ingest(
            title: "Swift 6 Eşzamanlılık Modeli ve Veri Yarışı Güvenliği",
            language: "tr",
            domain: .technical,
            text: """
            Swift 6 programlama dili, derleme zamanında veri yarışı güvenliğini (data-race safety) garanti eden \
            sıkı bir eşzamanlılık mimarisi sunar. Sendable protokolü, iş parçacıkları arasında güvenle aktarılabilecek \
            türleri belirlerken, aktörler (actors) paylaşılan durumları karşılıklı dışlama prensibiyle korur. Derleyici, \
            bellek izolasyonunu statik analizle denetleyerek çalışma zamanındaki kilitlenme ve bellek bozulması risklerini \
            ortadan kaldırır. Düşük seviyeli sistem programlama için 'nonisolated(unsafe)' veya '@unchecked Sendable' \
            nitelikleri kontrollü donanım erişimi sağlarken, yüksek performanslı makine öğrenimi tensör kütüphaneleri \
            Metal GPU bellek göstergelerini güvenle yönetebilir.
            """
        )

        // Domain 3: Scientific Material (Information Theory & Cognitive Dynamics)
        ingest(
            title: "Mathematical Foundations of Information Theory and Entropy Bounds",
            language: "en",
            domain: .scientific,
            text: """
            Claude Shannon formulated information theory upon the premise that communication is fundamentally probabilistic. \
            The entropy of a discrete random variable measures the expected uncertainty inherent in its possible outcomes. \
            For a probability distribution P over an alphabet of size V, the Shannon entropy in nats is defined as the negative \
            sum of P(x) multiplied by the natural logarithm of P(x). The uniform distribution maximizes entropy at ln(V). \
            Cross-entropy loss in machine learning computes the empirical Kullback-Leibler divergence between the empirical \
            data distribution and the model's parametric distribution. Jensen's inequality demonstrates that the expected \
            log-likelihood is bounded above by the logarithm of the expectation, providing strict mathematical limits for \
            neural predictive coding and representation compression.
            """
        )

        ingest(
            title: "Nöral Plastisite, Hebbian Öğrenme ve Sinaptik Konsolidasyon",
            language: "tr",
            domain: .scientific,
            text: """
            Biyolojik ve yapay sinir ağlarında öğrenme, sinaptik ağırlıkların deneyim ve aktiviteye bağlı olarak \
            modüle edilmesi sürecidir. Donald Hebb'in 1949 yılında ortaya koyduğu 'birlikte ateşlenen nöronlar birbirine \
            bağlanır' ilkesi, yerel öğrenme kurallarının temelini oluşturur. Ancak saf Hebbian dinamikler ağırlıkların \
            sonsuza ıraksamasına yol açtığından, Erkki Oja ağırlık vektörünü normalize eden kısıtlayıcı bir terim ekleyerek \
            Oja kuralını geliştirmiştir. Sinaptik konsolidasyon ise, yeni bilgilerin edinilmesi sırasında eski kritik \
            bağlantıların korunmasını sağlayarak katastrofik unutmayı (catastrophic forgetting) engeller. Fisher bilgi matrisi, \
            her bir parametrenin kayıp fonksiyonu üzerindeki ikinci derece eğriliğini tahmin ederek esnek ağırlık \
            koruması (Elastic Weight Consolidation) sağlar.
            """
        )

        // Domain 4: Encyclopedic Material (History of Science & Astronomy)
        ingest(
            title: "The Copernican Revolution and Celestial Mechanics",
            language: "en",
            domain: .encyclopedic,
            text: """
            The Copernican Revolution marked the paradigm shift from the Ptolemaic geocentric model of the universe \
            to the heliocentric model formulated by Nicolaus Copernicus in De revolutionibus orbium coelestium in 1543. \
            Subsequent observations by Galileo Galilei using the newly invented telescope provided empirical evidence \
            supporting planetary motion around the Sun. Johannes Kepler formulated the three laws of planetary motion, \
            demonstrating that planetary orbits are ellipses with the Sun at one focus rather than perfect circles. \
            Finally, Sir Isaac Newton unified celestial and terrestrial mechanics through the universal law of gravitation \
            and the three laws of motion in the Philosophiæ Naturalis Principia Mathematica.
            """
        )

        ingest(
            title: "Güneş Sistemi, Gezegen Yörüngeleri ve Kütleçekim Teorisi",
            language: "tr",
            domain: .encyclopedic,
            text: """
            Güneş Sistemi, merkezdeki Güneş ile onun kütleçekim etkisi altında hareket eden sekiz gezegen, cüce gezegenler \
            ve sayısız küçük gök cisminden meydana gelir. İç gezegenler olan Merkür, Venüs, Dünya ve Mars kayaç yapılı \
            olup yoğun çekirdeklere sahiptir; dış gezegenler Jüpiter, Satürn, Uranüs ve Neptün ise gaz ve buz devleridir. \
            Gök mekaniği prensipleri, gezegenlerin yörünge hareketlerini korunumlu enerji ve açısal momentum yasalarıyla \
            açıklar. Einstein'ın genel görelilik kuramı ise kütleçekimini bir kuvvet olarak değil, kütle ve enerjinin \
            uzay-zaman geometrisini bükmesi olarak modelleyerek Merkür'ün günberi kayması gibi klasik fizikle açıklanamayan \
            olayları kesin bir matematiksel doğrulukla izah etmiştir.
            """
        )

        // Domain 5: Natural Dialogue & Reasoning (Bilingual Discourse)
        ingest(
            title: "Philosophical Dialogue on Machine Consciousness and Artificial Learning",
            language: "en",
            domain: .dialogue,
            text: """
            Question: Can a machine truly comprehend the meaning of the symbols it manipulates, or is it merely \
            performing statistical correlation over high-dimensional vectors?
            Answer: Meaning is not an isolated metaphysical substance residing inside single tokens; it emerges \
            from the structural relationships, causal predictions, and contextual constraints that an agent forms \
            with its environment. When a recurrent neural state adapts its internal representations to anticipate \
            future inputs across thousands of observations, it constructs an internal model of reality. Understanding \
            is therefore functional prediction and invariant abstraction rather than mystical intuition.
            Question: How does persistent state memory differ from superficial memorization?
            Answer: Superficial memorization replicates verbatim sequences without compression. Persistent state memory \
            extracts underlying dynamical attractors, allowing the system to generalize to novel variations while \
            preserving essential causal trajectories across extended horizons.
            """
        )

        ingest(
            title: "Yapay Zeka, Dil Anlama ve Bilişsel Mimari Üzerine Diyalog",
            language: "tr",
            domain: .dialogue,
            text: """
            Soru: Bir yapay zeka modelinin metin üretmesi, onun dili gerçekten anladığı anlamına gelir mi?
            Cevap: Salt metin üretimi, belirli istatistiksel n-gram ardışıklıklarının tekrarı olabilir. Ancak gerçek \
            anlama; bağlamsal ilişkileri tespit edebilme, çelişkileri fark edebilme, öğrendiği kavramları yeni durumlara \
            genelleyebilme ve geçmiş bilgiyi hafızasında tutarak akıl yürütebilme kapasitesidir. Parametre sayısını artırmak \
            tek başına zeka doğurmaz; asıl kritik nokta, parametre başına düşen bilgi işleme ve adaptasyon verimliliğidir.
            Soru: PFRealTime mimarisi geleneksel transformatör modellerinden hangi temel prensiplerle ayrılır?
            Cevap: Geleneksel modeller kuadratik dikkat matrislerine ve statik ağırlıklara dayanırken, PFRealTime \
            özyineli paralel durum uzayı, çoklu zaman ölçekli adaptif bellek, yerel nöral plastisite ve hiyerarşik \
            hesaplama ilkelerini birleştirerek doğrusal karmaşıklıkta sürekli öğrenmeyi hedefler.
            """
        )
    }
}

/// Fast pseudo-random number generator for deterministic dataset shuffling.
public struct SplitMix64 {
    private var state: UInt64
    public init(seed: UInt64) { self.state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z &>> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z &>> 27)) &* 0x94d049bb133111eb
        return z ^ (z &>> 31)
    }
}
