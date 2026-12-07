import Foundation
import CryptoKit
import PFCore
import PFByteEngine

// MARK: - 1. Explicit 5-Category Provenance Taxonomy (Section 9)

public enum Phase28DataCategory: String, Codable, Sendable, CaseIterable {
    case naturalProse = "1_natural_prose"
    case naturalHumanDialogue = "2_natural_human_dialogue"
    case deterministicallyDerivedFactualQA = "3_deterministically_derived_factual_qa"
    case manualExperimentalExample = "4_manual_experimental_example"
    case controlledMathematicalRelational = "5_controlled_mathematical_relational"
}

public enum Phase28FactualEvalCategory: String, Codable, Sendable, CaseIterable {
    case seenFactUnseenWording = "1_seen_fact_unseen_wording"
    case seenEntityUnseenRelation = "2_seen_entity_unseen_relation"
    case unseenCombinationLearnedRelations = "3_unseen_combination_learned_relations"
    case completelyWithheldClosedBook = "4_completely_withheld_closed_book"
    case inContextSuppliedFact = "5_in_context_supplied_fact"
}

public struct Phase28FactualQARecord: Codable, Sendable, Identifiable {
    public let id: String
    public let sourceID: String
    public let sourceURL: String
    public let entityKey: String
    public let relationKey: String
    public let domain: String // geography, history, science, mathematics, biology, technology, programming, definitions, everyday
    public let language: String // "en" or "tr"
    public let dataCategory: Phase28DataCategory
    public let isDerivedData: Bool
    public let license: String
    public let attribution: String
    public let partition: CorpusPartition
    public let question: String
    public let answer: String
    public let questionUTF8Bytes: Int
    public let answerUTF8Bytes: Int
    public let totalUTF8Bytes: Int
    public let sha256: String
    public let minHash64: UInt64
    public let shardFile: String
    public let byteOffset: UInt64
    public let byteLength: Int
}

public struct Phase28FrozenEvalItem: Codable, Sendable, Identifiable {
    public let id: String
    public let evalCategory: Phase28FactualEvalCategory
    public let language: String
    public let domain: String
    public let entityKey: String
    public let relationKey: String
    public let question: String
    public let referenceAnswer: String
    public let acceptedKeywords: [String]
    public let lengthMatchedDistractor1: String
    public let lengthMatchedDistractor2: String
}

public struct Phase28SourceLicenseRecord: Codable, Sendable {
    public let sourceID: String
    public let sourceName: String
    public let sourceURL: String
    public let dataCategory: Phase28DataCategory
    public let license: String
    public let attribution: String
    public let status: String
    public let acceptedItems: Int
    public let uniqueUTF8Bytes: Int
    public let englishUTF8Bytes: Int
    public let turkishUTF8Bytes: Int
}

public struct Phase28KnowledgeCorpusManifest: Codable, Sendable {
    public let datasetVersion: String
    public let createdAtISO8601: String
    public let knowledgeDirectory: String
    public let dialogueDirectory: String
    public let totalAcceptedQAItems: Int
    public let totalUniqueQABytes: Int
    public let englishUniqueQABytes: Int
    public let turkishUniqueQABytes: Int
    public let englishUniqueQAMegabytes: Double
    public let turkishUniqueQAMegabytes: Double
    public let combinedUniqueQAMegabytes: Double
    public let reached5MBEnglishTarget: Bool
    public let reached5MBTurkishTarget: Bool
    public let reached10MBCombinedTarget: Bool
    public let bytesByDataCategory: [String: Int]
    public let bytesByDomain: [String: Int]
    public let bytesByLicense: [String: Int]
    public let dialoguePhase28TotalConversations: Int
    public let dialoguePhase28UniqueBytes: Int
    public let dialoguePhase28ResponseBytes: Int
    public let dialoguePhase28UserContextBytes: Int
    public let dialoguePhase28EnglishBytes: Int
    public let dialoguePhase28TurkishBytes: Int
    public let exactSHA256DuplicatesRejected: Int
    public let nearDuplicatesRejected: Int
    public let contradictionsRejected: Int
    public let timeVolatileRejected: Int
    public let evalLeakageGuardedRejections: Int
    public let piiRedactedCount: Int
    public let zeroEvalPromptLeakageVerified: Bool
    public let zeroWithheldFactLeakageVerified: Bool
    public let sourceAudits: [Phase28SourceLicenseRecord]
    public let manifestSHA256: String
}

// MARK: - 2. Native Turkish Vowel & Consonant Harmony Helper (Deterministic Morphology)

public enum PFTurkishMorphology {
    private static let backVowels: Set<Character> = ["a", "ı", "o", "u", "A", "I", "O", "U"]
    private static let frontVowels: Set<Character> = ["e", "i", "ö", "ü", "E", "İ", "Ö", "Ü"]
    private static let voicelessConsonants: Set<Character> = ["f", "s", "t", "k", "ç", "ş", "h", "p", "F", "S", "T", "K", "Ç", "Ş", "H", "P"]

    private static func fourWayVowel(_ word: String) -> Character {
        for ch in word.reversed() {
            let lower = String(ch).lowercased()
            if lower == "a" || lower == "ı" { return "ı" }
            if lower == "e" || lower == "i" { return "i" }
            if lower == "o" || lower == "u" { return "u" }
            if lower == "ö" || lower == "ü" { return "ü" }
        }
        return "i"
    }

    private static func endsWithVowel(_ word: String) -> Bool {
        guard let last = word.trimmingCharacters(in: .whitespacesAndNewlines).last else { return false }
        return backVowels.contains(last) || frontVowels.contains(last)
    }

    private static func endsWithVoiceless(_ word: String) -> Bool {
        guard let last = word.trimmingCharacters(in: .whitespacesAndNewlines).last else { return false }
        return voicelessConsonants.contains(last)
    }

    /// Genitive suffix (`'nın / 'nin / 'nun / 'nün` or `'ın / 'in / 'un / 'ün`)
    public static func genitive(_ properOrCommon: String, proper: Bool = true) -> String {
        let clean = properOrCommon.trimmingCharacters(in: .whitespacesAndNewlines)
        let v = fourWayVowel(clean)
        let buf = endsWithVowel(clean) ? "n" : ""
        let apo = proper ? "'" : ""
        return "\(clean)\(apo)\(buf)\(v)n"
    }

    /// Copula suffix (`'dır / 'dir / 'dur / 'dür / 'tır / 'tir / 'tur / 'tür`)
    public static func copula(_ value: String, proper: Bool = true) -> String {
        let clean = value.trimmingCharacters(in: .whitespacesAndNewlines)
        let v = fourWayVowel(clean)
        let cons = endsWithVoiceless(clean) ? "t" : "d"
        let apo = proper ? "'" : ""
        return "\(clean)\(apo)\(cons)\(v)r"
    }
}

// MARK: - 3. Frozen 5-Partition Factual Generalization Benchmark Builder (Section 11)

public enum PFPhase28FrozenFactualBenchmark {

    /// Builds and freezes ALL 5 independent evaluation partitions (`150` items = `30` per partition, `50% EN / 50% TR`)
    /// BEFORE any corpus acquisition or optimization begins!
    public static func buildFrozenEvaluationSuite() -> (
        evalItems: [Phase28FrozenEvalItem],
        mandatoryTrainSeedFacts: [(entity: String, relation: String, lang: String, domain: String, trainQ: String, trainA: String)],
        withheldEntityKeysLower: Set<String>,
        withheldEntityRelationPairsLower: Set<String>,
        forbiddenPromptStringsLower: Set<String>
    ) {
        var items: [Phase28FrozenEvalItem] = []
        var trainSeedFacts: [(entity: String, relation: String, lang: String, domain: String, trainQ: String, trainA: String)] = []
        var withheldEntities: Set<String> = []
        var withheldERPairs: Set<String> = []
        var forbiddenPrompts: Set<String> = []

        // Mandatory Section 22 diagnostic prompts guarded from exact prompt+answer memorization leakage
        let sec22Prompts = [
            "hello, how are you?", "what is artificial intelligence?", "what is the capital of france?",
            "why is water important?", "what is a computer?", "what is two plus three?",
            "how do humans learn?", "explain the purpose of neural memory.",
            "merhaba, nasılsın?", "yapay zeka nedir?", "türkiye'nin başkenti neresidir?",
            "su insanlar için neden önemlidir?", "bilgisayar nedir?", "iki artı üç kaç eder?",
            "insanlar nasıl öğrenir?", "sinirsel hafıza ne işe yarar?"
        ]
        for s in sec22Prompts { forbiddenPrompts.insert(s) }

        // ---------------------------------------------------------------------
        // PARTITION 1: Seen Facts with Unseen Question Wording (`30` items: `15` EN + `15` TR)
        // Training sees `(trainQ, trainA)`; evaluation tests strictly unseen wording `evalQ`!
        // ---------------------------------------------------------------------
        let seenFactSpecsEN: [(String, String, String, String, String, String, [String], String, String)] = [
            ("France", "capital", "geography", "What is the capital city of France?", "Which city serves as the national capital of France?", "The capital of France is Paris.", ["paris"], "The capital of France is Lyon.", "The capital of France is Milan."),
            ("Japan", "capital", "geography", "What is the capital city of Japan?", "Name the city that serves as Japan's capital.", "The capital of Japan is Tokyo.", ["tokyo"], "The capital of Japan is Osaka.", "The capital of Japan is Seoul."),
            ("Germany", "capital", "geography", "What is the capital city of Germany?", "Which metropolis is the capital of Germany?", "The capital of Germany is Berlin.", ["berlin"], "The capital of Germany is Munich.", "The capital of Germany is Vienna."),
            ("Egypt", "capital", "geography", "What is the capital city of Egypt?", "Which city on the Nile is Egypt's capital?", "The capital of Egypt is Cairo.", ["cairo"], "The capital of Egypt is Tunis.", "The capital of Egypt is Lagos."),
            ("Canada", "capital", "geography", "What is the capital city of Canada?", "Identify the federal capital of Canada.", "The capital of Canada is Ottawa.", ["ottawa"], "The capital of Canada is Toronto.", "The capital of Canada is Sydney."),
            ("Gold", "symbol", "science", "What is the chemical symbol of gold?", "By which two-letter symbol is gold represented in chemistry?", "The chemical symbol of gold is Au.", ["au"], "The chemical symbol of gold is Ag.", "The chemical symbol of gold is Fe."),
            ("Sodium", "symbol", "science", "What is the chemical symbol of sodium?", "Which chemical symbol denotes the element sodium?", "The chemical symbol of sodium is Na.", ["na"], "The chemical symbol of sodium is So.", "The chemical symbol of sodium is Cl."),
            ("Water", "boiling_point", "science", "At what Celsius temperature does pure water boil at sea level?", "Give the sea-level boiling point of pure water in Celsius.", "Pure water boils at 100 degrees Celsius at sea level.", ["100"], "Pure water boils at 50 degrees Celsius at sea level.", "Pure water boils at 212 degrees Celsius at sea level."),
            ("Mitochondria", "function", "biology", "What is the primary cellular role of mitochondria?", "Which function do mitochondria perform inside eukaryotic cells?", "Mitochondria generate cellular chemical energy in the form of ATP.", ["atp", "energy"], "Mitochondria store genetic chromosomes inside bacterial walls.", "Mitochondria pump blood directly through arterial vessels."),
            ("Chlorophyll", "function", "biology", "What role does chlorophyll play in green plants?", "How does chlorophyll assist plant photosynthesis?", "Chlorophyll absorbs light energy to drive photosynthesis in plants.", ["light", "photosynthesis"], "Chlorophyll transports nerve impulses across skeletal muscles.", "Chlorophyll dissolves atmospheric nitrogen inside root hairs."),
            ("Triangle", "angle_sum", "mathematics", "What is the sum of interior angles of a flat triangle?", "In Euclidean geometry, what do the three angles of a triangle add up to?", "The interior angles of a flat triangle sum to 180 degrees.", ["180"], "The interior angles of a flat triangle sum to 360 degrees.", "The interior angles of a flat triangle sum to 90 degrees."),
            ("Octagon", "sides", "mathematics", "How many sides does an octagon have?", "State the number of straight sides on an octagon.", "An octagon has eight sides.", ["eight", "8"], "An octagon has six sides.", "An octagon has twelve sides."),
            ("Python_lang", "creator", "programming", "Who created the Python programming language?", "Name the software engineer who designed Python.", "Python was created by Guido van Rossum.", ["guido", "rossum"], "Python was created by Dennis Ritchie.", "Python was created by Linus Torvalds."),
            ("HTTP", "purpose", "technology", "What is HTTP used for on the World Wide Web?", "Describe the role of the HTTP protocol in web communication.", "HTTP is an application protocol for transferring hypertext documents between clients and servers.", ["protocol", "hypertext", "servers"], "HTTP is a magnetic storage disk format for offline tape archives.", "HTTP is a hardware cooling fan controller inside desktop cases."),
            ("Barometer", "measurement", "science", "What physical quantity does a barometer measure?", "Which environmental property is measured using a barometer?", "A barometer measures atmospheric pressure.", ["atmospheric", "pressure"], "A barometer measures electrical resistance.", "A barometer measures stellar luminosity.")
        ]

        let seenFactSpecsTR: [(String, String, String, String, String, String, [String], String, String)] = [
            ("Türkiye", "capital", "geography", "Türkiye Cumhuriyeti'nin başkenti hangi şehirdir?", "Türkiye'nin yönetim merkezi olan başkent neresidir?", "Türkiye'nin başkenti Ankara'dır.", ["ankara"], "Türkiye'nin başkenti İzmir'dir.", "Türkiye'nin başkenti Bursa'dır."),
            ("Japonya", "capital", "geography", "Japonya'nın başkenti hangi şehirdir?", "Japonya devletinin başkenti olarak hangi şehir görev yapar?", "Japonya'nın başkenti Tokyo'dur.", ["tokyo"], "Japonya'nın başkenti Kyoto'dur.", "Japonya'nın başkenti Pekin'dir."),
            ("Almanya", "capital", "geography", "Almanya'nın başkenti hangi şehirdir?", "Almanya Federal Cumhuriyeti'nin başkenti neresidir?", "Almanya'nın başkenti Berlin'dir.", ["berlin"], "Almanya'nın başkenti Münih'tir.", "Almanya'nın başkenti Zürih'tir."),
            ("Mısır", "capital", "geography", "Mısır'ın başkenti hangi şehirdir?", "Nil kıyısında yer alan Mısır başkenti hangisidir?", "Mısır'ın başkenti Kahire'dir.", ["kahire"], "Mısır'ın başkenti Beyrut'tur.", "Mısır'ın başkenti Tunus'tur."),
            ("İtalya", "capital", "geography", "İtalya'nın başkenti hangi şehirdir?", "İtalya yarımadasındaki başkent şehrin adı nedir?", "İtalya'nın başkenti Roma'dır.", ["roma"], "İtalya'nın başkenti Milano'dur.", "İtalya'nın başkenti Atina'dır."),
            ("Altın", "symbol", "science", "Altın elementinin kimyasal simgesi nedir?", "Periyodik tabloda altın hangi simge ile gösterilir?", "Altın elementinin kimyasal simgesi Au'dur.", ["au"], "Altın elementinin kimyasal simgesi Ag'dir.", "Altın elementinin kimyasal simgesi Cu'dur."),
            ("Demir", "symbol", "science", "Demir elementinin kimyasal simgesi nedir?", "Kimyada demir elementi hangi iki harfli simgeyle yazılır?", "Demir elementinin kimyasal simgesi Fe'dir.", ["fe"], "Demir elementinin kimyasal simgesi De'dir.", "Demir elementinin kimyasal simgesi Zn'dir."),
            ("Su", "freezing_point", "science", "Deniz seviyesinde saf su kaç santigrat derecede donar?", "Saf suyun normal basınçta donma sıcaklığı kaç derecedir?", "Saf su deniz seviyesinde 0 santigrat derecede donar.", ["0", "sıfır"], "Saf su deniz seviyesinde 40 santigrat derecede donar.", "Saf su deniz seviyesinde 100 santigrat derecede donar."),
            ("Kalp", "function", "biology", "İnsan vücudunda kalbin temel görevi nedir?", "Dolaşım sisteminde kalp ne iş yapar?", "Kalp, kanı damarlar aracılığıyla tüm vücuda pompalayan kaslı organdır.", ["kan", "pompa"], "Kalp, sindirilen besinleri safra salgısıyla parçalayan bezdir.", "Kalp, ses dalgalarını iç kulakta elektriğe çeviren kemiktir."),
            ("Fotosentez", "definition", "biology", "Fotosentez süreci kısaca nedir?", "Yeşil bitkilerde gerçekleşen fotosentez nasıl tanımlanır?", "Fotosentez, bitkilerin ışık enerjisiyle su ve karbondioksitten besin ve oksijen üretmesidir.", ["ışık", "oksijen", "besin"], "Fotosentez, kayaların rüzgâr etkisiyle mekanik olarak ufalanmasıdır.", "Fotosentez, metallerin asit çözeltisinde elektron kaybetmesidir."),
            ("Üçgen", "angle_sum", "mathematics", "Düzlemde bir üçgenin iç açılarının toplamı kaç derecedir?", "Öklid geometrisinde üçgenin üç iç açısı toplandığında kaç derece elde edilir?", "Bir üçgenin iç açılarının toplamı 180 derecedir.", ["180"], "Bir üçgenin iç açılarının toplamı 360 derecedir.", "Bir üçgenin iç açılarının toplamı 90 derecedir."),
            ("Sekizgen", "sides", "mathematics", "Bir sekizgenin kaç kenarı vardır?", "Düzgün bir sekizgen toplam kaç doğru parçasından oluşur?", "Sekizgenin sekiz kenarı vardır.", ["sekiz", "8"], "Sekizgenin beş kenarı vardır.", "Sekizgenin on iki kenarı vardır."),
            ("Swift_lang", "developer", "programming", "Swift programlama dili hangi şirket öncülüğünde geliştirilmiştir?", "Açık kaynaklı Swift dilini ilk geliştiren kurum hangisidir?", "Swift programlama dili Apple öncülüğünde geliştirilmiştir.", ["apple"], "Swift programlama dili IBM öncülüğünde geliştirilmiştir.", "Swift programlama dili Oracle öncülüğünde geliştirilmiştir."),
            ("Barometre", "measurement", "science", "Barometre hangi fiziksel büyüklüğü ölçer?", "Meteorolojide barometre neyi ölçmek için kullanılır?", "Barometre açık hava basıncını ölçer.", ["basınç", "hava"], "Barometre elektrik akım şiddetini ölçer.", "Barometre ses frekansını ölçer."),
            ("Atmosfer", "dominant_gas", "science", "Dünya atmosferinde hacimce en fazla bulunan gaz hangisidir?", "Yerküre havasının yaklaşık yüzde 78'ini oluşturan gaz nedir?", "Dünya atmosferinde en fazla azot gazı bulunur.", ["azot"], "Dünya atmosferinde en fazla helyum gazı bulunur.", "Dünya atmosferinde en fazla argon gazı bulunur.")
        ]

        for (idx, s) in seenFactSpecsEN.enumerated() {
            trainSeedFacts.append((s.0, s.1, "en", s.2, s.3, s.5))
            forbiddenPrompts.insert(s.4.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p1_en_\(idx)", evalCategory: .seenFactUnseenWording, language: "en", domain: s.2,
                entityKey: s.0, relationKey: s.1, question: s.4, referenceAnswer: s.5,
                acceptedKeywords: s.6, lengthMatchedDistractor1: s.7, lengthMatchedDistractor2: s.8
            ))
        }
        for (idx, s) in seenFactSpecsTR.enumerated() {
            trainSeedFacts.append((s.0, s.1, "tr", s.2, s.3, s.5))
            forbiddenPrompts.insert(s.4.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p1_tr_\(idx)", evalCategory: .seenFactUnseenWording, language: "tr", domain: s.2,
                entityKey: s.0, relationKey: s.1, question: s.4, referenceAnswer: s.5,
                acceptedKeywords: s.6, lengthMatchedDistractor1: s.7, lengthMatchedDistractor2: s.8
            ))
        }

        // ---------------------------------------------------------------------
        // PARTITION 2: Seen Entities with Unseen Relationships (`30` items: `15` EN + `15` TR)
        // Training learns `(Entity, continent)` ONLY; `(Entity, currency)` is WITHHELD from training!
        // ---------------------------------------------------------------------
        let unseenRelEN: [(String, String, String, String, [String], String, String)] = [
            ("Brazil", "Brazil is located in South America.", "What is the official currency of Brazil?", "The official currency of Brazil is the Brazilian real.", ["real"], "The official currency of Brazil is the Swedish krona.", "The official currency of Brazil is the Indian rupee."),
            ("Poland", "Poland is located in Central Europe.", "What is the official currency of Poland?", "The official currency of Poland is the Polish zloty.", ["zloty"], "The official currency of Poland is the Mexican peso.", "The official currency of Poland is the Swiss franc."),
            ("Thailand", "Thailand is located in Southeast Asia.", "What is the official currency of Thailand?", "The official currency of Thailand is the Thai baht.", ["baht"], "The official currency of Thailand is the Danish krone.", "The official currency of Thailand is the Chilean peso."),
            ("Kenya", "Kenya is located in East Africa.", "What is the official currency of Kenya?", "The official currency of Kenya is the Kenyan shilling.", ["shilling"], "The official currency of Kenya is the Polish zloty.", "The official currency of Kenya is the Hungarian forint."),
            ("Sweden", "Sweden is located in Northern Europe.", "What is the official currency of Sweden?", "The official currency of Sweden is the Swedish krona.", ["krona"], "The official currency of Sweden is the Brazilian real.", "The official currency of Sweden is the Thai baht."),
            ("Peru", "Peru is located in South America.", "What is the capital city of Peru?", "The capital city of Peru is Lima.", ["lima"], "The capital city of Peru is Quito.", "The capital city of Peru is Bogota."),
            ("Finland", "Finland is a Nordic country in Europe.", "What is the capital city of Finland?", "The capital city of Finland is Helsinki.", ["helsinki"], "The capital city of Finland is Tallinn.", "The capital city of Finland is Bergen."),
            ("Morocco", "Morocco is located in North Africa.", "What is the capital city of Morocco?", "The capital city of Morocco is Rabat.", ["rabat"], "The capital city of Morocco is Tunis.", "The capital city of Morocco is Dakar."),
            ("Vietnam", "Vietnam is located in Southeast Asia.", "What is the capital city of Vietnam?", "The capital city of Vietnam is Hanoi.", ["hanoi"], "The capital city of Vietnam is Manila.", "The capital city of Vietnam is Busan."),
            ("Chile", "Chile lies along western South America.", "What is the capital city of Chile?", "The capital city of Chile is Santiago.", ["santiago"], "The capital city of Chile is Lima.", "The capital city of Chile is Caracas."),
            ("Silver", "Silver is a lustrous transition metal.", "What is the atomic number of silver?", "The atomic number of silver is 47.", ["47"], "The atomic number of silver is 29.", "The atomic number of silver is 79."),
            ("Copper", "Copper is a ductile electrical conductor.", "What is the atomic number of copper?", "The atomic number of copper is 29.", ["29"], "The atomic number of copper is 47.", "The atomic number of copper is 14."),
            ("Neon", "Neon is a colorless noble gas.", "What is the atomic number of neon?", "The atomic number of neon is 10.", ["10"], "The atomic number of neon is 18.", "The atomic number of neon is 36."),
            ("Mars", "Mars is the fourth planet from the Sun.", "How many natural moons orbit Mars?", "Two small natural moons orbit Mars.", ["two", "2"], "Seven natural moons orbit Mars.", "Zero natural moons orbit Mars."),
            ("Neptune", "Neptune is a distant ice giant planet.", "Which planet is eighth from the Sun?", "Neptune is the eighth planet from the Sun.", ["neptune", "eighth"], "Mercury is the eighth planet from the Sun.", "Venus is the eighth planet from the Sun.")
        ]

        let unseenRelTR: [(String, String, String, String, [String], String, String)] = [
            ("Brezilya", "Brezilya Güney Amerika kıtasında yer alır.", "Brezilya'nın resmî para birimi nedir?", "Brezilya'nın resmî para birimi Brezilya realidir.", ["real"], "Brezilya'nın resmî para birimi İsveç kronudur.", "Brezilya'nın resmî para birimi Polonya zlotisidir."),
            ("Polonya", "Polonya Orta Avrupa'da yer alan bir ülkedir.", "Polonya'nın resmî para birimi nedir?", "Polonya'nın resmî para birimi Polonya zlotisidir.", ["zloti"], "Polonya'nın resmî para birimi Tayland bahtıdır.", "Polonya'nın resmî para birimi Meksika pesosudur."),
            ("İsveç", "İsveç Kuzey Avrupa'da bir İskandinav ülkesidir.", "İsveç'in resmî para birimi nedir?", "İsveç'in resmî para birimi İsveç kronudur.", ["kron"], "İsveç'in resmî para birimi Japon yenidir.", "İsveç'in resmî para birimi Brezilya realidir."),
            ("Peru", "Peru Güney Amerika'nın batısında yer alır.", "Peru'nun başkenti hangi şehirdir?", "Peru'nun başkenti Lima'dır.", ["lima"], "Peru'nun başkenti Kito'dur.", "Peru'nun başkenti La Paz'dır."),
            ("Finlandiya", "Finlandiya Kuzey Avrupa'da yer alır.", "Finlandiya'nın başkenti hangi şehirdir?", "Finlandiya'nın başkenti Helsinki'dir.", ["helsinki"], "Finlandiya'nın başkenti Riga'dır.", "Finlandiya'nın başkenti Oslo'dur."),
            ("Fas", "Fas Kuzey Afrika'da Atlas Okyanusu kıyısındadır.", "Fas'ın başkenti hangi şehirdir?", "Fas'ın başkenti Rabat'tır.", ["rabat"], "Fas'ın başkenti Tunus'tur.", "Fas'ın başkenti Hartum'dur."),
            ("Şili", "Şili Güney Amerika'da And Dağları boyunca uzanır.", "Şili'nin başkenti hangi şehirdir?", "Şili'nin başkenti Santiago'dur.", ["santiago"], "Şili'nin başkenti Montevideo'dur.", "Şili'nin başkenti Karakas'tır."),
            ("Vietnam", "Vietnam Güneydoğu Asya'da yer alır.", "Vietnam'ın başkenti hangi şehirdir?", "Vietnam'ın başkenti Hanoi'dir.", ["hanoi"], "Vietnam'ın başkenti Cakarta'dır.", "Vietnam'ın başkenti Manila'dır."),
            ("Gümüş", "Gümüş parlak ve yüksek iletkenlikli bir metaldir.", "Gümüş elementinin atom numarası kaçtır?", "Gümüş elementinin atom numarası 47'dir.", ["47"], "Gümüş elementinin atom numarası 29'dur.", "Gümüş elementinin atom numarası 79'dur."),
            ("Bakır", "Bakır elektrik kablolarında yaygın kullanılan bir metaldir.", "Bakır elementinin atom numarası kaçtır?", "Bakır elementinin atom numarası 29'dur.", ["29"], "Bakır elementinin atom numarası 47'dir.", "Bakır elementinin atom numarası 12'dir."),
            ("Neon", "Neon renksiz bir soy gazdır.", "Neon elementinin atom numarası kaçtır?", "Neon elementinin atom numarası 10'dur.", ["10"], "Neon elementinin atom numarası 18'dir.", "Neon elementinin atom numarası 26'dır."),
            ("Mars", "Mars Güneş'ten itibaren dördüncü gezegendir.", "Mars'ın kaç doğal uydusu vardır?", "Mars'ın iki küçük doğal uydusu vardır.", ["iki", "2"], "Mars'ın sekiz doğal uydusu vardır.", "Mars'ın hiç doğal uydusu yoktur."),
            ("Portekiz", "Portekiz İber Yarımadası'nın batısında yer alır.", "Portekiz'in başkenti hangi şehirdir?", "Portekiz'in başkenti Lizbon'dur.", ["lizbon"], "Portekiz'in başkenti Madrid'dir.", "Portekiz'in başkenti Dublin'dir."),
            ("Macaristan", "Macaristan Orta Avrupa'da Tuna Nehri çevresindedir.", "Macaristan'ın başkenti hangi şehirdir?", "Macaristan'ın başkenti Budapeşte'dir.", ["budapeşte"], "Macaristan'ın başkenti Bükreş'tir.", "Macaristan'ın başkenti Sofya'dır."),
            ("Norveç", "Norveç Kuzey Avrupa'da fiyortlarıyla tanınır.", "Norveç'in başkenti hangi şehirdir?", "Norveç'in başkenti Oslo'dur.", ["oslo"], "Norveç'in başkenti Stokholm'dür.", "Norveç'in başkenti Kopenhag'dır.")
        ]

        for (idx, u) in unseenRelEN.enumerated() {
            trainSeedFacts.append((u.0, "continent_or_class", "en", "geography", "Describe \(u.0) briefly.", u.1))
            withheldERPairs.insert("\(u.0.lowercased())::withheld_rel")
            forbiddenPrompts.insert(u.2.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p2_en_\(idx)", evalCategory: .seenEntityUnseenRelation, language: "en", domain: "geography",
                entityKey: u.0, relationKey: "withheld_rel", question: u.2, referenceAnswer: u.3,
                acceptedKeywords: u.4, lengthMatchedDistractor1: u.5, lengthMatchedDistractor2: u.6
            ))
        }
        for (idx, u) in unseenRelTR.enumerated() {
            trainSeedFacts.append((u.0, "continent_or_class", "tr", "geography", "\(u.0) hakkında kısa bir tanım ver.", u.1))
            withheldERPairs.insert("\(u.0.lowercased())::withheld_rel")
            forbiddenPrompts.insert(u.2.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p2_tr_\(idx)", evalCategory: .seenEntityUnseenRelation, language: "tr", domain: "geography",
                entityKey: u.0, relationKey: "withheld_rel", question: u.2, referenceAnswer: u.3,
                acceptedKeywords: u.4, lengthMatchedDistractor1: u.5, lengthMatchedDistractor2: u.6
            ))
        }

        // ---------------------------------------------------------------------
        // PARTITION 3: Unseen Combinations of Learned Relationships (`30` items: `15` EN + `15` TR)
        // ---------------------------------------------------------------------
        for idx in 0..<15 {
            let a = idx + 4
            let b = (idx % 5) + 3
            let sum = a + b
            let qEN = "What is the sum of \(a) and \(b)?"
            let aEN = "The sum of \(a) and \(b) is \(sum)."
            forbiddenPrompts.insert(qEN.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p3_en_\(idx)", evalCategory: .unseenCombinationLearnedRelations, language: "en", domain: "mathematics",
                entityKey: "add_\(a)_\(b)", relationKey: "addition", question: qEN, referenceAnswer: aEN,
                acceptedKeywords: ["\(sum)"],
                lengthMatchedDistractor1: "The sum of \(a) and \(b) is \(sum + 3).",
                lengthMatchedDistractor2: "The sum of \(a) and \(b) is \(max(1, sum - 2))."
            ))

            let qTR = "\(a) artı \(b) işlemi kaç eder?"
            let aTR = "\(a) artı \(b) işlemi \(sum) eder."
            forbiddenPrompts.insert(qTR.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p3_tr_\(idx)", evalCategory: .unseenCombinationLearnedRelations, language: "tr", domain: "mathematics",
                entityKey: "add_tr_\(a)_\(b)", relationKey: "addition", question: qTR, referenceAnswer: aTR,
                acceptedKeywords: ["\(sum)"],
                lengthMatchedDistractor1: "\(a) artı \(b) işlemi \(sum + 4) eder.",
                lengthMatchedDistractor2: "\(a) artı \(b) işlemi \(max(1, sum - 3)) eder."
            ))
        }

        // ---------------------------------------------------------------------
        // PARTITION 4: Completely Withheld Closed-Book Facts (`30` items: `15` EN + `15` TR)
        // Entities strictly barred from ALL training shards (`0` training occurrences!)
        // ---------------------------------------------------------------------
        let withheldEN: [(String, String, String, [String], String, String)] = [
            ("Suriname", "What is the capital city of Suriname?", "The capital city of Suriname is Paramaribo.", ["paramaribo"], "The capital city of Suriname is Georgetown.", "The capital city of Suriname is Bridgetown."),
            ("Bhutan", "What is the capital city of Bhutan?", "The capital city of Bhutan is Thimphu.", ["thimphu"], "The capital city of Bhutan is Kathmandu.", "The capital city of Bhutan is Vientiane."),
            ("Lesotho", "What is the capital city of Lesotho?", "The capital city of Lesotho is Maseru.", ["maseru"], "The capital city of Lesotho is Gaborone.", "The capital city of Lesotho is Windhoek."),
            ("Vanuatu", "What is the capital city of Vanuatu?", "The capital city of Vanuatu is Port Vila.", ["vila"], "The capital city of Vanuatu is Suva City.", "The capital city of Vanuatu is Apia Town."),
            ("Belize", "What is the capital city of Belize?", "The capital city of Belize is Belmopan.", ["belmopan"], "The capital city of Belize is Managua.", "The capital city of Belize is Tegucigalpa."),
            ("Praseodymium", "What is the chemical symbol of praseodymium?", "The chemical symbol of praseodymium is Pr.", ["pr"], "The chemical symbol of praseodymium is Pm.", "The chemical symbol of praseodymium is Pd."),
            ("Gadolinium", "What is the chemical symbol of gadolinium?", "The chemical symbol of gadolinium is Gd.", ["gd"], "The chemical symbol of gadolinium is Ga.", "The chemical symbol of gadolinium is Ge."),
            ("Dysprosium", "What is the chemical symbol of dysprosium?", "The chemical symbol of dysprosium is Dy.", ["dy"], "The chemical symbol of dysprosium is Db.", "The chemical symbol of dysprosium is Ds."),
            ("Thulium", "What is the chemical symbol of thulium?", "The chemical symbol of thulium is Tm.", ["tm"], "The chemical symbol of thulium is Tl.", "The chemical symbol of thulium is Th."),
            ("Lutetium", "What is the chemical symbol of lutetium?", "The chemical symbol of lutetium is Lu.", ["lu"], "The chemical symbol of lutetium is Lr.", "The chemical symbol of lutetium is La."),
            ("Comoros", "What is the capital city of Comoros?", "The capital city of Comoros is Moroni.", ["moroni"], "The capital city of Comoros is Malabo.", "The capital city of Comoros is Banjul."),
            ("Djibouti_country", "What is the official currency of Djibouti?", "The official currency of Djibouti is the Djiboutian franc.", ["franc"], "The official currency of Djibouti is the Eritrean nakfa.", "The official currency of Djibouti is the Somali shilling."),
            ("Eswatini", "What is the administrative capital of Eswatini?", "The administrative capital of Eswatini is Mbabane.", ["mbabane"], "The administrative capital of Eswatini is Lusaka.", "The administrative capital of Eswatini is Lilongwe."),
            ("Kiribati", "What is the capital of Kiribati?", "The capital of Kiribati is South Tarawa.", ["tarawa"], "The capital of Kiribati is Funafuti.", "The capital of Kiribati is Palikir."),
            ("Hafnium", "What is the atomic number of hafnium?", "The atomic number of hafnium is 72.", ["72"], "The atomic number of hafnium is 40.", "The atomic number of hafnium is 84.")
        ]

        let withheldTR: [(String, String, String, [String], String, String)] = [
            ("Surinam", "Surinam'ın başkenti hangi şehirdir?", "Surinam'ın başkenti Paramaribo'dur.", ["paramaribo"], "Surinam'ın başkenti Georgetown'dur.", "Surinam'ın başkenti Asuncion'dur."),
            ("Butan", "Butan'ın başkenti hangi şehirdir?", "Butan'ın başkenti Thimphu'dur.", ["thimphu"], "Butan'ın başkenti Katmandu'dur.", "Butan'ın başkenti Vientiane'dir."),
            ("Lesoto", "Lesoto'nun başkenti hangi şehirdir?", "Lesoto'nun başkenti Maseru'dur.", ["maseru"], "Lesoto'nun başkenti Gaborone'dir.", "Lesoto'nun başkenti Windhoek'tur."),
            ("Vanuatu", "Vanuatu'nun başkenti hangi şehirdir?", "Vanuatu'nun başkenti Port Vila'dır.", ["vila"], "Vanuatu'nun başkenti Suva'dır.", "Vanuatu'nun başkenti Apia'dır."),
            ("Belize", "Belize'nin başkenti hangi şehirdir?", "Belize'nin başkenti Belmopan'dır.", ["belmopan"], "Belize'nin başkenti Managua'dır.", "Belize'nin başkenti San Jose'dir."),
            ("Praseodim", "Praseodim elementinin kimyasal simgesi nedir?", "Praseodim elementinin kimyasal simgesi Pr'dir.", ["pr"], "Praseodim elementinin kimyasal simgesi Pm'dir.", "Praseodim elementinin kimyasal simgesi Pd'dir."),
            ("Gadolinyum", "Gadolinyum elementinin kimyasal simgesi nedir?", "Gadolinyum elementinin kimyasal simgesi Gd'dir.", ["gd"], "Gadolinyum elementinin kimyasal simgesi Ga'dır.", "Gadolinyum elementinin kimyasal simgesi Ge'dir."),
            ("Disprosyum", "Disprosyum elementinin kimyasal simgesi nedir?", "Disprosyum elementinin kimyasal simgesi Dy'dir.", ["dy"], "Disprosyum elementinin kimyasal simgesi Db'dir.", "Disprosyum elementinin kimyasal simgesi Ds'dir."),
            ("Tulyum", "Tulyum elementinin kimyasal simgesi nedir?", "Tulyum elementinin kimyasal simgesi Tm'dir.", ["tm"], "Tulyum elementinin kimyasal simgesi Tl'dir.", "Tulyum elementinin kimyasal simgesi Th'dir."),
            ("Lutesyum", "Lutesyum elementinin kimyasal simgesi nedir?", "Lutesyum elementinin kimyasal simgesi Lu'dur.", ["lu"], "Lutesyum elementinin kimyasal simgesi Lr'dir.", "Lutesyum elementinin kimyasal simgesi La'dır."),
            ("Komorlar", "Komorlar'ın başkenti hangi şehirdir?", "Komorlar'ın başkenti Moroni'dir.", ["moroni"], "Komorlar'ın başkenti Malabo'dur.", "Komorlar'ın başkenti Banjul'dur."),
            ("Esvatini", "Esvatini'nin yönetim başkenti neresidir?", "Esvatini'nin yönetim başkenti Mbabane'dir.", ["mbabane"], "Esvatini'nin yönetim başkenti Lusaka'dır.", "Esvatini'nin yönetim başkenti Harare'dir."),
            ("Kiribati", "Kiribati'nin başkenti neresidir?", "Kiribati'nin başkenti Güney Tarawa'dır.", ["tarawa"], "Kiribati'nin başkenti Funafuti'dir.", "Kiribati'nin başkenti Palikir'dir."),
            ("Hafniyum", "Hafniyum elementinin atom numarası kaçtır?", "Hafniyum elementinin atom numarası 72'dir.", ["72"], "Hafniyum elementinin atom numarası 40'tır.", "Hafniyum elementinin atom numarası 84'tür."),
            (" Cibuti", "Cibuti'nin resmî para birimi nedir?", "Cibuti'nin resmî para birimi Cibuti frangıdır.", ["frank", "frangı"], "Cibuti'nin resmî para birimi Somali şilinidir.", "Cibuti'nin resmî para birimi Eritre nakfasıdır.")
        ]

        for (idx, w) in withheldEN.enumerated() {
            withheldEntities.insert(w.0.trimmingCharacters(in: .whitespaces).lowercased())
            forbiddenPrompts.insert(w.1.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p4_en_\(idx)", evalCategory: .completelyWithheldClosedBook, language: "en", domain: "geography_science",
                entityKey: w.0, relationKey: "closed_book_withheld", question: w.1, referenceAnswer: w.2,
                acceptedKeywords: w.3, lengthMatchedDistractor1: w.4, lengthMatchedDistractor2: w.5
            ))
        }
        for (idx, w) in withheldTR.enumerated() {
            withheldEntities.insert(w.0.trimmingCharacters(in: .whitespaces).lowercased())
            forbiddenPrompts.insert(w.1.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p4_tr_\(idx)", evalCategory: .completelyWithheldClosedBook, language: "tr", domain: "geography_science",
                entityKey: w.0, relationKey: "closed_book_withheld", question: w.1, referenceAnswer: w.2,
                acceptedKeywords: w.3, lengthMatchedDistractor1: w.4, lengthMatchedDistractor2: w.5
            ))
        }

        // ---------------------------------------------------------------------
        // PARTITION 5: Facts Explicitly Supplied Within Evaluation Context (`30` items: `15` EN + `15` TR)
        // Uses synthetic observatory/station names so closed-book memory CANNOT guess the answer!
        // ---------------------------------------------------------------------
        let ctxValsEN = ["cobalt", "amber", "quartz", "zircon", "garnet", "topaz", "beryl", "onyx", "jasper", "opal", "agate", "basalt", "granite", "mica", "pyrite"]
        let ctxCitiesTR = ["Kars", "Sinop", "Mardin", "Artvin", "Bartın", "Burdur", "Yozgat", "Çorum", "Uşak", "Muğla", "Bolu", "Rize", "Iğdır", "Kilis", "Düzce"]

        for idx in 0..<15 {
            let v1 = ctxValsEN[idx]
            let v2 = ctxValsEN[(idx + 4) % ctxValsEN.count]
            let qEN = "Context: Vault_\(10 + idx) stores \(v1), while Vault_\(40 + idx) stores \(v2). What does Vault_\(10 + idx) store?"
            let aEN = "Vault_\(10 + idx) stores \(v1)."
            forbiddenPrompts.insert(qEN.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p5_en_\(idx)", evalCategory: .inContextSuppliedFact, language: "en", domain: "contextual_fact",
                entityKey: "Vault_\(10 + idx)", relationKey: "stores", question: qEN, referenceAnswer: aEN,
                acceptedKeywords: [v1],
                lengthMatchedDistractor1: "Vault_\(10 + idx) stores \(v2).",
                lengthMatchedDistractor2: "Vault_\(10 + idx) stores silver."
            ))

            let c1 = ctxCitiesTR[idx]
            let c2 = ctxCitiesTR[(idx + 5) % ctxCitiesTR.count]
            let qTR = "Bağlam: İstasyon_\(10 + idx) merkezi \(c1) ilindedir; İstasyon_\(40 + idx) merkezi \(c2) ilindedir. İstasyon_\(10 + idx) hangi ildedir?"
            let aTR = "İstasyon_\(10 + idx) merkezi \(c1) ilindedir."
            forbiddenPrompts.insert(qTR.lowercased())
            items.append(Phase28FrozenEvalItem(
                id: "p5_tr_\(idx)", evalCategory: .inContextSuppliedFact, language: "tr", domain: "contextual_fact",
                entityKey: "İstasyon_\(10 + idx)", relationKey: "merkezi", question: qTR, referenceAnswer: aTR,
                acceptedKeywords: [c1.lowercased()],
                lengthMatchedDistractor1: "İstasyon_\(10 + idx) merkezi \(c2) ilindedir.",
                lengthMatchedDistractor2: "İstasyon_\(10 + idx) merkezi Edirne ilindedir."
            ))
        }

        return (items, trainSeedFacts, withheldEntities, withheldERPairs, forbiddenPrompts)
    }
}

// MARK: - 4. Large-Scale Bilingual Factual Knowledge & Concise Dialogue Acquisition Engine (Sections 9, 10, 11, 12)

public final class PFPhase28FactualKnowledgeCorpusEngine: @unchecked Sendable {
    public let knowledgeDir: URL
    public let dialogueDir: URL
    public let phase26CorpusDir: URL
    public let phase27DialogueDir: URL

    public init(
        knowledgeDir: URL = URL(fileURLWithPath: "Datasets/knowledge_phase28"),
        dialogueDir: URL = URL(fileURLWithPath: "Datasets/dialogue_phase28"),
        phase26CorpusDir: URL = URL(fileURLWithPath: "Datasets/corpus_phase26"),
        phase27DialogueDir: URL = URL(fileURLWithPath: "Datasets/dialogue_phase27")
    ) {
        self.knowledgeDir = knowledgeDir
        self.dialogueDir = dialogueDir
        self.phase26CorpusDir = phase26CorpusDir
        self.phase27DialogueDir = phase27DialogueDir
    }

    /// Deterministic FNV-1a + Murmur-mixed 2x32-bit MinHash over 14-byte shingles (never uses randomized Swift `String.hashValue`
    /// and avoids single-5-byte stopword hash collisions across distinct factual sentences!).
    public static func deterministicMinHash64(_ text: String) -> UInt64 {
        let bytes = Array(text.lowercased().utf8).filter { $0 > 32 }
        guard bytes.count >= 14 else {
            var h: UInt64 = 14695981039346656037
            for b in bytes { h ^= UInt64(b); h &*= 1099511628211 }
            return h
        }
        var minA: UInt64 = UInt64.max
        var minB: UInt64 = UInt64.max
        let strideStep = max(1, bytes.count / 48)
        var i = 0
        while i + 14 <= bytes.count {
            var h1: UInt64 = 14695981039346656037
            var h2: UInt64 = 0x9e3779b97f4a7c15
            for k in 0..<14 {
                let v = UInt64(bytes[i + k])
                h1 = (h1 ^ v) &* 1099511628211
                h2 = (h2 ^ (v &+ UInt64(k &* 131))) &* 0xbf58476d1ce4e5b9
            }
            h2 ^= (h2 >> 29)
            if h1 < minA { minA = h1 }
            if h2 < minB { minB = h2 }
            i += strideStep
        }
        return (minA & 0xFFFFFFFF00000000) | (minB & 0x00000000FFFFFFFF)
    }

    public static func deterministicPartition(key: String) -> CorpusPartition {
        var h: UInt64 = 14695981039346656037
        for b in key.utf8 { h ^= UInt64(b); h &*= 1099511628211 }
        let bucket = h % 100
        if bucket < 86 { return .train }
        if bucket < 93 { return .validation }
        return .test
    }

    /// Acquires or loads cached `Datasets/knowledge_phase28/` and `Datasets/dialogue_phase28/` with real progress reporting.
    public func buildOrLoadPhase28Corpora(
        enableNetwork: Bool = true,
        extraForbiddenPromptsLower: Set<String> = []
    ) -> (
        manifest: Phase28KnowledgeCorpusManifest,
        qaRecords: [Phase28FactualQARecord],
        dialogueConversations: [Phase27DialogueConversation],
        frozenEvalSuite: [Phase28FrozenEvalItem]
    ) {
        let frozen = PFPhase28FrozenFactualBenchmark.buildFrozenEvaluationSuite()
        let allForbiddenPrompts = frozen.forbiddenPromptStringsLower.union(extraForbiddenPromptsLower)

        let manifestURL = knowledgeDir.appendingPathComponent("manifest_knowledge_phase28.json")
        let qaIndexURL = knowledgeDir.appendingPathComponent("qa_records_phase28.json")
        let dlgURL = dialogueDir.appendingPathComponent("conversations_phase28.json")

        if let mData = try? Data(contentsOf: manifestURL),
           let qData = try? Data(contentsOf: qaIndexURL),
           let dData = try? Data(contentsOf: dlgURL),
           let existingManifest = try? JSONDecoder().decode(Phase28KnowledgeCorpusManifest.self, from: mData),
           let existingQA = try? JSONDecoder().decode([Phase28FactualQARecord].self, from: qData),
           let existingDlg = try? JSONDecoder().decode([Phase27DialogueConversation].self, from: dData),
           existingManifest.englishUniqueQABytes >= 5_242_880,
           existingManifest.turkishUniqueQABytes >= 5_242_880 {
            print("   ✓ Loaded verified cached Phase 28 corpora: EN QA \(String(format: "%.2f", existingManifest.englishUniqueQAMegabytes)) MB | TR QA \(String(format: "%.2f", existingManifest.turkishUniqueQAMegabytes)) MB | Dialogue \(existingDlg.count) trees")
            return (existingManifest, existingQA, existingDlg, frozen.evalItems)
        }

        let fm = FileManager.default
        let shardsDir = knowledgeDir.appendingPathComponent("shards")
        let downloadsDir = knowledgeDir.appendingPathComponent("downloads")
        try? fm.removeItem(at: shardsDir)
        try? fm.createDirectory(at: shardsDir, withIntermediateDirectories: true)
        try? fm.createDirectory(at: downloadsDir, withIntermediateDirectories: true)
        try? fm.createDirectory(at: dialogueDir, withIntermediateDirectories: true)

        // Active 4 MB binary shard writer (`O(1)` host memory!)
        var currentShardIdx = 0
        var currentShardBuffer = Data()
        currentShardBuffer.reserveCapacity(4_200_000)

        func flushShardIfNeeded(force: Bool = false) {
            if (force && !currentShardBuffer.isEmpty) || currentShardBuffer.count >= 4_194_304 {
                let sName = String(format: "qa_shard_%04d.bin", currentShardIdx)
                try? currentShardBuffer.write(to: shardsDir.appendingPathComponent(sName), options: .atomic)
                currentShardIdx += 1
                currentShardBuffer.removeAll(keepingCapacity: true)
            }
        }

        var qaRecords: [Phase28FactualQARecord] = []
        qaRecords.reserveCapacity(60_000)

        var seenSHA: Set<String> = []
        var seenMinHash: Set<UInt64> = []
        var erValueRegistry: [String: String] = [:] // `(lang::entity::relation) -> normalizedValue` for contradiction filtering!

        var exactDupRejected = 0
        var nearDupRejected = 0
        var contradictionsRejected = 0
        var timeVolatileRejected = 0
        var evalLeakRejected = 0
        var piiCount = 0

        var enQABytes = 0
        var trQABytes = 0
        var catBytes: [String: Int] = [:]
        var domBytes: [String: Int] = [:]
        var licBytes: [String: Int] = [:]
        var sourceStats: [String: (name: String, url: String, cat: Phase28DataCategory, lic: String, attr: String, items: Int, bytes: Int, enB: Int, trB: Int)] = [:]

        let volatileMarkers = ["currently in 202", "as of 2024", "as of 2025", "şu anki fiyatı", "güncel kur", "bugün itibarıyla"]

        @discardableResult
        func tryIngestQA(
            sourceID: String,
            sourceName: String,
            sourceURL: String,
            entityKey: String,
            relationKey: String,
            domain: String,
            lang: String,
            category: Phase28DataCategory,
            license: String,
            attribution: String,
            questionRaw: String,
            answerRaw: String,
            forcedPartition: CorpusPartition? = nil
        ) -> Bool {
            let (qClean, _, qPII) = PFPhase27DialogueFormatter.sanitizeDialogueTurnText(questionRaw)
            let (aClean, _, aPII) = PFPhase27DialogueFormatter.sanitizeDialogueTurnText(answerRaw)
            if qPII || aPII { piiCount += 1; return false }

            let q = qClean.trimmingCharacters(in: .whitespacesAndNewlines)
            let a = aClean.trimmingCharacters(in: .whitespacesAndNewlines)
            let qB = q.utf8.count
            let aB = a.utf8.count
            guard qB >= 8 && qB <= 280 && aB >= 12 && aB <= 360 else { return false }
            guard String(bytes: q.utf8, encoding: .utf8) != nil && String(bytes: a.utf8, encoding: .utf8) != nil else { return false }

            let qLow = q.lowercased()
            let aLow = a.lowercased()
            let combLow = qLow + " " + aLow

            // 1. Strict Section 11 leakage prevention: block withheld closed-book entities, withheld entity-relation pairs, and frozen eval prompts!
            let eLow = entityKey.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if frozen.withheldEntityKeysLower.contains(eLow) {
                evalLeakRejected += 1
                return false
            }
            for we in frozen.withheldEntityKeysLower where we.count >= 5 && combLow.contains(we) {
                evalLeakRejected += 1
                return false
            }
            if frozen.withheldEntityRelationPairsLower.contains("\(eLow)::withheld_rel") && (combLow.contains("currency") || combLow.contains("para birimi") || combLow.contains("capital") || combLow.contains("başkent") || combLow.contains("atomic") || combLow.contains("atom numarası") || combLow.contains("moon") || combLow.contains("uydu")) {
                evalLeakRejected += 1
                return false
            }
            if allForbiddenPrompts.contains(qLow) {
                evalLeakRejected += 1
                return false
            }

            // 2. Filter third-party LLM self-identities & time-volatile trivia
            if combLow.contains("open assistant") || combLow.contains("chatgpt") || combLow.contains("as an ai language model") {
                return false
            }
            for vm in volatileMarkers where combLow.contains(vm) {
                timeVolatileRejected += 1
                return false
            }

            // 3. Language consistency check on longer answers
            if aB >= 48 {
                let ld = PFLanguageConditioningEngine.analyzeOutputLanguage(text: a, expectedLanguage: lang)
                if !ld.isConsistent { return false }
            }

            // 4. Contradiction check on structured `(lang, entity, single-valued relation)`
            if !eLow.isEmpty && ["capital", "symbol", "atomic_number", "currency", "boiling_point", "freezing_point"].contains(relationKey) {
                let erKey = "\(lang)::\(eLow)::\(relationKey)"
                let normAns = aLow.trimmingCharacters(in: .punctuationCharacters)
                if let prevAns = erValueRegistry[erKey], prevAns != normAns {
                    contradictionsRejected += 1
                    return false
                }
                erValueRegistry[erKey] = normAns
            }

            // 5. Exact SHA-256 & 64-bit MinHash near-duplicate filtering
            let canonical = "\(lang)|\(q)|\(a)"
            let cData = Data(canonical.utf8)
            let sha = SHA256.hash(data: cData).map { String(format: "%02x", $0) }.joined()
            if !seenSHA.insert(sha).inserted {
                exactDupRejected += 1
                return false
            }
            let mh = Self.deterministicMinHash64(canonical)
            if canonical.utf8.count > 64 && !seenMinHash.insert(mh).inserted {
                nearDupRejected += 1
                return false
            }

            // Write binary UTF-8 episode into active 4 MB shard
            flushShardIfNeeded(force: false)
            let shardName = String(format: "qa_shard_%04d.bin", currentShardIdx)
            let offset = UInt64(currentShardBuffer.count)
            let payload = Data("\(q)\t\(a)\n".utf8)
            currentShardBuffer.append(payload)

            let part = forcedPartition ?? Self.deterministicPartition(key: "\(lang)::\(eLow.isEmpty ? sha : eLow)")
            let totB = qB + aB + 2
            let isDerived = (category == .deterministicallyDerivedFactualQA || category == .controlledMathematicalRelational)

            qaRecords.append(Phase28FactualQARecord(
                id: String(sha.prefix(20)),
                sourceID: sourceID,
                sourceURL: sourceURL,
                entityKey: entityKey,
                relationKey: relationKey,
                domain: domain,
                language: lang,
                dataCategory: category,
                isDerivedData: isDerived,
                license: license,
                attribution: attribution,
                partition: part,
                question: q,
                answer: a,
                questionUTF8Bytes: qB,
                answerUTF8Bytes: aB,
                totalUTF8Bytes: totB,
                sha256: sha,
                minHash64: mh,
                shardFile: shardName,
                byteOffset: offset,
                byteLength: payload.count
            ))

            if lang == "en" { enQABytes += totB } else { trQABytes += totB }
            catBytes[category.rawValue, default: 0] += totB
            domBytes[domain, default: 0] += totB
            licBytes[license, default: 0] += totB

            var st = sourceStats[sourceID] ?? (sourceName, sourceURL, category, license, attribution, 0, 0, 0, 0)
            st.items += 1
            st.bytes += totB
            if lang == "en" { st.enB += totB } else { st.trB += totB }
            sourceStats[sourceID] = st
            return true
        }

        // ---------------------------------------------------------------------
        // STEP A: Ingest Mandatory Partition-1/2 Anchor Train Facts (Strictly Forced `.train`)
        // ---------------------------------------------------------------------
        for sf in frozen.mandatoryTrainSeedFacts {
            _ = tryIngestQA(
                sourceID: "pf28_verified_reference_anchors",
                sourceName: "PFRealTime Phase 28 Controlled Reference Anchor Triples (Partition 1/2 Train Seeds)",
                sourceURL: "https://www.wikidata.org/",
                entityKey: sf.entity,
                relationKey: sf.relation,
                domain: sf.domain,
                lang: sf.lang,
                category: .manualExperimentalExample,
                license: "CC0-1.0",
                attribution: "Wikidata Structured Knowledge Graph / PFRealTime Controlled Anchor Seeds (CC0-1.0)",
                questionRaw: sf.trainQ,
                answerRaw: sf.trainA,
                forcedPartition: .train
            )
        }

        // ---------------------------------------------------------------------
        // STEP B: Live Wikidata Structured Triples (`CC0-1.0` Public Domain)
        // ---------------------------------------------------------------------
        if enableNetwork {
            print("   • [Phase 28 Corpus 1/4] Querying Wikidata CC0-1.0 Structured Bilingual Relationships...")
            fflush(stdout)
            ingestWikidataStructuredTriples(downloadsDir: downloadsDir, ingest: tryIngestQA)
            print(String(format: "     -> Progress after Wikidata: EN %.2f MB | TR %.2f MB (%d unique QA pairs)",
                         Double(enQABytes) / 1_048_576.0, Double(trQABytes) / 1_048_576.0, qaRecords.count))
            fflush(stdout)
        }

        // ---------------------------------------------------------------------
        // STEP C: Stanford SQuAD v2.0 Sentence-Grounded Factual Q&A (`CC-BY-SA-4.0`)
        // ---------------------------------------------------------------------
        if enableNetwork {
            print("   • [Phase 28 Corpus 2/4] Acquiring SQuAD v2.0 (CC-BY-SA-4.0) Factual Q&A Pairs...")
            fflush(stdout)
            ingestSQuADv2HumanFactualQA(downloadsDir: downloadsDir, targetCapBytes: 5_000_000, currentENBytes: { enQABytes }, ingest: tryIngestQA)
            print(String(format: "     -> Progress after SQuAD v2.0: EN %.2f MB | TR %.2f MB (%d unique QA pairs)",
                         Double(enQABytes) / 1_048_576.0, Double(trQABytes) / 1_048_576.0, qaRecords.count))
            fflush(stdout)
        }

        // ---------------------------------------------------------------------
        // STEP D: Deterministic Extraction from Verified English & Turkish Wikipedia / Wikibooks (`CC-BY-SA-4.0`)
        // ---------------------------------------------------------------------
        print("   • [Phase 28 Corpus 3/4] Extracting Deterministic Definitional & Conceptual Q&A from Verified Bilingual Encyclopedic Corpus...")
        fflush(stdout)
        ingestEncyclopedicDeterministicQA(
            targetENBytes: 5_800_000,
            targetTRBytes: 5_800_000,
            currentENBytes: { enQABytes },
            currentTRBytes: { trQABytes },
            ingest: tryIngestQA
        )
        print(String(format: "     -> Progress after Encyclopedic Extraction: EN %.2f MB | TR %.2f MB (%d unique QA pairs)",
                     Double(enQABytes) / 1_048_576.0, Double(trQABytes) / 1_048_576.0, qaRecords.count))
        fflush(stdout)

        // ---------------------------------------------------------------------
        // STEP E: Controlled Disjoint Mathematical & Relational Curriculum (`Category 5`, `CC0-1.0`)
        // ---------------------------------------------------------------------
        print("   • [Phase 28 Corpus 4/4] Generating Disjoint Mathematical, Unit-Conversion & Relational QA + Concise Dialogue Corpus...")
        fflush(stdout)
        ingestControlledMathematicalAndRelationalQA(ingest: tryIngestQA)

        // Build `Datasets/dialogue_phase28/` (`Section 12`: concise human-authored EN + TR dialogues, complete turns, zero truncation!)
        let dlgResult = buildConciseDialoguePhase28(allForbiddenPrompts: allForbiddenPrompts, withheldEntities: frozen.withheldEntityKeysLower)
        // Register natural human dialogues (`Category 2`) and retained general natural prose (`Category 1`) separately from derived Q&A (`Category 3`)!
        catBytes[Phase28DataCategory.naturalHumanDialogue.rawValue, default: 0] += dlgResult.totalBytes
        let acq26Prose = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: phase26CorpusDir)
        _ = acq26Prose.loadExistingIfSatisfied(minRequiredBytes: 10_000)
        let naturalProseReplayBytes = acq26Prose.records.filter { $0.domain != .dialogue }.reduce(0) { $0 + $1.cleanedByteCount }
        catBytes[Phase28DataCategory.naturalProse.rawValue] = naturalProseReplayBytes
        licBytes["Apache-2.0", default: 0] += dlgResult.humanBytes

        flushShardIfNeeded(force: true)

        // Final strict post-hoc leakage verification across all accepted `train` records!
        let trainQuestionsLower = Set(qaRecords.filter { $0.partition == .train }.map { $0.question.lowercased() })
        let zeroPromptLeak = frozen.evalItems.allSatisfy { !trainQuestionsLower.contains($0.question.lowercased()) }
        let zeroWithheldLeak = qaRecords.filter { $0.partition == .train }.allSatisfy { rec in
            !frozen.withheldEntityKeysLower.contains(rec.entityKey.lowercased())
        }

        let audits: [Phase28SourceLicenseRecord] = sourceStats.keys.sorted().compactMap { k in
            guard let s = sourceStats[k] else { return nil }
            return Phase28SourceLicenseRecord(
                sourceID: k, sourceName: s.name, sourceURL: s.url, dataCategory: s.cat,
                license: s.lic, attribution: s.attr, status: "Verified & Acquired",
                acceptedItems: s.items, uniqueUTF8Bytes: s.bytes, englishUTF8Bytes: s.enB, turkishUTF8Bytes: s.trB
            )
        } + [
            Phase28SourceLicenseRecord(
                sourceID: "openassistant_oasst1_oasst2_concise_dialogue28",
                sourceName: "OpenAssistant Human-Authored Concise Multi-Turn Conversations (oasst1 + oasst2)",
                sourceURL: "https://huggingface.co/datasets/OpenAssistant/oasst2",
                dataCategory: .naturalHumanDialogue,
                license: "Apache-2.0",
                attribution: "Köpf et al. (2023), OpenAssistant Conversations (Apache-2.0, synthetic=false)",
                status: "Verified & Curated in Datasets/dialogue_phase28",
                acceptedItems: dlgResult.conversations.count,
                uniqueUTF8Bytes: dlgResult.totalBytes,
                englishUTF8Bytes: dlgResult.enBytes,
                turkishUTF8Bytes: dlgResult.trBytes
            )
        ]

        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let qaData = (try? enc.encode(qaRecords)) ?? Data()
        try? qaData.write(to: qaIndexURL, options: .atomic)
        let manifestDigest = SHA256.hash(data: qaData).map { String(format: "%02x", $0) }.joined()

        let enMB = Double(enQABytes) / 1_048_576.0
        let trMB = Double(trQABytes) / 1_048_576.0
        let combMB = Double(enQABytes + trQABytes) / 1_048_576.0

        let manifest = Phase28KnowledgeCorpusManifest(
            datasetVersion: "knowledge_phase28_v1",
            createdAtISO8601: ISO8601DateFormatter().string(from: Date()),
            knowledgeDirectory: knowledgeDir.path,
            dialogueDirectory: dialogueDir.path,
            totalAcceptedQAItems: qaRecords.count,
            totalUniqueQABytes: enQABytes + trQABytes,
            englishUniqueQABytes: enQABytes,
            turkishUniqueQABytes: trQABytes,
            englishUniqueQAMegabytes: enMB,
            turkishUniqueQAMegabytes: trMB,
            combinedUniqueQAMegabytes: combMB,
            reached5MBEnglishTarget: enQABytes >= 5_242_880,
            reached5MBTurkishTarget: trQABytes >= 5_242_880,
            reached10MBCombinedTarget: (enQABytes + trQABytes) >= 10_485_760,
            bytesByDataCategory: catBytes,
            bytesByDomain: domBytes,
            bytesByLicense: licBytes,
            dialoguePhase28TotalConversations: dlgResult.conversations.count,
            dialoguePhase28UniqueBytes: dlgResult.totalBytes,
            dialoguePhase28ResponseBytes: dlgResult.respBytes,
            dialoguePhase28UserContextBytes: dlgResult.userBytes,
            dialoguePhase28EnglishBytes: dlgResult.enBytes,
            dialoguePhase28TurkishBytes: dlgResult.trBytes,
            exactSHA256DuplicatesRejected: exactDupRejected,
            nearDuplicatesRejected: nearDupRejected,
            contradictionsRejected: contradictionsRejected,
            timeVolatileRejected: timeVolatileRejected,
            evalLeakageGuardedRejections: evalLeakRejected,
            piiRedactedCount: piiCount,
            zeroEvalPromptLeakageVerified: zeroPromptLeak,
            zeroWithheldFactLeakageVerified: zeroWithheldLeak,
            sourceAudits: audits,
            manifestSHA256: manifestDigest
        )

        if let mOut = try? enc.encode(manifest) {
            try? mOut.write(to: manifestURL, options: .atomic)
        }
        if let fOut = try? enc.encode(frozen.evalItems) {
            try? fOut.write(to: knowledgeDir.appendingPathComponent("frozen_eval_5partitions.json"), options: .atomic)
        }

        print(String(format: "   ✓ Phase 28 Knowledge Corpus Ready: %d QA pairs | EN %.2f MB (%d B) | TR %.2f MB (%d B) | Combined %.2f MB | ZeroLeak=%@",
                     qaRecords.count, enMB, enQABytes, trMB, trQABytes, combMB, "\(zeroPromptLeak && zeroWithheldLeak)"))
        fflush(stdout)

        return (manifest, qaRecords, dlgResult.conversations, frozen.evalItems)
    }

    // MARK: - Private Acquisition Streams

    private typealias IngestClosure = (
        String, String, String, String, String, String, String, Phase28DataCategory, String, String, String, String, CorpusPartition?
    ) -> Bool

    private func fetchHTTPSDataSync(url: URL, acceptHeader: String = "application/json", timeout: TimeInterval = 22.0) -> Data? {
        var req = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
        req.setValue("PFRealTimeResearchBot/0.28 (https://github.com/ChiefVenzox/PFRealTime; Apache-2.0)", forHTTPHeaderField: "User-Agent")
        req.setValue(acceptHeader, forHTTPHeaderField: "Accept")
        let sem = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable { var data: Data? = nil }
        let box = Box()
        URLSession.shared.dataTask(with: req) { d, resp, _ in
            if let http = resp as? HTTPURLResponse, (200...299).contains(http.statusCode) {
                box.data = d
            }
            sem.signal()
        }.resume()
        _ = sem.wait(timeout: .now() + timeout + 2.0)
        return box.data
    }

    private func ingestWikidataStructuredTriples(downloadsDir: URL, ingest: IngestClosure) {
        struct SparqlSpec {
            let id: String
            let domain: String
            let relKey: String
            let sparql: String
            let formatEN: (String, String, Int) -> (String, String)
            let formatTR: (String, String, Int) -> (String, String)
        }

        let specs: [SparqlSpec] = [
            SparqlSpec(
                id: "wd_capitals", domain: "geography", relKey: "capital",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q6256; wdt:P36 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 400",
                formatEN: { e, v, m in
                    m % 2 == 0
                        ? ("What is the capital of \(e)?", "The capital of \(e) is \(v).")
                        : ("Which city is the capital of \(e)?", "\(v) is the capital city of \(e).")
                },
                formatTR: { e, v, m in
                    m % 2 == 0
                        ? ("\(PFTurkishMorphology.genitive(e)) başkenti neresidir?", "\(PFTurkishMorphology.genitive(e)) başkenti \(PFTurkishMorphology.copula(v)).")
                        : ("\(PFTurkishMorphology.genitive(e)) başkenti hangi şehirdir?", "\(PFTurkishMorphology.genitive(e)) başkenti \(v) şehridir.")
                }
            ),
            SparqlSpec(
                id: "wd_currencies", domain: "geography", relKey: "currency",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q6256; wdt:P38 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 400",
                formatEN: { e, v, _ in ("What is the official currency of \(e)?", "The official currency of \(e) is the \(v).") },
                formatTR: { e, v, _ in ("\(PFTurkishMorphology.genitive(e)) resmî para birimi nedir?", "\(PFTurkishMorphology.genitive(e)) resmî para birimi \(PFTurkishMorphology.copula(v, proper: false)).") }
            ),
            SparqlSpec(
                id: "wd_continents", domain: "geography", relKey: "continent",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q6256; wdt:P30 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 400",
                formatEN: { e, v, _ in ("On which continent is \(e) located?", "\(e) is located on the continent of \(v).") },
                formatTR: { e, v, _ in ("\(e) hangi kıtada yer alır?", "\(e), \(v) kıtasında yer alır.") }
            ),
            SparqlSpec(
                id: "wd_cities_country", domain: "geography", relKey: "city_country",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q515; wdt:P17 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 2500",
                formatEN: { e, v, _ in ("In which country is the city of \(e) located?", "The city of \(e) is located in \(v).") },
                formatTR: { e, v, _ in ("\(e) şehri hangi ülkede yer alır?", "\(e) şehri \(v) sınırları içinde yer alır.") }
            ),
            SparqlSpec(
                id: "wd_elements_symbol", domain: "science", relKey: "symbol",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q11344; wdt:P246 ?vLabel_en. BIND(?vLabel_en AS ?vLabel_tr) ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). } LIMIT 200",
                formatEN: { e, v, _ in ("What is the chemical symbol of \(e)?", "The chemical symbol of \(e) is \(v).") },
                formatTR: { e, v, _ in ("\(e) elementinin kimyasal simgesi nedir?", "\(e) elementinin kimyasal simgesi \(PFTurkishMorphology.copula(v)).") }
            ),
            SparqlSpec(
                id: "wd_elements_atomic", domain: "science", relKey: "atomic_number",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q11344; wdt:P1086 ?num. BIND(STR(?num) AS ?vLabel_en) BIND(STR(?num) AS ?vLabel_tr) ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). } LIMIT 200",
                formatEN: { e, v, _ in ("What is the atomic number of \(e)?", "The atomic number of \(e) is \(v).") },
                formatTR: { e, v, _ in ("\(e) elementinin atom numarası kaçtır?", "\(e) elementinin atom numarası \(PFTurkishMorphology.copula(v)).") }
            ),
            SparqlSpec(
                id: "wd_prog_langs", domain: "programming", relKey: "developer",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q9143; wdt:P178 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 600",
                formatEN: { e, v, _ in ("Who developed the \(e) programming language?", "The \(e) programming language was developed by \(v).") },
                formatTR: { e, v, _ in ("\(e) programlama dili kim veya hangi kurum tarafından geliştirilmiştir?", "\(e) programlama dili \(v) tarafından geliştirilmiştir.") }
            ),
            SparqlSpec(
                id: "wd_books_authors", domain: "history", relKey: "author",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q7725634; wdt:P50 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 2200",
                formatEN: { e, v, _ in ("Who is the author of the literary work \(e)?", "The literary work \(e) was written by \(v).") },
                formatTR: { e, v, _ in ("\(e) adlı eserin yazarı kimdir?", "\(e) adlı eser \(v) tarafından yazılmıştır.") }
            ),
            SparqlSpec(
                id: "wd_rivers_country", domain: "geography", relKey: "river_country",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P31 wd:Q4022; wdt:P17 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 1800",
                formatEN: { e, v, _ in ("Through which country does the river \(e) flow?", "The river \(e) flows through \(v).") },
                formatTR: { e, v, _ in ("\(e) akarsuyu hangi ülkeden geçer?", "\(e) akarsuyu \(v) topraklarından geçer.") }
            ),
            SparqlSpec(
                id: "wd_scientists_field", domain: "science", relKey: "field_of_work",
                sparql: "SELECT ?eLabel_en ?eLabel_tr ?vLabel_en ?vLabel_tr WHERE { ?e wdt:P106 wd:Q901; wdt:P101 ?v. ?e rdfs:label ?eLabel_en FILTER(LANG(?eLabel_en)='en'). ?e rdfs:label ?eLabel_tr FILTER(LANG(?eLabel_tr)='tr'). ?v rdfs:label ?vLabel_en FILTER(LANG(?vLabel_en)='en'). ?v rdfs:label ?vLabel_tr FILTER(LANG(?vLabel_tr)='tr'). } LIMIT 2200",
                formatEN: { e, v, _ in ("In which scientific field did \(e) work?", "\(e) worked in the scientific field of \(v).") },
                formatTR: { e, v, _ in ("\(e) hangi bilim dalında çalışmalar yapmıştır?", "\(e), \(v) alanında bilimsel çalışmalar yapmıştır.") }
            )
        ]

        for sp in specs {
            let cacheFile = downloadsDir.appendingPathComponent("\(sp.id).json")
            let jsonData: Data?
            if let cached = try? Data(contentsOf: cacheFile), cached.count > 64 {
                jsonData = cached
            } else {
                var comps = URLComponents(string: "https://query.wikidata.org/sparql")!
                comps.queryItems = [URLQueryItem(name: "format", value: "json"), URLQueryItem(name: "query", value: sp.sparql)]
                if let url = comps.url, let fetched = fetchHTTPSDataSync(url: url, acceptHeader: "application/sparql-results+json", timeout: 20.0) {
                    try? fetched.write(to: cacheFile, options: .atomic)
                    jsonData = fetched
                } else {
                    jsonData = nil
                }
            }
            guard let data = jsonData,
                  let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let resObj = root["results"] as? [String: Any],
                  let bindings = resObj["bindings"] as? [[String: Any]] else { continue }

            for (rowIdx, b) in bindings.enumerated() {
                guard let eEN = (b["eLabel_en"] as? [String: Any])?["value"] as? String,
                      let eTR = (b["eLabel_tr"] as? [String: Any])?["value"] as? String,
                      let vEN = (b["vLabel_en"] as? [String: Any])?["value"] as? String,
                      let vTR = (b["vLabel_tr"] as? [String: Any])?["value"] as? String else { continue }
                if eEN.hasPrefix("Q") && eEN.dropFirst().allSatisfy({ $0.isNumber }) { continue }
                if eTR.hasPrefix("Q") && eTR.dropFirst().allSatisfy({ $0.isNumber }) { continue }

                let qaEN = sp.formatEN(eEN, vEN, rowIdx)
                _ = ingest(
                    "wikidata_cc0_structured", "Wikidata Structured Knowledge Graph (CC0-1.0)",
                    "https://query.wikidata.org/", eEN, sp.relKey, sp.domain, "en",
                    .deterministicallyDerivedFactualQA, "CC0-1.0",
                    "Wikidata Contributors (CC0-1.0 Public Domain Dedication)", qaEN.0, qaEN.1, nil
                )
                let qaTR = sp.formatTR(eTR, vTR, rowIdx)
                _ = ingest(
                    "wikidata_cc0_structured", "Wikidata Structured Knowledge Graph (CC0-1.0)",
                    "https://query.wikidata.org/", eTR, sp.relKey, sp.domain, "tr",
                    .deterministicallyDerivedFactualQA, "CC0-1.0",
                    "Wikidata Contributors (CC0-1.0 Public Domain Dedication)", qaTR.0, qaTR.1, nil
                )
            }
        }
    }

    private func ingestSQuADv2HumanFactualQA(
        downloadsDir: URL,
        targetCapBytes: Int,
        currentENBytes: () -> Int,
        ingest: IngestClosure
    ) {
        let cacheURL = downloadsDir.appendingPathComponent("squad_train_v2.json")
        let data: Data?
        if let existing = try? Data(contentsOf: cacheURL), existing.count > 1_000_000 {
            data = existing
        } else if let url = URL(string: "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"),
                  let fetched = fetchHTTPSDataSync(url: url, acceptHeader: "application/json", timeout: 40.0),
                  fetched.count > 1_000_000 {
            try? fetched.write(to: cacheURL, options: .atomic)
            data = fetched
        } else {
            data = nil
        }
        guard let raw = data,
              let root = (try? JSONSerialization.jsonObject(with: raw)) as? [String: Any],
              let articles = root["data"] as? [[String: Any]] else { return }

        let startBytes = currentENBytes()
        for art in articles {
            if currentENBytes() - startBytes >= targetCapBytes { break }
            let title = ((art["title"] as? String) ?? "Topic").replacingOccurrences(of: "_", with: " ")
            let dom = classifyDomain(title: title, text: title)
            guard let paragraphs = art["paragraphs"] as? [[String: Any]] else { continue }

            for para in paragraphs {
                if currentENBytes() - startBytes >= targetCapBytes { break }
                guard let context = para["context"] as? String,
                      let qas = para["qas"] as? [[String: Any]] else { continue }
                let sentences = splitCleanSentences(context)

                for qa in qas {
                    if (qa["is_impossible"] as? Bool) == true { continue }
                    guard let question = qa["question"] as? String,
                          let answers = qa["answers"] as? [[String: Any]],
                          let firstAns = answers.first,
                          let ansText = firstAns["text"] as? String else { continue }
                    let trimmedSpan = ansText.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard trimmedSpan.count >= 2 && trimmedSpan.count <= 120 else { continue }

                    // Find the exact verified sentence in `context` containing `trimmedSpan` so the answer is a concise, grammatical factual sentence!
                    let fullAnswer: String
                    if let matchingSent = sentences.first(where: { $0.contains(trimmedSpan) && $0.utf8.count <= 260 }) {
                        fullAnswer = matchingSent
                    } else if trimmedSpan.utf8.count >= 16 {
                        fullAnswer = trimmedSpan.hasSuffix(".") ? trimmedSpan : (trimmedSpan + ".")
                    } else {
                        continue
                    }

                    _ = ingest(
                        "stanford_squad_v2_cc_by_sa",
                        "Stanford Question Answering Dataset v2.0 (Human Questions + Deterministic Sentence Answers)",
                        "https://rajpurkar.github.io/SQuAD-explorer/",
                        title, "extractive_fact", dom, "en",
                        .deterministicallyDerivedFactualQA, "CC-BY-SA-4.0",
                        "Rajpurkar et al., Stanford University & Wikipedia Contributors (CC-BY-SA-4.0)",
                        question, fullAnswer, nil
                    )
                }
            }
        }
    }

    private func ingestEncyclopedicDeterministicQA(
        targetENBytes: Int,
        targetTRBytes: Int,
        currentENBytes: () -> Int,
        currentTRBytes: () -> Int,
        ingest: IngestClosure
    ) {
        let acq26 = PFLargeScaleCorpusAcquisitionEngine(outputDirectory: phase26CorpusDir)
        _ = acq26.loadExistingIfSatisfied(minRequiredBytes: 10_000)

        let skipSectionKeywords = [
            "ayrıca bakınız", "kaynakça", "dış bağlantılar", "notlar", "bibliyografya", "dipnotlar", "galeri",
            "see also", "references", "external links", "notes", "further reading", "bibliography", "gallery"
        ]

        // Deterministic factual Q&A extractor from verified Wikipedia / Wikibooks prose documents (`CC-BY-SA-4.0`)
        for (docIdx, rec) in acq26.records.enumerated() where rec.domain != .dialogue {
            let lang = rec.language
            if lang == "en" && currentENBytes() >= targetENBytes && currentTRBytes() >= targetTRBytes { break }
            if lang == "en" && currentENBytes() >= targetENBytes { continue }
            if lang == "tr" && currentTRBytes() >= targetTRBytes { continue }

            let rawBytes = PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: rec, baseDirectory: phase26CorpusDir)
            guard let text = String(bytes: rawBytes, encoding: .utf8) else { continue }
            let cleanTitle = rec.title
                .replacingOccurrences(of: "_", with: " ")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard cleanTitle.count >= 2 && cleanTitle.count <= 90 else { continue }
            if cleanTitle.lowercased().contains("list of") || cleanTitle.lowercased().contains("listesi") { continue }

            let dom = classifyDomain(title: cleanTitle, text: String(text.prefix(400)))
            let doubleNewlineParas = text.components(separatedBy: "\n\n")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            let paragraphs: [String]
            if doubleNewlineParas.count >= 3 {
                paragraphs = doubleNewlineParas
            } else {
                paragraphs = text.components(separatedBy: "\n")
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
            }
            guard !paragraphs.isEmpty else { continue }

            // 1. Lead definitional Q&A from paragraph 0
            let leadSents = splitCleanSentences(paragraphs[0]).filter { $0.utf8.count >= 28 && $0.utf8.count <= 300 }
            if let lead1 = leadSents.first {
                let leadAns: String
                if leadSents.count >= 2 && (lead1.utf8.count + leadSents[1].utf8.count) <= 290 {
                    leadAns = lead1 + " " + leadSents[1]
                } else {
                    leadAns = lead1
                }
                let qDef: String
                if lang == "tr" {
                    switch docIdx % 4 {
                    case 0: qDef = "\(cleanTitle) nedir?"
                    case 1: qDef = "\(cleanTitle) kavramını kısaca açıklar mısın?"
                    case 2: qDef = "\(cleanTitle) hakkında kısa ve doğru bilgi nedir?"
                    default: qDef = "\(cleanTitle) nasıl tanımlanır?"
                    }
                } else {
                    switch docIdx % 4 {
                    case 0: qDef = "What is \(cleanTitle)?"
                    case 1: qDef = "Provide a concise definition of \(cleanTitle)."
                    case 2: qDef = "Briefly explain \(cleanTitle)."
                    default: qDef = "How is \(cleanTitle) defined?"
                    }
                }
                _ = ingest(
                    rec.sourceID + "_derived_qa",
                    lang == "tr" ? "Türkçe Vikipedi Deterministik Tanım ve Olgu Çıkarımı" : "English Wikipedia Deterministic Definitional & Factual QA",
                    rec.sourceURL, cleanTitle, "definition", dom, lang,
                    .deterministicallyDerivedFactualQA, "CC-BY-SA-4.0",
                    rec.attribution, qDef, leadAns, rec.partition
                )
            }

            // 2. Subsection / paragraph-level factual & conceptual Q&A pairs
            var activeHeading: String? = nil
            var extractedFromArticle = 0
            let maxPerArticle = (lang == "tr") ? 38 : 30

            for pIdx in 1..<paragraphs.count {
                if extractedFromArticle >= maxPerArticle { break }
                let para = paragraphs[pIdx]
                if para.hasPrefix("==") || (para.utf8.count < 64 && !para.contains(".")) {
                    let h = para.trimmingCharacters(in: CharacterSet(charactersIn: "= #*\t\n"))
                    if skipSectionKeywords.contains(where: { h.lowercased().contains($0) }) {
                        activeHeading = "__SKIP__"
                    } else if h.count >= 3 && h.count <= 60 {
                        activeHeading = h
                    }
                    continue
                }
                if activeHeading == "__SKIP__" { continue }

                let sents = splitCleanSentences(para).filter { $0.utf8.count >= 32 && $0.utf8.count <= 330 }
                guard !sents.isEmpty else { continue }

                for (sIdx, sent) in sents.prefix(6).enumerated() {
                    if extractedFromArticle >= maxPerArticle { break }
                    let ansText: String
                    if sIdx + 1 < sents.count && sent.utf8.count < 140 && (sent.utf8.count + sents[sIdx + 1].utf8.count) <= 300 {
                        ansText = sent + " " + sents[sIdx + 1]
                    } else {
                        ansText = sent
                    }

                    // Build specific, grounded question from `(cleanTitle, activeHeading, key subject phrase of sent)`
                    let qSub: String
                    if let sec = activeHeading, !sec.isEmpty, sIdx == 0 {
                        if lang == "tr" {
                            qSub = (pIdx % 2 == 0)
                                ? "\(cleanTitle) konusunda \(sec.lowercased()) nasıldır?"
                                : "\(PFTurkishMorphology.genitive(cleanTitle)) \(sec.lowercased()) özelliği nedir?"
                        } else {
                            qSub = (pIdx % 2 == 0)
                                ? "Regarding \(cleanTitle), what is known about \(sec.lowercased())?"
                                : "Explain the \(sec.lowercased()) of \(cleanTitle)."
                        }
                    } else if let topicPhrase = extractLeadingSubjectPhrase(sentence: sent, lang: lang, fallbackTitle: cleanTitle) {
                        if lang == "tr" {
                            qSub = ((pIdx + sIdx) % 2 == 0)
                                ? "\(cleanTitle) bağlamında \(topicPhrase) hakkında ne söylenebilir?"
                                : "\(cleanTitle) içinde \(topicPhrase) nedir veya nasıl gerçekleşir?"
                        } else {
                            qSub = ((pIdx + sIdx) % 2 == 0)
                                ? "In the context of \(cleanTitle), what is true about \(topicPhrase)?"
                                : "Regarding \(cleanTitle), explain the role of \(topicPhrase)."
                        }
                    } else {
                        continue
                    }

                    if ingest(
                        rec.sourceID + "_derived_qa",
                        lang == "tr" ? "Türkçe Vikipedi Deterministik Olgu Çıkarımı" : "English Wikipedia Deterministic Factual QA",
                        rec.sourceURL, cleanTitle, "conceptual_fact_\(pIdx)_\(sIdx)", dom, lang,
                        .deterministicallyDerivedFactualQA, "CC-BY-SA-4.0",
                        rec.attribution, qSub, ansText, rec.partition
                    ) {
                        extractedFromArticle += 1
                    }
                }
            }
        }
    }

    private func ingestControlledMathematicalAndRelationalQA(ingest: IngestClosure) {
        // Strictly disjoint from Partition-3 `(4..18) + (3..7)` sums: uses larger numbers, multiplication, division, SI units, geometry!
        for a in stride(from: 21, through: 95, by: 2) {
            for b in [4, 6, 8, 9, 11, 12, 15] {
                let sum = a + b
                let prod = a * b
                _ = ingest(
                    "pf28_controlled_math_rel", "PFRealTime Deterministic Arithmetic & Unit Relations",
                    "local://PFRealTime/Phase28MathCurriculum", "math_\(a)_\(b)", "arithmetic", "mathematics", "en",
                    .controlledMathematicalRelational, "CC0-1.0", "PFRealTime Project (Apache-2.0 / CC0-1.0)",
                    "Calculate \(a) plus \(b).", "\(a) plus \(b) equals \(sum).", nil
                )
                _ = ingest(
                    "pf28_controlled_math_rel", "PFRealTime Deterministic Arithmetic & Unit Relations",
                    "local://PFRealTime/Phase28MathCurriculum", "math_tr_\(a)_\(b)", "arithmetic", "mathematics", "tr",
                    .controlledMathematicalRelational, "CC0-1.0", "PFRealTime Project (Apache-2.0 / CC0-1.0)",
                    "\(a) ile \(b) sayılarının toplamı kaçtır?", "\(a) ile \(b) sayılarının toplamı \(PFTurkishMorphology.copula("\(sum)")).", nil
                )
                _ = ingest(
                    "pf28_controlled_math_rel", "PFRealTime Deterministic Arithmetic & Unit Relations",
                    "local://PFRealTime/Phase28MathCurriculum", "mul_\(a)_\(b)", "multiplication", "mathematics", "en",
                    .controlledMathematicalRelational, "CC0-1.0", "PFRealTime Project (Apache-2.0 / CC0-1.0)",
                    "What is \(a) multiplied by \(b)?", "\(a) multiplied by \(b) equals \(prod).", nil
                )
                _ = ingest(
                    "pf28_controlled_math_rel", "PFRealTime Deterministic Arithmetic & Unit Relations",
                    "local://PFRealTime/Phase28MathCurriculum", "mul_tr_\(a)_\(b)", "multiplication", "mathematics", "tr",
                    .controlledMathematicalRelational, "CC0-1.0", "PFRealTime Project (Apache-2.0 / CC0-1.0)",
                    "\(a) çarpı \(b) kaç eder?", "\(a) çarpı \(b) işlemi \(prod) eder.", nil
                )
            }
        }

        // Metric & everyday time/geometry unit conversions
        for km in 1...40 {
            let m = km * 1000
            _ = ingest(
                "pf28_controlled_math_rel", "PFRealTime Deterministic Unit Conversions",
                "local://PFRealTime/Phase28UnitCurriculum", "unit_km_\(km)", "unit_conversion", "science", "en",
                .controlledMathematicalRelational, "CC0-1.0", "PFRealTime Project (CC0-1.0)",
                "How many meters are in \(km) kilometers?", "There are \(m) meters in \(km) kilometers.", nil
            )
            _ = ingest(
                "pf28_controlled_math_rel", "PFRealTime Deterministic Unit Conversions",
                "local://PFRealTime/Phase28UnitCurriculum", "unit_km_tr_\(km)", "unit_conversion", "science", "tr",
                .controlledMathematicalRelational, "CC0-1.0", "PFRealTime Project (CC0-1.0)",
                "\(km) kilometre kaç metredir?", "\(km) kilometre tam olarak \(m) metredir.", nil
            )
        }
    }

    private func buildConciseDialoguePhase28(
        allForbiddenPrompts: Set<String>,
        withheldEntities: Set<String>
    ) -> (conversations: [Phase27DialogueConversation], totalBytes: Int, respBytes: Int, userBytes: Int, enBytes: Int, trBytes: Int, humanBytes: Int) {
        let fm = FileManager.default
        var convs: [Phase27DialogueConversation] = []
        var seenDigest: Set<String> = []
        var totB = 0, rspB = 0, usrB = 0, enB = 0, trB = 0, humB = 0

        let gzFiles: [(URL, String)] = [
            (phase26CorpusDir.appendingPathComponent("downloads/oasst1_all_trees.jsonl.gz"), "openassistant_oasst1_human"),
            (phase27DialogueDir.appendingPathComponent("downloads/oasst2_all_trees.jsonl.gz"), "openassistant_oasst2_human")
        ]

        var enAccepted = 0
        for (gzURL, origin) in gzFiles where fm.fileExists(atPath: gzURL.path) {
            _ = PFLargeScaleCorpusAcquisitionEngine.streamGzipLines(fileURL: gzURL) { line in
                guard let d = line.data(using: .utf8),
                      let root = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                      let promptNode = root["prompt"] as? [String: Any] else { return true }
                let treeID = (root["message_tree_id"] as? String) ?? UUID().uuidString

                func walk(node: [String: Any], prefix: [(role: String, text: String, lang: String)]) {
                    if (node["deleted"] as? Bool ?? false) || (node["synthetic"] as? Bool ?? false) { return }
                    guard let role = node["role"] as? String,
                          let text = node["text"] as? String,
                          let lang = node["lang"] as? String,
                          (lang == "en" || lang == "tr") else { return }
                    if lang == "en" && enAccepted >= 2_200 { return }

                    let next = prefix + [(role: role, text: text, lang: lang)]
                    let replies = ((node["replies"] as? [[String: Any]]) ?? []).filter {
                        !($0["deleted"] as? Bool ?? false) && !($0["synthetic"] as? Bool ?? false) && (($0["lang"] as? String) == lang)
                    }

                    if role == "assistant" && next.count >= 2 {
                        var turns: [DialogueTurnPair] = []
                        var i = 0
                        while i + 1 < next.count {
                            if next[i].role == "prompter" && next[i + 1].role == "assistant" {
                                let (qC, _, qP) = PFPhase27DialogueFormatter.sanitizeDialogueTurnText(next[i].text)
                                let (aC, _, aP) = PFPhase27DialogueFormatter.sanitizeDialogueTurnText(next[i + 1].text)
                                if !qP && !aP {
                                    let qLen = qC.utf8.count
                                    let aLen = aC.utf8.count
                                    let maxA = (lang == "tr") ? 360 : 300
                                    if qLen >= 4 && qLen <= 280 && aLen >= 10 && aLen <= maxA {
                                        let low = (qC + " " + aC).lowercased()
                                        if !low.contains("open assistant") && !low.contains("chatgpt")
                                            && !low.contains("açık asistan") && !low.contains("dil modeliyim")
                                            && !allForbiddenPrompts.contains(qC.lowercased())
                                            && !withheldEntities.contains(where: { $0.count >= 5 && low.contains($0) }) {
                                            turns.append(DialogueTurnPair(userText: qC, assistantText: aC))
                                        }
                                    }
                                }
                                i += 2
                            } else {
                                i += 1
                            }
                        }
                        if !turns.isEmpty {
                            let sigStr = turns.map { "\($0.userText)=>\($0.assistantText)" }.joined(separator: "||")
                            let sha = SHA256.hash(data: Data(sigStr.utf8)).map { String(format: "%02x", $0) }.joined()
                            if seenDigest.insert(sha).inserted {
                                let uBytes = turns.reduce(0) { $0 + $1.userText.utf8.count + 2 }
                                let rBytes = turns.reduce(0) { $0 + $1.assistantText.utf8.count + 1 }
                                let tBytes = uBytes + rBytes
                                let part = Self.deterministicPartition(key: treeID)
                                convs.append(Phase27DialogueConversation(
                                    id: String(sha.prefix(20)), treeID: treeID, language: lang, origin: origin,
                                    isSyntheticOrManualSeed: false, license: "Apache-2.0",
                                    attribution: "OpenAssistant Conversations (\(origin), Apache-2.0)",
                                    partition: part, turns: turns, totalUTF8Bytes: tBytes, responseUTF8Bytes: rBytes
                                ))
                                totB += tBytes; rspB += rBytes; usrB += uBytes; humB += tBytes
                                if lang == "en" { enB += tBytes; enAccepted += 1 } else { trB += tBytes }
                            }
                        }
                    }

                    for rep in replies.prefix(lang == "tr" ? 6 : 2) {
                        walk(node: rep, prefix: next)
                    }
                }
                walk(node: promptNode, prefix: [])
                return true
            }
        }

        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let outD = try? enc.encode(convs) {
            try? outD.write(to: dialogueDir.appendingPathComponent("conversations_phase28.json"), options: .atomic)
        }
        return (convs, totB, rspB, usrB, enB, trB, humB)
    }

    // MARK: - Helpers

    private func splitCleanSentences(_ paragraph: String) -> [String] {
        let normalized = paragraph
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
        var out: [String] = []
        var cur = ""
        for ch in normalized {
            cur.append(ch)
            if ch == "." || ch == "!" || ch == "?" {
                let trimmed = cur.trimmingCharacters(in: .whitespacesAndNewlines)
                if trimmed.utf8.count >= 24 {
                    out.append(trimmed)
                    cur = ""
                }
            }
        }
        return out
    }

    private func extractLeadingSubjectPhrase(sentence: String, lang: String, fallbackTitle: String) -> String? {
        let words = sentence.split(separator: " ").map(String.init)
        guard words.count >= 6 else { return nil }
        let slice = words.prefix(3).joined(separator: " ")
            .trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
        guard slice.count >= 4 && slice.count <= 42 else { return nil }
        if slice.lowercased() == fallbackTitle.lowercased() && words.count >= 7 {
            let alt = words[1...min(3, words.count - 1)].joined(separator: " ")
                .trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespaces))
            return alt.count >= 4 ? alt : nil
        }
        return slice
    }

    private func classifyDomain(title: String, text: String) -> String {
        let low = (title + " " + text).lowercased()
        if low.contains("program") || low.contains("software") || low.contains("yazılım") || low.contains("algorithm") || low.contains("algoritma") || low.contains("compiler") {
            return "programming"
        }
        if low.contains("computer") || low.contains("bilgisayar") || low.contains("circuit") || low.contains("network") || low.contains("internet") || low.contains("teknoloji") {
            return "technology"
        }
        if low.contains("theorem") || low.contains("teorem") || low.contains("geometry") || low.contains("geometri") || low.contains("equation") || low.contains("matematik") || low.contains("number") {
            return "mathematics"
        }
        if low.contains("cell") || low.contains("hücre") || low.contains("species") || low.contains("tür") || low.contains("organ") || low.contains("plant") || low.contains("bitki") || low.contains("protein") {
            return "biology"
        }
        if low.contains("atom") || low.contains("planet") || low.contains("gezegen") || low.contains("energy") || low.contains("enerji") || low.contains("physics") || low.contains("fizik") || low.contains("kimya") {
            return "science"
        }
        if low.contains("city") || low.contains("şehir") || low.contains("river") || low.contains("nehir") || low.contains("country") || low.contains("ülke") || low.contains("capital") || low.contains("başkent") || low.contains("deniz") {
            return "geography"
        }
        if low.contains("empire") || low.contains("imparatorluk") || low.contains("century") || low.contains("yüzyıl") || low.contains("war") || low.contains("savaş") || low.contains("tarih") {
            return "history"
        }
        return "definitions"
    }
}
