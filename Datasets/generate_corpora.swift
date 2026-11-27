import Foundation

// Procedural corpus generator creating original synthetic multi-domain datasets.
// Strictly adheres to original technical and mathematical formulations.

let turkishRoots = ["ev", "yol", "kitap", "veri", "bellek", "model", "durum", "tensör", "işlemci", "algoritma", "ağ", "akış", "sayı", "katman", "zaman"]
let turkishSuffixes = ["", "lar", "ler", "da", "de", "dan", "den", "ın", "in", "ımız", "imiz", "larımız", "lerimiz", "lardaki", "lerdeki", "sel", "sal"]
let turkishVerbs = ["işler", "günceller", "korur", "hesaplar", "öğrenir", "aktarır", "kaydeder", "dönüştürür", "doğrular"]
let turkishAdjectives = ["gerçek zamanlı", "sürekli", "özyinelemeli", "tensörel", "kayıpsız", "hızlı", "bağımsız", "belirlenimli"]

let englishSubjects = ["The neural engine", "The memory cell", "The gradient optimizer", "The byte decoder", "The recurrent network", "The state transition gate", "The streaming pipeline"]
let englishVerbs = ["processes", "updates", "evaluates", "computes", "preserves", "transforms", "validates", "optimizes"]
let englishObjects = ["continuous representations", "discrete byte sequences", "recurrent hidden states", "instantaneous input timestamps", "lossless UTF-8 streams", "activation tensors"]

func generateTurkishDoc(index: Int) -> String {
    var sentences: [String] = []
    let root = turkishRoots[index % turkishRoots.count]
    let adj = turkishAdjectives[index % turkishAdjectives.count]
    let verb = turkishVerbs[index % turkishVerbs.count]
    
    sentences.append("PFRealTime motoru \(adj) \(root) verilerini \(verb).")
    
    var morphRow: [String] = []
    for s in turkishSuffixes.prefix(6) {
        morphRow.append("\(root)\(s)")
    }
    sentences.append("Morfolojik türetim dizisi: " + morphRow.joined(separator: ", ") + ".")
    sentences.append("Özyinelemeli gizli katman her yeni baytta durum tensörünü \(verb).")
    return sentences.joined(separator: " ")
}

func generateEnglishDoc(index: Int) -> String {
    var sentences: [String] = []
    let subj = englishSubjects[index % englishSubjects.count]
    let verb = englishVerbs[index % englishVerbs.count]
    let obj = englishObjects[index % englishObjects.count]
    
    sentences.append("\(subj) \(verb) \(obj) incrementally.")
    sentences.append("The persistent neural state does not recompute past sequences from scratch.")
    sentences.append("Each discrete byte transition satisfies deterministic state progression.")
    return sentences.joined(separator: " ")
}

func generateMathDoc(index: Int) -> String {
    let a = (index * 7 + 3) % 50 + 1
    let b = (index * 13 + 5) % 50 + 1
    let sum = a + b
    let prod = a * b
    let square = a * a
    
    var lines: [String] = []
    lines.append("Aritmetik bağıntı: \(a) + \(b) = \(sum).")
    lines.append("Çarpımsal değer: \(a) * \(b) = \(prod).")
    lines.append("Karesel fonksiyon: f(\(a)) = \(a)^2 = \(square).")
    lines.append("Doğrusal denklem sistemi: y = \(a)x + \(b).")
    return lines.joined(separator: " ")
}

func generateCodeDoc(index: Int) -> String {
    let structName = "StateBlock\(index % 20)"
    return """
    public struct \(structName): Sendable {
        public let id: Int = \(index)
        public var activeState: [Float] = [Float](repeating: 0.0, count: 96)
        public func computeNorm() -> Float {
            return activeState.reduce(0.0) { $0 + $1 * $1 }
        }
    }
    """
}

func generateConversationDoc(index: Int) -> String {
    let questions = [
        "Durum tensörünün bellek ayak izi nedir?",
        "Model belirteçsiz (tokenizer-free) mi çalışıyor?",
        "Gizli katman boyutu kaç birimdir?",
        "Zamansal sönümleme nasıl modellenir?",
        "Geri alma işlemi nasıl çalışır?"
    ]
    let answers = [
        "PFRT-Micro profilinde persistent neural state tam olarak 768 bayt yer kaplar.",
        "Evet, sistem 256 baytlık doğrudan UTF-8 mimarisiyle çalışır.",
        "PFRT-Micro yapılandırmasında gizli katman boyutu 96 birimdir.",
        "Fiziksel zaman farkı exp(lambda * delta) formülüyle durum üzerine sönümleme uygular.",
        "Durum yöneticisi son adımların durum kopyalarını saklayarak geriye sarım sağlar."
    ]
    let q = questions[index % questions.count]
    let a = answers[index % answers.count]
    return "Kullanıcı: \(q)\nAsistan: \(a)"
}

func buildCorpus(targetBytes: Int, outputPath: String) {
    var accumulated = ""
    var docIndex = 0
    
    while accumulated.utf8.count < targetBytes {
        let doc: String
        let domainIndex = docIndex % 5
        switch domainIndex {
        case 0: doc = generateTurkishDoc(index: docIndex)
        case 1: doc = generateEnglishDoc(index: docIndex)
        case 2: doc = generateMathDoc(index: docIndex)
        case 3: doc = generateCodeDoc(index: docIndex)
        default: doc = generateConversationDoc(index: docIndex)
        }
        
        if !accumulated.isEmpty {
            accumulated += "\n\n"
        }
        accumulated += doc
        docIndex += 1
    }
    
    try! accumulated.write(toFile: outputPath, atomically: true, encoding: .utf8)
    print("Created \(outputPath): \(accumulated.utf8.count) bytes (\(docIndex) documents)")
}

let fileManager = FileManager.default
let currentDir = fileManager.currentDirectoryPath
let datasetsDir = "\(currentDir)/Datasets"

buildCorpus(targetBytes: 10_240, outputPath: "\(datasetsDir)/controlled_10kb.txt")
buildCorpus(targetBytes: 102_400, outputPath: "\(datasetsDir)/controlled_100kb.txt")
buildCorpus(targetBytes: 1_048_576, outputPath: "\(datasetsDir)/controlled_1mb.txt")
if CommandLine.arguments.contains("--all") {
    buildCorpus(targetBytes: 10_485_760, outputPath: "\(datasetsDir)/controlled_10mb.txt")
}
