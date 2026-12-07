import Foundation
import CryptoKit
import MLX
import PFByteEngine

struct SemanticExample: Codable {
    let id: String
    let split: String
    let language: String
    let category: String
    let pairID: String?
    let context: String
    let question: String
    let answer: String
    let alternative: String

    var prompt: String {
        language == "tr" ? "Bağlam: \(context)\nSoru: \(question)\nYanıt: " :
            "Context: \(context)\nQuestion: \(question)\nAnswer: "
    }
    var promptTokens: [Int32] { [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init) }
    var allTokens: [Int32] { promptTokens + answer.utf8.map(Int32.init) + [10] }
    var allMask: [Float] {
        [Float](repeating: 0, count: promptTokens.count) +
            [Float](repeating: 1, count: answer.utf8.count + 1)
    }
    var supervisedBytes: Int { answer.utf8.count + 1 }
}

private let categoryNames = ["entity_attribute", "multi_entity", "relationship", "negation",
                             "contradiction", "correction", "composition", "number",
                             "multi_turn", "unknown"]

func makeSemanticDataset() -> [SemanticExample] {
    var all: [SemanticExample] = []
    let splits = [("train", 12), ("development", 2), ("locked_test", 4)]
    for lang in ["tr", "en"] {
        let colors = lang == "tr" ? ["mavi", "sarı", "yeşil", "kırmızı"] : ["blue", "yellow", "green", "red"]
        for (split, count) in splits {
            let prefix = split == "train" ? "T" : split == "development" ? "D" : "H"
            for category in 0..<categoryNames.count {
                for i in 0..<count {
                    let a = colors[(i + category) % 4], b = colors[(i + category + 1) % 4]
                    let n1 = "\(prefix)\(category)\(i)A", n2 = "\(prefix)\(category)\(i)B"
                    all.append(renderExample(lang: lang, split: split, category: category,
                                             index: i, n1: n1, n2: n2, color: a, other: b,
                                             pairID: nil, variant: 0))
                }
            }
        }
        // Same question, mutually contradictory facts; names and pair IDs never cross splits.
        for (split, count) in [("train", 8), ("development", 2), ("locked_test", 4)] {
            let prefix = split == "train" ? "TP" : split == "development" ? "DP" : "HP"
            for category in 0..<5 {
                for i in 0..<count {
                    let a = colors[(i + category) % 4], b = colors[(i + category + 1) % 4]
                    let n1 = "\(prefix)\(category)\(i)A", n2 = "\(prefix)\(category)\(i)B"
                    let pairID = "\(lang)-\(split)-\(category)-\(i)"
                    all.append(renderExample(lang: lang, split: split, category: category,
                                             index: i, n1: n1, n2: n2, color: a, other: b,
                                             pairID: pairID, variant: 0))
                    all.append(renderExample(lang: lang, split: split, category: category,
                                             index: i, n1: n1, n2: n2, color: b, other: a,
                                             pairID: pairID, variant: 1))
                }
            }
        }
    }
    return all
}

private func renderExample(lang: String, split: String, category: Int,
                           index: Int, n1: String, n2: String, color: String, other: String,
                           pairID: String?, variant: Int) -> SemanticExample {
    let tr = lang == "tr"
    var context: String
    var question: String
    var answer = color
    var alternative = other
    switch category {
    case 0:
        context = tr ? "\(n1) adlı kişinin kutusu \(color) renktedir." : "\(n1)'s box is \(color)."
        question = tr ? "\(n1) adlı kişinin kutusu ne renktir?" : "What color is \(n1)'s box?"
    case 1:
        context = tr ? "\(n1) adlı kişinin kutusu \(other), \(n2) adlı kişinin kutusu \(color) renktedir." :
            "\(n1)'s box is \(other); \(n2)'s box is \(color)."
        question = tr ? "\(n2) adlı kişinin kutusu ne renktir?" : "What color is \(n2)'s box?"
    case 2:
        context = tr ? "\(n1), \(n2) adlı kişiye \(color) bir kutu verdi." :
            "\(n1) gave \(n2) a \(color) box."
        question = tr ? "\(n2) hangi renk kutuyu aldı?" : "What color box did \(n2) receive?"
    case 3:
        context = tr ? "\(n1) adlı kişinin kutusu \(other) değil, \(color) renktedir." :
            "\(n1)'s box is not \(other); it is \(color)."
        question = tr ? "\(n1) adlı kişinin kutusu ne renktir?" : "What color is \(n1)'s box?"
    case 4:
        context = tr ? "\(n1) adlı kişinin kutusu önceden \(other) idi; şimdi \(color) renktedir." :
            "\(n1)'s box used to be \(other); now it is \(color)."
        question = tr ? "Şimdi \(n1) adlı kişinin kutusu ne renktir?" : "What color is \(n1)'s box now?"
    case 5:
        context = tr ? "İlk kayıt \(n1) için \(other) diyordu. Düzeltme: kutu \(color) renktedir." :
            "The first record said \(other) for \(n1). Correction: the box is \(color)."
        question = tr ? "Düzeltilmiş renk nedir?" : "What is the corrected color?"
    case 6:
        context = tr ? "\(n1), \(n2) adlı kişinin \(color) kutusunu taşıyor." :
            "\(n1) carries \(n2)'s \(color) box."
        question = tr ? "\(n2) adlı kişiye ait kutunun rengi nedir?" : "What color is \(n2)'s box?"
    case 7:
        let first = 2 + (index % 2)
        context = tr ? "\(n1) adlı kişinin \(first) taşı vardı; bir taş daha aldı." :
            "\(n1) had \(first) stones and received one more."
        question = tr ? "Şimdi kaç taşı var?" : "How many stones does \(n1) have now?"
        answer = String(first + 1); alternative = String(first + 2)
    case 8:
        context = tr ? "Kullanıcı: \(n1) kutusunun rengi ne? Asistan: \(other). Kullanıcı: Düzeltme, \(color)." :
            "User: What color is \(n1)'s box? Assistant: \(other). User: Correction, \(color)."
        question = tr ? "Son bilgiye göre renk nedir?" : "According to the latest information, what is the color?"
    default:
        context = tr ? "\(n1) adlı kişinin bir kutusu var; rengi belirtilmedi." :
            "\(n1) has a box; its color is not stated."
        question = tr ? "Kutunun rengi nedir?" : "What color is the box?"
        answer = tr ? "bilinmiyor" : "unknown"
        alternative = color
    }
    // Each partition has its own sentence family, including question wording.
    // Entity markers are also partition-specific. This prevents copying a
    // learned surface template into the locked test as a shortcut.
    if split == "development" {
        switch category {
        case 0:
            context = tr ? "\(n1) için kayıttaki kutu rengi: \(color)." : "The recorded box shade for \(n1) is \(color)."
            question = tr ? "Kayıtta \(n1) kutusu hangi tonda?" : "Which shade is recorded for \(n1)'s box?"
        case 1:
            context = tr ? "Kutu listesi: \(n2) = \(color); \(n1) = \(other)." :
                "Box index: \(n2) = \(color), while \(n1) = \(other)."
            question = tr ? "Listedeki \(n2) kutusunun tonu hangisi?" : "Identify the indexed shade of \(n2)'s box."
        case 2:
            context = tr ? "Teslimde \(n2), \(n1) üzerinden \(color) renkte bir kutu edindi." :
                "At handover, \(n2) received a box of shade \(color) from \(n1)."
            question = tr ? "Teslim edilen kutunun tonu hangisi?" : "Name the shade of the delivered box."
        case 3:
            context = tr ? "\(n1) kutusunda \(other) seçeneği dışlandı; doğrulanan ton \(color)." :
                "For \(n1)'s box, \(other) was ruled out and \(color) was confirmed."
            question = tr ? "Doğrulanan kutu rengi nedir?" : "What shade was confirmed?"
        case 4:
            context = tr ? "\(n1) kutusunun eski fişi \(other), güncel fişi \(color) diyor." :
                "The old slip for \(n1)'s box says \(other); the current slip says \(color)."
            question = tr ? "Güncel fişteki ton nedir?" : "Which shade appears on the current slip?"
        case 5:
            context = tr ? "\(n1) kutusu için \(other) kaydı iptal edildi; yerine \(color) yazıldı." :
                "The \(other) entry for \(n1)'s box was canceled and replaced with \(color)."
            question = tr ? "Geçerli kutu rengi hangisi?" : "Which box shade is valid now?"
        case 6:
            context = tr ? "\(n2) sahibi, \(n1) taşıyıcıdır; taşınan kutu \(color) renkte." :
                "\(n2) is the owner and \(n1) is the carrier of a \(color) box."
            question = tr ? "Sahibin kutusunun tonu nedir?" : "What is the owner's box shade?"
        case 7:
            let first = 2 + index % 2
            context = tr ? "\(n1) envanterine \(first) taş ve ardından 1 taş kaydedildi." :
                "\(n1)'s inventory records \(first) stones followed by 1 additional stone."
            question = tr ? "Toplam taş sayısını rakamla yaz." : "Write the total stone count as a digit."
        case 8:
            context = tr ? "İlk mesaj: \(n1) kutusu \(other). Son mesaj: Hayır, \(color)." :
                "First message: \(n1)'s box is \(other). Last message: No, it is \(color)."
            question = tr ? "Son mesaja göre hangi renk?" : "Which shade follows from the last message?"
        default:
            context = tr ? "\(n1) kutusu envanterde var, fakat renk alanı boş." :
                "\(n1)'s box exists in inventory, but the shade field is empty."
            question = tr ? "Renk alanına ne cevap verilmeli?" : "How should the missing shade be answered?"
        }
    } else if split == "locked_test" {
        switch category {
        case 0:
            context = tr ? "\(n1) hakkındaki notta 'kutu: \(color)' yazıyor." :
                "A note about \(n1) reads 'box: \(color)'."
            question = tr ? "Bu nota bakınca kutu hangi renkte?" : "From this note, what hue does the box have?"
        case 1:
            context = tr ? "\(n1) için \(other), \(n2) için \(color) kutu ayrılmış." :
                "A \(other) box is assigned to \(n1) and a \(color) one to \(n2)."
            question = tr ? "\(n2) için ayrılanın rengi hangisi?" : "What hue belongs to the box assigned to \(n2)?"
        case 2:
            context = tr ? "\(color) kutuyu alan \(n2), gönderen ise \(n1) oldu." :
                "The receiver was \(n2), the sender was \(n1), and the box was \(color)."
            question = tr ? "Alıcının eline geçen kutu ne renkti?" : "What hue was the receiver's box?"
        case 3:
            context = tr ? "\(n1) kutusu için \(other) yanlış; geçerli bilgi \(color)." :
                "For \(n1)'s box, \(other) is false; the valid hue is \(color)."
            question = tr ? "Yanlış olmayan renk hangisi?" : "Which hue is not the false one?"
        case 4:
            context = tr ? "\(n1) kutusunun rengi \(other) olmaktan çıkıp \(color) oldu." :
                "\(n1)'s box changed from \(other) to \(color)."
            question = tr ? "Değişimden sonraki rengi söyle." : "State the hue after the change."
        case 5:
            context = tr ? "Revizyon: \(n1) için \(other) yerine \(color) kullanılmalı." :
                "Revision: use \(color) instead of \(other) for \(n1)."
            question = tr ? "Revize edilmiş kutu rengi nedir?" : "What is the revised box hue?"
        case 6:
            context = tr ? "\(color) kutu \(n2) malıdır; onu geçici olarak \(n1) götürüyor." :
                "The \(color) box belongs to \(n2); \(n1) merely transports it."
            question = tr ? "\(n2) malı olan kutunun rengini belirt." : "Give the hue of the box owned by \(n2)."
        case 7:
            let first = 2 + index % 2
            context = tr ? "\(n1) sayımında önce \(first), eklemeden sonra 1 taş daha var." :
                "\(n1)'s count starts at \(first) and increases by one stone."
            question = tr ? "Son sayımı rakamla belirt." : "Give the final count as a digit."
        case 8:
            context = tr ? "Konuşma kaydı: \(other) denildi. \(n1) için son düzeltme \(color) oldu." :
                "Transcript: someone said \(other). The last correction for \(n1) was \(color)."
            question = tr ? "Konuşmanın sonunda geçerli renk hangisi?" : "Which hue remains valid at the end of the conversation?"
        default:
            context = tr ? "\(n1) kutusu için renk bilgisi kaynağa hiç girilmemiş." :
                "No source ever entered a hue for \(n1)'s box."
            question = tr ? "Kaynakta olmayan renk sorusuna yanıt nedir?" : "How should an absent hue be answered?"
        }
    }
    let suffix = pairID == nil ? "basic" : "pair-\(variant)"
    return SemanticExample(id: "\(lang)-\(split)-\(category)-\(index)-\(suffix)",
                           split: split, language: lang, category: categoryNames[category],
                           pairID: pairID, context: context, question: question,
                           answer: answer, alternative: alternative)
}

func writeSemanticManifest(_ all: [SemanticExample], to directory: URL) throws -> [String: Any] {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(all)
    try data.write(to: directory.appendingPathComponent("semantic_dataset.json"), options: .atomic)
    let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    let unique = Set(all.map(\.id)).count == all.count
    let pairs = Dictionary(grouping: all.filter { $0.pairID != nil }, by: { $0.pairID! })
    let pairValid = pairs.values.allSatisfy { p in
        p.count == 2 && p[0].question == p[1].question && p[0].answer != p[1].answer &&
            p[0].language == p[1].language && p[0].split == p[1].split
    }
    let leakage = Set(all.filter { $0.split == "train" }.map(\.context)).intersection(
        Set(all.filter { $0.split != "train" }.map(\.context))).count
    func template(_ e: SemanticExample) -> String {
        var text = e.context + "\n" + e.question
        text = text.replacingOccurrences(of: #"\b(?:TP|DP|HP|T|D|H)[0-9]+[AB]\b"#,
                                         with: "{ENTITY}", options: .regularExpression)
        text = text.replacingOccurrences(of: #"\b(?:mavi|sarı|yeşil|kırmızı|blue|yellow|green|red)\b"#,
                                         with: "{COLOR}", options: .regularExpression)
        text = text.replacingOccurrences(of: #"\b[0-9]+\b"#, with: "{NUMBER}", options: .regularExpression)
        return text
    }
    let trainTemplates = Set(all.filter { $0.split == "train" }.map(template))
    let devTemplates = Set(all.filter { $0.split == "development" }.map(template))
    let testTemplates = Set(all.filter { $0.split == "locked_test" }.map(template))
    let templateOverlap = trainTemplates.intersection(devTemplates).count +
        trainTemplates.intersection(testTemplates).count + devTemplates.intersection(testTemplates).count
    let counts = Dictionary(grouping: all, by: { "\($0.split)-\($0.language)-\($0.pairID == nil ? "basic" : "pair_variant")" })
        .mapValues(\.count)
    let answerCounts = Dictionary(grouping: all, by: { "\($0.split)-\($0.language)-\($0.answer)" })
        .mapValues(\.count)
    let report: [String: Any] = ["seed": 280_141, "sha256": hash,
                                "uniqueIDs": unique, "validPairs": pairValid,
                                "exactContextLeakageCount": leakage,
                                "normalizedTemplateOverlapAcrossSplits": templateOverlap,
                                "templateCounts": ["train": trainTemplates.count,
                                                   "development": devTemplates.count,
                                                   "lockedTest": testTemplates.count],
                                "counts": counts, "answerCounts": answerCounts,
                                "heldoutTestAccess": "Locked until one model selected on development metrics"]
    let reportData = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try reportData.write(to: directory.appendingPathComponent("semantic_manifest.json"), options: .atomic)
    return report
}
