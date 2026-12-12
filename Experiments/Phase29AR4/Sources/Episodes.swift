import Foundation
import PFByteEngine

struct R4Pair {
    let id: String
    let language: String
    let family: String
    let question: String
    let left: R4Example
    let right: R4Example
    let target: String
    let other: String
    let relation: String
    let values: (String, String)
    var lexicalMatch: Bool { left.prompt.utf8.sorted() == right.prompt.utf8.sorted() }
}

struct R4Example {
    let prompt: String
    let answer: String
    var prefix: [Int32] { [Int32(ByteEncoder.resetTokenId)] + prompt.utf8.map(Int32.init) }
    var tokens: [Int32] { prefix + answer.utf8.map(Int32.init) + [10] }
    var mask: [Float] {
        [Float](repeating: 0, count: prefix.count) +
            [Float](repeating: 1, count: answer.utf8.count + 1)
    }
}

enum R4EpisodeEngine {
    static let trainNames = ["Ari", "Bex", "Cem", "Dan", "Efe", "Gia", "Han", "Iva"]
    static let unseenNames = ["Jax", "Koa", "Lia", "Moe"]
    static let attributes = ["a", "b", "c", "d"]

    static func pair(seed: UInt64, index: Int, partition: String = "train", level: Int = 1,
                     language: String? = nil) -> R4Pair {
        precondition((1...7).contains(level))
        var rng = R4Random(seed ^ (UInt64(index) &* 0x517cc1b727220a95) ^ UInt64(level))
        let lang = language ?? (index.isMultiple(of: 2) ? "en" : "tr")
        let names = partition == "unseen" ? unseenNames : trainNames
        // Cycle targets equally within each language, while the remaining facts vary by seed.
        let targetSlot = (index / 2 + (index % 2) * (names.count / 2) + Int(seed % UInt64(names.count))) % names.count
        let target = names[targetSlot]
        var second = names[rng.pick(names.count)]
        if second == target { second = names[(names.firstIndex(of: target)! + 1) % names.count] }
        let relation = level >= 5 && rng.pick(2) == 1 ? "dog" : "cat"
        var a = rng.pick(4), b = rng.pick(4)
        if a == b { b = (a + 1 + rng.pick(3)) % 4 }
        if partition == "composition" {
            let parity = names.firstIndex(of: target)! % 2
            a = parity == 0 ? 2 : 0
            b = parity == 0 ? 3 : 1
        } else if partition == "train" || partition == "iid" {
            let parity = names.firstIndex(of: target)! % 2
            a = parity == 0 ? a % 2 : 2 + a % 2
            b = parity == 0 ? b % 2 : 2 + b % 2
            if a == b { b = parity == 0 ? 1 - a : 5 - a }
        }
        let v0 = attributes[a], v1 = attributes[b]
        let tag = String(format: "%04x", UInt16(truncatingIfNeeded: seed ^ UInt64(index &* 9973)))
        let q = "\(level == 4 ? second : target)/\(relation)"
        let prefix = "\(lang.uppercased())#\(tag) "
        let template = partition == "naturalTemplate" ? 3 + rng.pick(2) :
            (partition == "template" ? 2 : rng.pick(2))
        let questionOwner = level == 4 ? second : target
        let trRelation = relation == "cat" ? "kedisi" : "köpeği"
        let qtext: String
        if template >= 3 {
            qtext = lang == "en" ? "Question: What value does \(questionOwner)'s \(relation) have? Answer:" :
                "Soru: \(questionOwner) kişisinin \(trRelation) hangi değerdedir? Yanıt:"
        } else {
            qtext = lang == "en" ? "Q:\(q)? A:" : "S:\(q)? Y:"
        }
        func fact(_ owner: String, _ rel: String, _ val: String) -> String {
            switch template {
            case 0: return "\(owner)/\(rel)=\(val);"
            case 1: return "\(val)=\(owner)/\(rel);"
            case 2: return "[\(owner),\(rel),\(val)];"
            case 3:
                if lang == "en" { return "\(owner)'s \(rel) has value \(val)." }
                return "\(owner) kişisinin \(rel == "cat" ? "kedisi" : "köpeği") \(val) değerindedir."
            default:
                if lang == "en" { return "The \(rel) of \(owner) carries value \(val)." }
                return "\(owner) için \(rel == "cat" ? "kedisi" : "köpeği") değeri \(val) olur."
            }
        }
        let reverseOrder = rng.pick(2) == 1
        let updateValue = attributes.first { $0 != v0 && $0 != v1 }!
        func build(_ flip: Bool) -> R4Example {
            let targetValue = flip ? v1 : v0
            let spareValue = flip ? v0 : v1
            var facts: [String]
            if level == 1 {
                let spare = template >= 3 ? (lang == "en" ? "Spare value \(spareValue)." : "Yedek değer \(spareValue).") :
                    "spare=\(spareValue);"
                facts = [fact(target, relation, targetValue), spare]
            } else if level == 4 {
                facts = [fact(target, relation, targetValue), fact(second, relation, spareValue),
                         "correction:" + fact(target, relation, updateValue)]
            } else {
                facts = [fact(target, relation, targetValue), fact(second, relation, spareValue)]
                if level >= 5 { facts.append(fact(target, relation == "cat" ? "dog" : "cat", spareValue)) }
                if level >= 6 { facts.append("correction:" + fact(target, relation, targetValue)) }
                if level >= 7 { facts.append("noise=xyzxyz;") }
            }
            if level != 4 && reverseOrder { facts.swapAt(0, 1) }
            return R4Example(prompt: prefix + facts.joined(separator: " ") + " " + qtext,
                             answer: level == 4 ? spareValue : targetValue)
        }
        let left = build(false), right = build(true)
        let id = "r4-\(partition)-\(lang)-L\(level)-\(seed)-\(index)"
        return R4Pair(id: id, language: lang, family: level == 4 ? "selectiveUpdate" : "basic",
                      question: qtext, left: left, right: right, target: target, other: second,
                      relation: relation, values: (v0, v1))
    }
}
