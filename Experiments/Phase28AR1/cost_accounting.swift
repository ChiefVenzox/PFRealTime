import Foundation

let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let out = root.appendingPathComponent("Experiments/Phase28AR1")
let data = try Data(contentsOf: out.appendingPathComponent("semantic_dataset.json"))
let rows = try JSONSerialization.jsonObject(with: data) as! [[String: Any]]
struct Record {
    let id: String, split: String, lang: String, category: String, pairID: String?
    let context: String, question: String, answer: String, alternative: String
    var prompt: String {
        lang == "tr" ? "Bağlam: \(context)\nSoru: \(question)\nYanıt: " :
            "Context: \(context)\nQuestion: \(question)\nAnswer: "
    }
    var inputTokens: Int { 1 + prompt.utf8.count + answer.utf8.count }
    var answerTargets: Int { answer.utf8.count + 1 }
    func swapped() -> Record {
        Record(id: id + "-wrong", split: split, lang: lang, category: category,
               pairID: pairID, context: context, question: question,
               answer: alternative, alternative: answer)
    }
}
let records = rows.map { r in
    Record(id: r["id"] as! String, split: r["split"] as! String,
           lang: r["language"] as! String, category: r["category"] as! String,
           pairID: r["pairID"] as? String, context: r["context"] as! String,
           question: r["question"] as! String, answer: r["answer"] as! String,
           alternative: r["alternative"] as! String)
}
let train = records.filter { $0.split == "train" }
let basics = train.filter { $0.pairID == nil }.sorted { ($0.category, $0.id) < ($1.category, $1.id) }
let pairs = Dictionary(grouping: train.filter { $0.pairID != nil }, by: { $0.pairID! })
    .sorted { $0.key < $1.key }.map { $0.value.sorted { $0.id < $1.id } }
struct Counts { var calls = 0, inputTokens = 0, supervisedTargets = 0
    mutating func add(_ record: Record, masked: Bool) {
        calls += 1
        inputTokens += record.inputTokens
        supervisedTargets += masked ? record.answerTargets : record.inputTokens
    }
}
var totals: [String: Counts] = [:]
for arm in ["standard", "masked", "counterfactual", "hybrid"] {
    var count = Counts()
    for step in 1...100 {
        let index = (step - 1) / 2
        let lang = step % 2 == 1 ? "en" : "tr"
        let bpool = basics.filter { $0.lang == lang }
        let ppool = pairs.filter { $0[0].lang == lang }
        let basic = bpool[(index * 37) % bpool.count]
        let pair = ppool[(index * 17) % ppool.count]
        switch arm {
        case "standard":
            count.add(basic, masked: false)
            for e in pair { count.add(e, masked: false) }
        case "masked":
            count.add(basic, masked: true)
            for e in pair { count.add(e, masked: true) }
        case "counterfactual":
            for e in pair { count.add(e, masked: true); count.add(e.swapped(), masked: true) }
        default:
            count.add(basic, masked: false)
            count.add(basic, masked: true)
            for e in pair { count.add(e, masked: true) }
            for e in pair { count.add(e, masked: true); count.add(e.swapped(), masked: true) }
        }
    }
    totals[arm] = count
}
let output: [String: Any] = totals.mapValues { c -> [String: Int] in
    ["optimizerSteps": 100, "forwardGraphCalls": c.calls,
     "inputTokensProcessedIncludingRepeatedCalls": c.inputTokens,
     "supervisedTargetPositionsIncludingRepeatedCalls": c.supervisedTargets,
     "reverseModePasses": 100]
}
let encoded = try JSONSerialization.data(withJSONObject: output, options: [.prettyPrinted, .sortedKeys])
try encoded.write(to: out.appendingPathComponent("semantic_cost_accounting.json"), options: .atomic)
print("Wrote semantic cost accounting")
