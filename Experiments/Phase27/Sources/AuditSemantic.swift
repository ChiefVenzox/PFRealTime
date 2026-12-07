import Foundation
import MLX
import MLXRandom
import PFByteEngine
import PFNeural
import PFTraining

struct Phase27SemanticCase {
    let id: String
    let split: String
    let category: String
    let language: String
    let context: String
    let question: String
    let answer: String
    let distractor: String

    var prompt: String {
        language == "tr"
            ? "Bağlam: \(context)\nSoru: \(question)\nYanıt: "
            : "Context: \(context)\nQuestion: \(question)\nAnswer: "
    }
    var contextFreePrompt: String {
        language == "tr" ? "Soru: \(question)\nYanıt: " : "Question: \(question)\nAnswer: "
    }
    var shuffledPrompt: String {
        let shuffled = context.split(separator: " ").reversed().joined(separator: " ")
        return language == "tr"
            ? "Bağlam: \(shuffled)\nSoru: \(question)\nYanıt: "
            : "Context: \(shuffled)\nQuestion: \(question)\nAnswer: "
    }
}

extension Phase27AuditContext {
    func semanticCases() -> [Phase27SemanticCase] {
        typealias Quad = (String, String, String, String)
        var cases: [Phase27SemanticCase] = []
        func add(_ category: String, _ language: String, dev: Quad, test: Quad) {
            for (split, q) in [("development", dev), ("heldout", test)] {
                cases.append(Phase27SemanticCase(
                    id: "\(category)_\(language)_\(split)", split: split, category: category,
                    language: language, context: q.0, question: q.1, answer: q.2, distractor: q.3
                ))
            }
        }
        add("exact_recall", "en", dev: ("Mira's kite is blue.", "What color is Mira's kite?", "blue", "red"),
            test: ("Lena's scarf is amber.", "Name the color of Lena's scarf.", "amber", "violet"))
        add("exact_recall", "tr", dev: ("Mira'nın uçurtması mavidir.", "Mira'nın uçurtması ne renktir?", "mavi", "kırmızı"),
            test: ("Lena'nın atkısı kehribar rengidir.", "Lena'nın atkısının rengini söyle.", "kehribar", "mor"))
        add("entity_binding", "en", dev: ("Ava owns a green box. Leo owns a yellow box.", "What color is Leo's box?", "yellow", "green"),
            test: ("Nora has a silver key. Ivo has a bronze key.", "Which color is Nora's key?", "silver", "bronze"))
        add("entity_binding", "tr", dev: ("Ava'nın kutusu yeşil, Leo'nun kutusu sarıdır.", "Leo'nun kutusu ne renktir?", "sarı", "yeşil"),
            test: ("Nora'nın anahtarı gümüş, İvo'nun anahtarı bronzdur.", "Nora'nın anahtarı hangi renktir?", "gümüş", "bronz"))
        add("contextual_retrieval", "en", dev: ("The rover code is cedar.", "What is the rover code?", "cedar", "maple"),
            test: ("The hidden archive label is quartz.", "Which label marks the hidden archive?", "quartz", "cobalt"))
        add("contextual_retrieval", "tr", dev: ("Gezgin aracın kodu sedirdir.", "Gezgin aracın kodu nedir?", "sedir", "akçaağaç"),
            test: ("Gizli arşivin etiketi kuvarstır.", "Gizli arşivin etiketi hangisidir?", "kuvars", "kobalt"))
        add("subject_object", "en", dev: ("Nora thanked Leo.", "Who thanked Leo?", "Nora", "Leo"),
            test: ("Iris called Omar before dawn.", "Who called Omar?", "Iris", "Omar"))
        add("subject_object", "tr", dev: ("Nora, Leo'ya teşekkür etti.", "Leo'ya kim teşekkür etti?", "Nora", "Leo"),
            test: ("İris, Omar'ı sabah aradı.", "Omar'ı kim aradı?", "İris", "Omar"))
        add("negation", "en", dev: ("The gate is not open. It is closed.", "Is the gate open or closed?", "closed", "open"),
            test: ("The signal is not active. It is inactive.", "Is the signal active or inactive?", "inactive", "active"))
        add("negation", "tr", dev: ("Kapı açık değil. Kapalıdır.", "Kapı açık mı kapalı mı?", "kapalı", "açık"),
            test: ("Sinyal etkin değil. Etkin değildir.", "Sinyal etkin mi değil mi?", "değil", "etkin"))
        add("word_order", "en", dev: ("The dog chased the cat.", "Who chased the cat?", "dog", "cat"),
            test: ("The eagle followed the crane.", "Who followed the crane?", "eagle", "crane"))
        add("word_order", "tr", dev: ("Köpek kediyi kovaladı.", "Kediyi kim kovaladı?", "köpek", "kedi"),
            test: ("Kartal turnayı izledi.", "Turnayı kim izledi?", "kartal", "turna"))
        add("numbers", "en", dev: ("There are seven stones on the table.", "How many stones are there?", "seven", "six"),
            test: ("The drawer contains nine blue cards.", "How many blue cards are in the drawer?", "nine", "eight"))
        add("numbers", "tr", dev: ("Masada yedi taş vardır.", "Masada kaç taş vardır?", "yedi", "altı"),
            test: ("Çekmecede dokuz mavi kart vardır.", "Çekmecede kaç mavi kart vardır?", "dokuz", "sekiz"))
        add("arithmetic", "en", dev: ("Three plus four equals seven.", "What is three plus four?", "seven", "eight"),
            test: ("Five plus six equals eleven.", "What is five plus six?", "eleven", "ten"))
        add("arithmetic", "tr", dev: ("Üç artı dört yedi eder.", "Üç artı dört kaç eder?", "yedi", "sekiz"),
            test: ("Beş artı altı on bir eder.", "Beş artı altı kaç eder?", "on bir", "on"))
        add("sentence_completion", "en", dev: ("In this map, the sun rises in the east.", "The sun rises in the", "east", "west"),
            test: ("On this chart, the river flows north.", "The river flows", "north", "south"))
        add("sentence_completion", "tr", dev: ("Bu haritada güneş doğudan doğar.", "Güneş nereden doğar?", "doğudan", "batıdan"),
            test: ("Bu çizelgede nehir kuzeye akar.", "Nehir nereye akar?", "kuzeye", "güneye"))
        add("context_consistency", "en", dev: ("The box is red and remains red.", "Is the box red?", "yes", "no"),
            test: ("The lamp is off and stays off.", "Is the lamp on?", "no", "yes"))
        add("context_consistency", "tr", dev: ("Kutu kırmızıdır ve kırmızı kalır.", "Kutu kırmızı mı?", "evet", "hayır"),
            test: ("Lamba kapalıdır ve kapalı kalır.", "Lamba açık mı?", "hayır", "evet"))
        add("composition", "en", dev: ("All flims are zargs. Toma is a flim.", "What is Toma?", "zarg", "flim"),
            test: ("Every miv is a dorn. Sela is a miv.", "What is Sela?", "dorn", "miv"))
        add("composition", "tr", dev: ("Bütün flimler zargdır. Toma bir flimdir.", "Toma nedir?", "zarg", "flim"),
            test: ("Her miv bir dorndur. Sela bir mivdir.", "Sela nedir?", "dorn", "miv"))
        add("multi_sentence", "en", dev: ("Ava took the key. She placed it in the drawer. Later she left.", "Where is the key?", "drawer", "shelf"),
            test: ("Omar found a coin. He put it in a jar. He then closed the room.", "Where is the coin?", "jar", "pocket"))
        add("multi_sentence", "tr", dev: ("Ava anahtarı aldı. Onu çekmeceye koydu. Sonra ayrıldı.", "Anahtar nerede?", "çekmece", "raf"),
            test: ("Omar bir para buldu. Onu kavanoza koydu. Sonra odadan çıktı.", "Para nerede?", "kavanoz", "cep"))
        add("instruction_following", "en", dev: ("Reply with only OK.", "What must your reply be?", "OK", "NO"),
            test: ("Write exactly YES, with no extra words.", "What is the required output?", "YES", "NO"))
        add("instruction_following", "tr", dev: ("Yalnızca TAMAM yaz.", "Yanıtın ne olmalı?", "TAMAM", "HAYIR"),
            test: ("Ek sözcük olmadan yalnızca EVET yaz.", "Gerekli çıktı nedir?", "EVET", "HAYIR"))
        add("question_answering", "en", dev: ("Pure water freezes at zero degrees Celsius.", "At what temperature does water freeze?", "zero", "hundred"),
            test: ("A triangle has three sides.", "How many sides does a triangle have?", "three", "four"))
        add("question_answering", "tr", dev: ("Saf su sıfır santigrat derecede donar.", "Su kaç derecede donar?", "sıfır", "yüz"),
            test: ("Üçgenin üç kenarı vardır.", "Üçgenin kaç kenarı vardır?", "üç", "dört"))
        add("conversation", "en", dev: ("User: Thank you. Assistant: You're welcome.", "How should the assistant respond to thanks?", "welcome", "goodbye"),
            test: ("User: Good morning. Assistant: Good morning!", "How should the assistant greet back?", "morning", "night"))
        add("conversation", "tr", dev: ("Kullanıcı: Teşekkürler. Asistan: Rica ederim.", "Asistan teşekkür karşısında ne demeli?", "rica", "hoşça"),
            test: ("Kullanıcı: Günaydın. Asistan: Günaydın!", "Asistan nasıl karşılık vermeli?", "günaydın", "iyi geceler"))
        return cases
    }

    func semanticAudit() throws -> [String: Any] {
        let cases = semanticCases()
        let caseData: [[String: Any]] = cases.map { c in
            ["id": c.id, "split": c.split, "category": c.category, "language": c.language,
             "context": c.context, "question": c.question, "answer": c.answer,
             "distractor": c.distractor, "prompt": c.prompt]
        }
        try writeJSON(["seed": seed, "cases": caseData], "experiment027_semantic_cases.json")

        func prefix(_ m: PFUnifiedNeuralArchitectureV2_10M, _ prompt: String, _ lang: String)
            -> (state: [String: MLXArray]?, logits: MLXArray) {
            var tokens: [Int32] = [Int32(ByteEncoder.resetTokenId)]
            tokens += PFLanguageConditioningEngine.prefixTokens(for: lang)
            tokens += prompt.utf8.map(Int32.init)
            var state: [String: MLXArray]? = nil
            var last: MLXArray? = nil
            for token in tokens {
                let (z, next, _, _, _) = m.forwardStepOpaque(tokenID: token, state: state, allowEarlyExit: false)
                state = next; last = z
            }
            let logits = last ?? MLXArray.zeros([1, 264])
            eval(logits)
            return (state, logits)
        }
        func score(_ m: PFUnifiedNeuralArchitectureV2_10M, _ answer: String,
                   _ start: (state: [String: MLXArray]?, logits: MLXArray)) -> Double {
            let bytes = Array(answer.utf8)
            guard !bytes.isEmpty else { return Double.infinity }
            var state = start.state, z = start.logits, sum = 0.0
            for (i, byte) in bytes.enumerated() {
                eval(z)
                sum -= logSoftmax(z[0].asArray(Float.self), target: Int(byte))
                if i + 1 < bytes.count {
                    let (nextZ, nextState, _, _, _) = m.forwardStepOpaque(tokenID: Int32(byte), state: state, allowEarlyExit: false)
                    z = nextZ; state = nextState
                }
            }
            return sum / Double(bytes.count)
        }
        func generate(_ m: PFUnifiedNeuralArchitectureV2_10M,
                      _ start: (state: [String: MLXArray]?, logits: MLXArray)) -> String {
            let decoder = StreamingByteDecoder()
            var state = start.state, z = start.logits, output = ""
            for step in 0..<64 {
                eval(z)
                let logits = z[0].asArray(Float.self)
                var best = 32, bestValue = -Float.infinity
                for token in 0..<258 where token != 256 {
                    if logits[token] > bestValue { best = token; bestValue = logits[token] }
                }
                if best == ByteEncoder.eosTokenId { break }
                if let decoded = decoder.feed(UInt8(best)) { output += decoded }
                if step + 1 < 64 {
                    let (nextZ, nextState, _, _, _) = m.forwardStepOpaque(tokenID: Int32(best), state: state, allowEarlyExit: false)
                    z = nextZ; state = nextState
                }
            }
            let tail = decoder.flush()
            if tail != "\u{FFFD}" { output += tail }
            return output
        }
        MLXRandom.seed(seed)
        let random = PFUnifiedNeuralArchitectureV2_10M()
        random.memoryV6.useAcceleratedMetalKernels = true
        let source = PFUnifiedNeuralArchitectureV2_10M()
        let sourceScheduler = PFPhase26CorpusScheduler(baseDirectory: corpusURL, datasetVersion: "corpus_phase26_v2",
                                                       records: records, numLanes: 2)
        let sourceLoader = PFSustainedLearningEngineV4(model: source, scheduler: sourceScheduler,
                                                       batchSize: 2, chunkSize: 1024)
        _ = try sourceLoader.migrateOrRestore(from: root.appendingPathComponent("Checkpoints/phase26_production_10m/latest"),
                                             preserveOptimizerState: false)
        source.memoryV6.useAcceleratedMetalKernels = true
        var trainBytes = Data()
        trainBytes.reserveCapacity(48_000_000)
        for record in records where record.partition == .train {
            trainBytes.append(contentsOf: PFLargeScaleCorpusAcquisitionEngine.readDocumentBytes(record: record, baseDirectory: corpusURL))
            trainBytes.append(0x0A)
        }
        var rows: [[String: Any]] = []
        for c in cases {
            let trainedPrefix = prefix(model, c.prompt, c.language)
            let correctNLL = score(model, c.answer, trainedPrefix)
            let distractorNLL = score(model, c.distractor, trainedPrefix)
            let contextFreeNLL = score(model, c.answer, prefix(model, c.contextFreePrompt, c.language))
            let shuffledNLL = score(model, c.answer, prefix(model, c.shuffledPrompt, c.language))
            let generated = generate(model, trainedPrefix)
            let norm = generated.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                .trimmingCharacters(in: .punctuationCharacters)
            let expected = c.answer.lowercased()
            let exact = norm == expected
            let acceptable = norm == expected || norm.hasPrefix(expected + " ") || norm.hasPrefix(expected + ".")
            let randomPrefix = prefix(random, c.prompt, c.language)
            let randomCorrect = score(random, c.answer, randomPrefix)
            let randomDistractor = score(random, c.distractor, randomPrefix)
            let sourcePrefix = prefix(source, c.prompt, c.language)
            let sourceCorrect = score(source, c.answer, sourcePrefix)
            let sourceDistractor = score(source, c.distractor, sourcePrefix)
            let sourceGenerated = c.split == "heldout" ? generate(source, sourcePrefix) : ""
            let sourceNorm = sourceGenerated.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                .trimmingCharacters(in: .punctuationCharacters)
            let sourceAcceptable = c.split == "heldout" &&
                (sourceNorm == expected || sourceNorm.hasPrefix(expected + " ") || sourceNorm.hasPrefix(expected + "."))
            let contradictoryContext = c.context.replacingOccurrences(of: c.answer, with: c.distractor, options: [.caseInsensitive])
            let contradictoryAvailable = contradictoryContext != c.context
            var contradictionFlipped = false
            if contradictoryAvailable {
                let contradictoryPrompt = c.language == "tr"
                    ? "Bağlam: \(contradictoryContext)\nSoru: \(c.question)\nYanıt: "
                    : "Context: \(contradictoryContext)\nQuestion: \(c.question)\nAnswer: "
                let contradictoryPrefix = prefix(model, contradictoryPrompt, c.language)
                contradictionFlipped = score(model, c.distractor, contradictoryPrefix) <
                    score(model, c.answer, contradictoryPrefix)
            }
            let literalContextOverlap = trainBytes.range(of: Data(c.context.utf8)) != nil
            let literalQuestionOverlap = trainBytes.range(of: Data(c.question.utf8)) != nil
            rows.append([
                "id": c.id, "split": c.split, "category": c.category, "language": c.language,
                "prompt": c.prompt, "expected": c.answer, "distractor": c.distractor,
                "generated": generated, "exactMatch": exact, "acceptableMatch": acceptable,
                "correctAnswerNLL": correctNLL, "distractorAnswerNLL": distractorNLL,
                "rank1Correct": correctNLL < distractorNLL,
                "contextFreeCorrectNLL": contextFreeNLL,
                "shuffledContextCorrectNLL": shuffledNLL,
                "contextFreeAdvantageNats": contextFreeNLL - correctNLL,
                "shuffledContextAdvantageNats": shuffledNLL - correctNLL,
                "randomModelCorrectNLL": randomCorrect,
                "randomModelDistractorNLL": randomDistractor,
                "randomModelRank1Correct": randomCorrect < randomDistractor,
                "sourceModelCorrectNLL": sourceCorrect,
                "sourceModelDistractorNLL": sourceDistractor,
                "sourceModelRank1Correct": sourceCorrect < sourceDistractor,
                "sourceModelGenerated": sourceGenerated,
                "sourceModelAcceptableMatch": sourceAcceptable,
                "contradictoryContextAvailable": contradictoryAvailable,
                "contradictoryContext": contradictoryContext,
                "contradictoryContextRankFlipped": contradictionFlipped,
                "literalContextOverlapWithTraining": literalContextOverlap,
                "literalQuestionOverlapWithTraining": literalQuestionOverlap,
            ])
        }
        let held = rows.filter { ($0["split"] as? String) == "heldout" }
        let dev = rows.filter { ($0["split"] as? String) == "development" }
        func fraction(_ rows: [[String: Any]], _ key: String) -> Double {
            Double(rows.filter { ($0[key] as? Bool) == true }.count) / Double(max(1, rows.count))
        }
        func mean(_ rows: [[String: Any]], _ key: String) -> Double {
            rows.reduce(0.0) { $0 + (($1[key] as? Double) ?? 0) } / Double(max(1, rows.count))
        }
        let categories = Array(Set(cases.map(\.category))).sorted()
        let perCategory: [[String: Any]] = categories.map { category in
            let subset = held.filter { ($0["category"] as? String) == category }
            return ["category": category, "heldoutCount": subset.count,
                    "acceptableAccuracy": fraction(subset, "acceptableMatch"),
                    "rank1Accuracy": fraction(subset, "rank1Correct"),
                    "meanContextFreeAdvantageNats": mean(subset, "contextFreeAdvantageNats"),
                    "meanShuffledContextAdvantageNats": mean(subset, "shuffledContextAdvantageNats")]
        }
        let result: [String: Any] = [
            "seed": seed, "developmentCount": dev.count, "heldoutCount": held.count,
            "categories": categories, "languages": ["en", "tr"],
            "developmentExactAccuracy": fraction(dev, "exactMatch"),
            "developmentAcceptableAccuracy": fraction(dev, "acceptableMatch"),
            "heldoutExactAccuracy": fraction(held, "exactMatch"),
            "heldoutAcceptableAccuracy": fraction(held, "acceptableMatch"),
            "heldoutRank1Accuracy": fraction(held, "rank1Correct"),
            "heldoutRandomModelRank1Accuracy": fraction(held, "randomModelRank1Correct"),
            "heldoutSourceModelRank1Accuracy": fraction(held, "sourceModelRank1Correct"),
            "heldoutSourceModelAcceptableAccuracy": fraction(held, "sourceModelAcceptableMatch"),
            "heldoutMeanContextFreeAdvantageNats": mean(held, "contextFreeAdvantageNats"),
            "heldoutMeanShuffledContextAdvantageNats": mean(held, "shuffledContextAdvantageNats"),
            "heldoutLiteralContextOverlapCount": held.filter { ($0["literalContextOverlapWithTraining"] as? Bool) == true }.count,
            "heldoutLiteralQuestionOverlapCount": held.filter { ($0["literalQuestionOverlapWithTraining"] as? Bool) == true }.count,
            "heldoutContradictoryContextCount": held.filter { ($0["contradictoryContextAvailable"] as? Bool) == true }.count,
            "heldoutContradictoryContextRankFlipCount": held.filter { ($0["contradictoryContextRankFlipped"] as? Bool) == true }.count,
            "perCategory": perCategory, "cases": rows,
            "acceptance": ["acceptableAccuracyMustExceed": 0.50,
                           "bothContextAdvantageMustExceedNats": 0.02],
        ]
        try writeJSON(result, "experiment027_semantic_benchmark.json")
        return result
    }
}
