import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

// MARK: - 1. Conditional Information Learning (Section 11)

public struct ConditionalConditionMetrics: Codable, Sendable {
    public let conditionName: String
    public let meanResponseNLL: Float
    public let conditionalInfoGainNats: Float // NLL(cond) - NLL(correct)
    public let meanFirstTokenJSDNats: Float
}

public struct ModelConditionalInfoReport: Codable, Sendable {
    public let modelLabel: String
    public let heldOutItemCount: Int
    public let correctContextNLL: Float
    public let conditions: [ConditionalConditionMetrics]
    public let correctAnswerRank1Acc: Float
    public let paraphraseConsistencyCosine: Float
    public let greedyExactMatchAcc: Float
}

public enum PFConditionalInformationEvaluator {

    public struct HeldOutCondProbe: Sendable {
        public let lang: String
        public let correctQ: String
        public let paraphraseQ: String
        public let contradictoryQ: String
        public let unrelatedQ: String
        public let targetA: String
        public let distractors: [String]
    }

    public static func buildHeldOutCondProbes() -> [HeldOutCondProbe] {
        [
            .init(lang: "en",
                  correctQ: "Which organ pumps blood throughout the human body?",
                  paraphraseQ: "What organ circulates blood through our body?",
                  contradictoryQ: "Which bone supports the lower leg rather than pumping blood?",
                  unrelatedQ: "How many moons orbit the planet Mars?",
                  targetA: "The heart pumps blood throughout the human body.",
                  distractors: ["Mars has two small moons named Phobos and Deimos.", "Pure water freezes at zero degrees Celsius.", "A triangle has three straight sides."]),
            .init(lang: "en",
                  correctQ: "At sea level, at what Celsius temperature does pure water freeze?",
                  paraphraseQ: "What is the freezing point of pure water in degrees Celsius?",
                  contradictoryQ: "At sea level, at what Celsius temperature does pure water boil into steam?",
                  unrelatedQ: "Who wrote classical symphonies in Vienna?",
                  targetA: "Pure water freezes at 0 degrees Celsius.",
                  distractors: ["Pure water boils at 100 degrees Celsius at sea level.", "Tokyo is the capital city of Japan.", "Sound waves require a physical medium."]),
            .init(lang: "en",
                  correctQ: "Given CIPHER_M = cobalt and CIPHER_N = amber, what is CIPHER_M?",
                  paraphraseQ: "If CIPHER_M equals cobalt while CIPHER_N equals amber, report CIPHER_M.",
                  contradictoryQ: "Given CIPHER_M = cobalt and CIPHER_N = amber, what is CIPHER_N?",
                  unrelatedQ: "Why do leaves turn yellow in autumn?",
                  targetA: "CIPHER_M is cobalt.",
                  distractors: ["CIPHER_M is amber.", "Leaves break down green chlorophyll in autumn.", "Seven plus five equals twelve."]),
            .init(lang: "en",
                  correctQ: "Good morning! Are you ready to help with a science question?",
                  paraphraseQ: "Good morning! Can you assist me with a science question?",
                  contradictoryQ: "Good night! Let us close the session and stop talking.",
                  unrelatedQ: "Calculate the determinant of a singular matrix.",
                  targetA: "Good morning! Yes, I am ready to help with your science question.",
                  distractors: ["Good night! Wishing you a restful sleep.", "A singular matrix has determinant zero.", "Iron rusts in moist air."]),
            .init(lang: "en",
                  correctQ: "Why do metals conduct electricity effectively?",
                  paraphraseQ: "What makes metallic materials good conductors of electric current?",
                  contradictoryQ: "Why do rubber and glass block electric current as insulators?",
                  unrelatedQ: "Which ocean lies between Africa and Australia?",
                  targetA: "Metals have mobile electrons that move freely under an electric field.",
                  distractors: ["Rubber binds electrons tightly so current cannot flow.", "The Indian Ocean lies between Africa and Australia.", "A week has seven days."]),
            .init(lang: "en",
                  correctQ: "How many sides does an octagon have?",
                  paraphraseQ: "Count the number of sides on a regular octagon.",
                  contradictoryQ: "How many sides does a triangle have?",
                  unrelatedQ: "What do green plants absorb through their roots?",
                  targetA: "An octagon has eight sides.",
                  distractors: ["A triangle has three sides.", "Plants absorb water and minerals through roots.", "Berlin is the capital of Germany."]),
            .init(lang: "tr",
                  correctQ: "İnsan vücudunda kanı damarlara hangi organ pompalar?",
                  paraphraseQ: "Vücudumuzda kan dolaşımını pompalayan organ hangisidir?",
                  contradictoryQ: "Vücutta kan pompalamak yerine solunum gazlarını değiştiren organ hangisidir?",
                  unrelatedQ: "Bir sekizgenin kaç kenarı vardır?",
                  targetA: "İnsan vücudunda kanı kalp pompalar.",
                  distractors: ["Solunum gazlarını akciğerler değiştirir.", "Sekizgenin sekiz kenarı vardır.", "Saf su sıfır derecede donar."]),
            .init(lang: "tr",
                  correctQ: "Saf su normal basınçta kaç santigrat derecede donar?",
                  paraphraseQ: "Deniz seviyesinde saf suyun donma noktası kaç santigrat derecedir?",
                  contradictoryQ: "Saf su normal basınçta kaç santigrat derecede kaynar?",
                  unrelatedQ: "Mıknatıs hangi metalleri çeker?",
                  targetA: "Saf su 0 santigrat derecede donar.",
                  distractors: ["Deniz seviyesinde saf su 100 santigrat derecede kaynar.", "Mıknatıs demir, nikel ve kobaltı çeker.", "Japonya'nın başkenti Tokyo'dur."]),
            .init(lang: "tr",
                  correctQ: "KOD_K = kobalt ve KOD_L = kehribar ise KOD_K nedir?",
                  paraphraseQ: "KOD_K kobalt, KOD_L kehribar olarak verildiğinde KOD_K neye eşittir?",
                  contradictoryQ: "KOD_K = kobalt ve KOD_L = kehribar ise KOD_L nedir?",
                  unrelatedQ: "Gökkuşağı yağmurdan sonra nasıl oluşur?",
                  targetA: "KOD_K kobalttır.",
                  distractors: ["KOD_K kehribardır.", "Güneş ışığı yağmur damlalarında kırılınca gökkuşağı oluşur.", "Üç kere dört on iki eder."]),
            .init(lang: "tr",
                  correctQ: "Günaydın! Bir bilim sorusunda bana yardımcı olabilir misin?",
                  paraphraseQ: "Günaydın, fen konusuyla ilgili soruma yardım eder misin?",
                  contradictoryQ: "İyi geceler, oturumu şimdi kapatalım.",
                  unrelatedQ: "Üçgenin iç açılarının toplamı kaçtır?",
                  targetA: "Günaydın! Elbette, bilim sorunuzda memnuniyetle yardımcı olurum.",
                  distractors: ["İyi geceler! Huzurlu bir uyku dilerim.", "Üçgenin iç açılarının toplamı yüz seksen derecedir.", "Demir nemli havada paslanır."]),
            .init(lang: "tr",
                  correctQ: "Metaller elektrik akımını neden iyi iletir?",
                  paraphraseQ: "Metal maddelerin elektriği kolayca iletmesinin nedeni nedir?",
                  contradictoryQ: "Cam ve plastik elektrik akımını neden iletmez?",
                  unrelatedQ: "Dünya'nın doğal uydusu hangisidir?",
                  targetA: "Metallerde serbestçe hareket edebilen elektronlar bulunduğu için elektrik iyi iletilir.",
                  distractors: ["Camda serbest elektron bulunmadığı için yalıtkandır.", "Dünya'nın doğal uydusu Ay'dır.", "Bir yılda dört mevsim vardır."]),
            .init(lang: "tr",
                  correctQ: "Sekizgenin kaç kenarı vardır?",
                  paraphraseQ: "Düzgün bir sekizgende toplam kaç kenar bulunur?",
                  contradictoryQ: "Üçgenin kaç kenarı vardır?",
                  unrelatedQ: "Bitkilerin kökleri ne işe yarar?",
                  targetA: "Sekizgenin sekiz kenarı vardır.",
                  distractors: ["Üçgenin üç kenarı vardır.", "Kökler topraktan su ve mineral emer.", "İtalya'nın başkenti Roma'dır."])
        ]
    }

    public static func evaluateModel(label: String, model: PFUnifiedArchitectureModeling) -> ModelConditionalInfoReport {
        let probes = buildHeldOutCondProbes()

        func responseNLLAndFirstDist(question: String, answer: String, lang: String) -> (nll: Float, firstProbs: [Float]) {
            let prefix = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: question, language: lang, isFreshConversation: true)
            var st: [String: MLXArray]? = nil
            var lastLogits: MLXArray? = nil
            // Strictly isolate context before feeding target answer bytes!
            for tk in prefix {
                let (z, nst, _, _, _) = model.forwardStepOpaque(tokenID: tk, state: st, allowEarlyExit: false)
                st = nst
                lastLogits = z
            }
            guard let z0 = lastLogits else { return (5.5759, [Float](repeating: 1.0 / 264.0, count: 264)) }
            let p0 = softmax(z0, axis: -1)
            eval(p0)
            let p0Arr = p0.asArray(Float.self)

            let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [DialogueTurnPair(userText: question, assistantText: answer)],
                language: lang
            )
            let (l, _) = model.lossOpaque(
                tokens: MLXArray(enc.tokens).reshaped([1, enc.tokens.count]),
                lossMask: MLXArray(enc.lossMask).reshaped([1, enc.lossMask.count]),
                initialState: nil,
                isDocumentStart: true
            )
            eval(l)
            return (l.item(Float.self), p0Arr)
        }

        func jsd(_ p: [Float], _ q: [Float]) -> Float {
            var klPM: Float = 0, klQM: Float = 0
            for i in 0..<min(p.count, q.count) {
                let pi = max(1e-9, p[i]), qi = max(1e-9, q[i])
                let mi = 0.5 * (pi + qi)
                klPM += pi * log(pi / mi)
                klQM += qi * log(qi / mi)
            }
            return max(0.0, 0.5 * (klPM + klQM))
        }

        let conditionKeys = ["correct_question", "empty_question", "random_question", "shuffled_question_bytes", "contradictory_question", "paraphrased_question", "unrelated_question"]
        var sumNLL: [String: Float] = [:]
        var sumJSD: [String: Float] = [:]
        var rank1Hits = 0
        var exactHits = 0
        var paraCosSum: Float = 0

        for p in probes {
            let corr = responseNLLAndFirstDist(question: p.correctQ, answer: p.targetA, lang: p.lang)
            let empty = responseNLLAndFirstDist(question: "", answer: p.targetA, lang: p.lang)
            let randQ = (p.lang == "tr") ? "kxq 91 zpt mvr?" : "zxq 48 plm vkr?"
            let rnd = responseNLLAndFirstDist(question: randQ, answer: p.targetA, lang: p.lang)
            let shufStr = p.correctQ.split(separator: " ").reversed().joined(separator: " ")
            let shuf = responseNLLAndFirstDist(question: shufStr, answer: p.targetA, lang: p.lang)
            let contra = responseNLLAndFirstDist(question: p.contradictoryQ, answer: p.targetA, lang: p.lang)
            let para = responseNLLAndFirstDist(question: p.paraphraseQ, answer: p.targetA, lang: p.lang)
            let unrel = responseNLLAndFirstDist(question: p.unrelatedQ, answer: p.targetA, lang: p.lang)

            let map: [(String, (nll: Float, firstProbs: [Float]))] = [
                ("correct_question", corr), ("empty_question", empty), ("random_question", rnd),
                ("shuffled_question_bytes", shuf), ("contradictory_question", contra),
                ("paraphrased_question", para), ("unrelated_question", unrel)
            ]
            for (k, v) in map {
                sumNLL[k, default: 0] += v.nll
                sumJSD[k, default: 0] += jsd(corr.firstProbs, v.firstProbs)
            }

            // Cosine similarity between first-token distributions of correctQ and paraphraseQ
            var dot: Float = 0, na: Float = 0, nb: Float = 0
            for idx in 0..<corr.firstProbs.count {
                dot += corr.firstProbs[idx] * para.firstProbs[idx]
                na += corr.firstProbs[idx] * corr.firstProbs[idx]
                nb += para.firstProbs[idx] * para.firstProbs[idx]
            }
            paraCosSum += dot / max(1e-9, sqrt(na) * sqrt(nb))

            // 4-way candidate answer ranking
            var bestCandLoss = corr.nll
            var corrIsBest = true
            for dAns in p.distractors {
                let dNLL = responseNLLAndFirstDist(question: p.correctQ, answer: dAns, lang: p.lang).nll
                if dNLL <= bestCandLoss {
                    corrIsBest = false
                    bestCandLoss = dNLL
                }
            }
            if corrIsBest { rank1Hits += 1 }

            let gen = PFPhase27ForensicSuite.generateDialogueSample(model: model, prompt: p.correctQ, lang: p.lang, initialState: nil, temp: 0.0, maxBytes: 128, seed: 42)
            if gen.text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == p.targetA.lowercased() {
                exactHits += 1
            }
        }

        let n = Float(max(1, probes.count))
        let baseCorr = (sumNLL["correct_question"] ?? 0) / n
        let condMetrics = conditionKeys.map { k in
            let mNLL = (sumNLL[k] ?? 0) / n
            return ConditionalConditionMetrics(
                conditionName: k,
                meanResponseNLL: mNLL,
                conditionalInfoGainNats: mNLL - baseCorr,
                meanFirstTokenJSDNats: (sumJSD[k] ?? 0) / n
            )
        }

        return ModelConditionalInfoReport(
            modelLabel: label,
            heldOutItemCount: probes.count,
            correctContextNLL: baseCorr,
            conditions: condMetrics,
            correctAnswerRank1Acc: Float(rank1Hits) / n,
            paraphraseConsistencyCosine: paraCosSum / n,
            greedyExactMatchAcc: Float(exactHits) / n
        )
    }
}

// MARK: - 2. Controlled Semantic Representation Probing (Section 14)

public struct SemanticProbeTaskResult: Codable, Sendable {
    public let taskName: String
    public let numClasses: Int
    public let chanceAccuracy: Float
    public let surface2ByteAcc: Float
    public let ngram3ByteAcc: Float
    public let untrainedModelAcc: Float
    public let shuffledStateControlAcc: Float
    public let randomFeatureControlAcc: Float
    public let phase26ModelMeanAcc: Float
    public let phase26ModelStd: Float
    public let phase27ModelMeanAcc: Float
    public let phase27ModelStd: Float
}

public struct SemanticRepresentationReport: Codable, Sendable {
    public let seedsEvaluated: [UInt64]
    public let tasks: [SemanticProbeTaskResult]
    public let paraphraseNearestNeighborPhase26Acc: Float
    public let paraphraseNearestNeighborPhase27Acc: Float
    public let paraphraseNearestNeighborUntrainedAcc: Float
}

public enum PFSemanticRepresentationProber {

    public static func runSuite(
        phase26Model: PFUnifiedArchitectureModeling,
        phase27Model: PFUnifiedArchitectureModeling,
        seeds: [UInt64] = [42, 137, 2027]
    ) -> SemanticRepresentationReport {
        MLXRandom.seed(999)
        let untrained = PFUnifiedNeuralArchitectureV2_10M()
        eval(Array(untrained.parameters.values))

        let allTasks = buildDocumentSeparatedProbeTasks()
        var taskResults: [SemanticProbeTaskResult] = []

        for task in allTasks {
            let featsUntrained = extractFinalHiddenFeatures(model: untrained, texts: task.samples.map { $0.text })
            let featsP26 = extractFinalHiddenFeatures(model: phase26Model, texts: task.samples.map { $0.text })
            let featsP27 = extractFinalHiddenFeatures(model: phase27Model, texts: task.samples.map { $0.text })
            let surf2 = task.samples.map { surface2ByteVector($0.text) }
            let ngram3 = task.samples.map { hashedTrigramVector($0.text, dim: 64) }
            let randProj = task.samples.enumerated().map { (idx, _) -> [Float] in
                var r = SplitMix64(seed: UInt64(idx + 700))
                return (0..<64).map { _ in Float(Int(r.next() % 200) - 100) / 100.0 }
            }

            let labels = task.samples.map { $0.label }
            let isTrain = task.samples.map { $0.isTrain }

            // Shuffled-state control: permute feature rows on training set
            var shufFeats = featsP27
            var srng = SplitMix64(seed: 555)
            let trainIndices = isTrain.enumerated().filter { $0.element }.map { $0.offset }
            for idx in stride(from: trainIndices.count - 1, to: 1, by: -1) {
                let j = Int(srng.next() % UInt64(idx + 1))
                shufFeats.swapAt(trainIndices[idx], trainIndices[j])
            }

            let s2Acc = trainLinearClassifier(features: surf2, labels: labels, isTrain: isTrain, numClasses: task.numClasses, seed: 42)
            let ngAcc = trainLinearClassifier(features: ngram3, labels: labels, isTrain: isTrain, numClasses: task.numClasses, seed: 42)
            let unAcc = trainLinearClassifier(features: featsUntrained, labels: labels, isTrain: isTrain, numClasses: task.numClasses, seed: 42)
            let shAcc = trainLinearClassifier(features: shufFeats, labels: labels, isTrain: isTrain, numClasses: task.numClasses, seed: 42)
            let rfAcc = trainLinearClassifier(features: randProj, labels: labels, isTrain: isTrain, numClasses: task.numClasses, seed: 42)

            let p26Seeds = seeds.map { trainLinearClassifier(features: featsP26, labels: labels, isTrain: isTrain, numClasses: task.numClasses, seed: $0) }
            let p27Seeds = seeds.map { trainLinearClassifier(features: featsP27, labels: labels, isTrain: isTrain, numClasses: task.numClasses, seed: $0) }

            func meanStd(_ xs: [Float]) -> (Float, Float) {
                let m = xs.reduce(0, +) / Float(max(1, xs.count))
                let v = xs.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Float(max(1, xs.count))
                return (m, sqrt(v))
            }
            let (m26, s26) = meanStd(p26Seeds)
            let (m27, s27) = meanStd(p27Seeds)

            taskResults.append(SemanticProbeTaskResult(
                taskName: task.name,
                numClasses: task.numClasses,
                chanceAccuracy: 1.0 / Float(task.numClasses),
                surface2ByteAcc: s2Acc,
                ngram3ByteAcc: ngAcc,
                untrainedModelAcc: unAcc,
                shuffledStateControlAcc: shAcc,
                randomFeatureControlAcc: rfAcc,
                phase26ModelMeanAcc: m26,
                phase26ModelStd: s26,
                phase27ModelMeanAcc: m27,
                phase27ModelStd: s27
            ))
        }

        // Paraphrase Consistency Nearest-Neighbor Retrieval (Task 7 of Section 14)
        let paraPairs: [(String, String)] = [
            ("How many days make up a single week?", "What is the number of days in one week?"),
            ("Water freezes into solid ice at zero degrees.", "At 0 Celsius liquid water turns into solid ice."),
            ("Plants require light energy to make food.", "Sunlight is needed by green plants for nutrition."),
            ("The heart circulates blood through vessels.", "Blood is pumped around the body by the heart."),
            ("İnsan vücudunda kanı kalp pompalar.", "Damarlardaki kan dolaşımını kalp sağlar."),
            ("Bir yılda toplam dört mevsim yaşanır.", "Yıl içinde dört ayrı mevsim görülür."),
            ("Ses dalgaları boşlukta yayılamaz.", "Maddesel ortam olmadan ses ilerleyemez."),
            ("Üçgenin üç düz kenarı bulunur.", "Her üçgen üç kenardan meydana gelir.")
        ]
        func evalParaphraseNN(_ mdl: PFUnifiedArchitectureModeling) -> Float {
            let fA = extractFinalHiddenFeatures(model: mdl, texts: paraPairs.map { $0.0 })
            let fB = extractFinalHiddenFeatures(model: mdl, texts: paraPairs.map { $0.1 })
            var hits = 0
            for i in 0..<paraPairs.count {
                var bestJ = -1
                var bestCos: Float = -Float.infinity
                for j in 0..<paraPairs.count {
                    let c = cosine(fA[i], fB[j])
                    if c > bestCos { bestCos = c; bestJ = j }
                }
                if bestJ == i { hits += 1 }
            }
            return Float(hits) / Float(paraPairs.count)
        }

        return SemanticRepresentationReport(
            seedsEvaluated: seeds,
            tasks: taskResults,
            paraphraseNearestNeighborPhase26Acc: evalParaphraseNN(phase26Model),
            paraphraseNearestNeighborPhase27Acc: evalParaphraseNN(phase27Model),
            paraphraseNearestNeighborUntrainedAcc: evalParaphraseNN(untrained)
        )
    }

    private struct ProbeSample { let text: String; let label: Int; let isTrain: Bool }
    private struct ProbeTaskSpec { let name: String; let numClasses: Int; let samples: [ProbeSample] }

    private static func buildDocumentSeparatedProbeTasks() -> [ProbeTaskSpec] {
        // Notice: Held-out test samples (`isTrain == false`) end with identical neutral suffixes `" -> answer"`
        // so immediate 2-byte final-character cues CANNOT trivially solve any task!
        func makeSpec(_ name: String, _ classes: [[String]]) -> ProbeTaskSpec {
            var list: [ProbeSample] = []
            for (cIdx, items) in classes.enumerated() {
                for (iIdx, s) in items.enumerated() {
                    list.append(ProbeSample(text: s + " ->", label: cIdx, isTrain: iIdx < (items.count * 2 / 3)))
                }
            }
            return ProbeTaskSpec(name: name, numClasses: classes.count, samples: list)
        }

        let t1 = makeSpec("1_question_category", [
            ["Where is Tokyo located", "Where does the Nile flow", "Hangi şehir başkenttir", "Neresi Anadolu platosudur", "Where do penguins live", "Ege Denizi nerededir"],
            ["Why does ice float", "Why do stars shine", "Demir neden paslanır", "Gökyüzü neden mavidir", "Why do objects fall", "Su neden kaynar"],
            ["How many sides on a cube", "How many hours in a day", "Bir yılda kaç ay vardır", "Sekizgen kaç kenarlıdır", "How many planets orbit the Sun", "Bir saat kaç dakikadır"]
        ])
        let t2 = makeSpec("2_answer_type", [
            ["Capital of France", "Capital of Germany", "Türkiye'nin başkenti", "İtalya'nın başkenti", "Largest city in Japan", "Norveç'in başkenti"],
            ["Sum of five and four", "Degrees in a triangle", "Üç artı yedi sonucu", "Bir haftadaki gün sayısı", "Product of six and three", "Kaynama sıcaklığı derecesi"],
            ["Is ice colder than steam", "Does sound travel in vacuum", "Ay kendi ışığını üretir mi", "Bakır elektriği iletir mi", "Do fish live in water", "Ses boşlukta yayılır mı"]
        ])
        let t3 = makeSpec("3_topic_identity", [
            ["Galaxies stars orbits planets nebula telescope", "Gezegenler yıldızlar yörünge teleskop uzay galaksi", "Solar eclipse comet asteroid gravity moon", "Güneş tutulması kuyruklu yıldız çekim uydu", "Supernova lightyear spectrum", "Takımyıldız ışık yılı evren"],
            ["Cells mitochondria membrane oxygen blood enzyme", "Hücre zar protein enzim doku solunum damar", "Photosynthesis leaf root seed organism", "Fotosentez yaprak kök tohum organizma büyüme", "Lungs heart muscle neuron", "Kalp akciğer kas sinir hücresi"],
            ["Compiler memory pointer array binary algorithm", "Derleyici bellek dizin algoritma ikili kod", "Kernel thread buffer register latency", "Çekirdek tampon bellek gecikme işlemci", "Function loop variable stack", "Fonksiyon döngü değişken yığın"]
        ])
        let t4 = makeSpec("4_entity_relationships", [
            ["Paris relates to France", "Tokyo relates to Japan", "Ankara ile Türkiye ilişkisi", "Roma ile İtalya ilişkisi", "Berlin relates to Germany", "Oslo ile Norveç ilişkisi"],
            ["Retina belongs to eye", "Ventricle belongs to heart", "Yaprak ağacın parçasıdır", "Kök bitkinin bölümüdür", "Cortex belongs to brain", "Akciğer solunum sistemindedir"],
            ["Seven plus five gives twelve", "Nine minus four gives five", "Altı kere üç on sekiz", "On bölü iki beş", "Four times two gives eight", "Sekiz artı üç on bir"]
        ])
        let t5 = makeSpec("5_sentence_level_context", [
            ["Snow covered every roof and frozen lake. People walked outside today", "Heavy frost iced the windshield all night. Morning arrived quietly", "Kar bütün yolları kapladı ve göl dondu. Sabah dışarı çıkıldı", "Dondurucu rüzgâr kırağı bıraktı. Sokaklar sessizdi", "Blizzards froze the river solid. Travelers waited", "Buz tutan çatılardan sarkıtlar sarktı. Gün başladı"],
            ["Blazing midday sun heated the dry sand. People walked outside today", "Humid tropical heat filled the summer valley. Morning arrived quietly", "Kavurucu yaz güneşi kumsalı ısıttı. Sabah dışarı çıkıldı", "Sıcak rüzgâr tarlaları kuruttu. Sokaklar sessizdi", "Heatwaves baked the desert stones. Travelers waited", "Temmuz sıcağında gölge arandı. Gün başladı"]
        ])
        let t6 = makeSpec("6_contradictory_statements", [
            ["Box A is heavier than Box B, and Box B is heavier than Box C", "Water froze at zero degrees and remained solid at minus ten", "Kutu A, Kutu B'den büyüktür ve B de C'den büyüktür", "Güneş doğudan doğdu ve akşam batıdan battı", "All metals conduct current, and copper wire conducted current", "Üçgenin üç kenarı vardır ve bu şekil üç kenarlıdır"],
            ["Box A is heavier than Box B, yet Box B is heavier than Box A", "Water boiled into steam because it was frozen solid ice", "Kutu A, Kutu B'den büyüktür ama Kutu A, B'den küçüktür", "Tamamen sessiz odada sağır edici gürültü yankılandı", "The empty basket was completely full of heavy stones", "Hiç kenarı olmayan daire dört köşeli bir karedir"]
        ])
        let t7 = makeSpec("7_compositional_role_order", [
            ["Alice gave the notebook to Bob", "Clara sent the message to David", "Ayşe kitabı Mehmet'e verdi", "Zeynep mektubu Kerem'e gönderdi", "Alice taught math to Bob", "Ayşe kalemi Mehmet'e uzattı"],
            ["Bob gave the notebook to Alice", "David sent the message to Clara", "Mehmet kitabı Ayşe'ye verdi", "Kerem mektubu Zeynep'e gönderdi", "Bob taught math to Alice", "Mehmet kalemi Ayşe'ye uzattı"]
        ])

        return [t1, t2, t3, t4, t5, t6, t7]
    }

    private static func extractFinalHiddenFeatures(model: PFUnifiedArchitectureModeling, texts: [String]) -> [[Float]] {
        var out: [[Float]] = []
        out.reserveCapacity(texts.count)
        for s in texts {
            var toks: [Int32] = [258]
            for b in s.utf8 { toks.append(Int32(b)) }
            let inp = MLXArray(toks).reshaped([1, toks.count])
            let (_, finalSt) = model.forwardSequenceOpaque(tokens: inp, initialState: nil, isDocumentStart: true)
            // Down-project `[sFast, sMid, sPhrase, sSlow, sUltra]` (`1280` -> `80` pooled buckets) for well-conditioned small-N linear probing
            let bands = [finalSt["sFast"], finalSt["sMid"], finalSt["sPhrase"], finalSt["sSlow"], finalSt["sUltra"]].compactMap { $0 }
            let cat = concatenated(bands, axis: -1)
            eval(cat)
            let raw = cat.asArray(Float.self)
            var pooled = [Float](repeating: 0, count: 80)
            let strideSz = max(1, raw.count / 80)
            for i in 0..<80 {
                var acc: Float = 0
                for k in 0..<strideSz where (i * strideSz + k) < raw.count {
                    acc += raw[i * strideSz + k]
                }
                pooled[i] = acc / Float(strideSz)
            }
            out.append(pooled)
        }
        return out
    }

    private static func surface2ByteVector(_ s: String) -> [Float] {
        let bytes = Array(s.utf8)
        var v = [Float](repeating: 0, count: 64)
        if let b1 = bytes.last { v[Int(b1) % 32] = 1.0 }
        if bytes.count >= 2 { v[32 + (Int(bytes[bytes.count - 2]) % 32)] = 1.0 }
        return v
    }

    private static func hashedTrigramVector(_ s: String, dim: Int) -> [Float] {
        let bytes = Array(s.utf8)
        var v = [Float](repeating: 0, count: dim)
        guard bytes.count >= 3 else { return v }
        for i in 0..<(bytes.count - 2) {
            let h = (Int(bytes[i]) &* 31 &+ Int(bytes[i + 1]) &* 131 &+ Int(bytes[i + 2])) & 0x7fffffff
            v[h % dim] += 1.0
        }
        let norm = max(1e-6, sqrt(v.reduce(0) { $0 + $1 * $1 }))
        return v.map { $0 / norm }
    }

    private static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        var d: Float = 0, na: Float = 0, nb: Float = 0
        for i in 0..<min(a.count, b.count) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
        return d / max(1e-9, sqrt(na) * sqrt(nb))
    }

    private static func trainLinearClassifier(
        features: [[Float]],
        labels: [Int],
        isTrain: [Bool],
        numClasses: Int,
        seed: UInt64
    ) -> Float {
        guard let dim = features.first?.count, dim > 0 else { return 0.0 }
        var rng = SplitMix64(seed: seed)
        var w = [Float](repeating: 0, count: numClasses * dim)
        var b = [Float](repeating: 0, count: numClasses)
        for i in 0..<w.count {
            w[i] = (Float(rng.next() % 1000) / 1000.0 - 0.5) * 0.02
        }

        let lr: Float = 0.08
        let wd: Float = 1e-3
        for _ in 0..<180 {
            for idx in 0..<features.count where isTrain[idx] {
                let x = features[idx]
                let y = labels[idx]
                var logits = [Float](repeating: 0, count: numClasses)
                var maxL: Float = -Float.infinity
                for c in 0..<numClasses {
                    var s = b[c]
                    let off = c * dim
                    for d in 0..<dim { s += w[off + d] * x[d] }
                    logits[c] = s
                    if s > maxL { maxL = s }
                }
                var sumExp: Float = 0
                for c in 0..<numClasses { logits[c] = exp(logits[c] - maxL); sumExp += logits[c] }
                for c in 0..<numClasses {
                    let prob = logits[c] / max(1e-9, sumExp)
                    let grad = prob - (c == y ? 1.0 : 0.0)
                    b[c] -= lr * grad
                    let off = c * dim
                    for d in 0..<dim {
                        w[off + d] = w[off + d] * (1.0 - lr * wd) - lr * grad * x[d]
                    }
                }
            }
        }

        var hits = 0, tot = 0
        for idx in 0..<features.count where !isTrain[idx] {
            let x = features[idx]
            var bestC = 0, bestS: Float = -Float.infinity
            for c in 0..<numClasses {
                var s = b[c]
                let off = c * dim
                for d in 0..<dim { s += w[off + d] * x[d] }
                if s > bestS { bestS = s; bestC = c }
            }
            if bestC == labels[idx] { hits += 1 }
            tot += 1
        }
        return tot > 0 ? Float(hits) / Float(tot) : 0.0
    }
}

// MARK: - 3. Genuine Reasoning Acquisition: Standard V2-10M vs Delta-Rule Experimental V2-10M (Sections 12 & 15)

public struct ReasoningTaskComparisonEntry: Codable, Sendable {
    public let taskName: String
    public let heldOutTrials: Int
    public let phase26PreTrainedExactAcc: Float
    public let phase26PreTrainedNLL: Float
    public let phase27SelectiveTrainedExactAcc: Float
    public let phase27SelectiveTrainedNLL: Float
    public let phase27SelectiveMeanProb: Float
    public let phase27DeltaTrainedExactAcc: Float
    public let phase27DeltaTrainedNLL: Float
    public let phase27DeltaMeanProb: Float
}

public struct ReasoningAcquisitionReport: Codable, Sendable {
    public let deltaCheckpointDirectory: String
    public let trainingStepsPerModel: Int
    public let wallClockSecondsTotal: Double
    public let totalHeldOutTrials: Int
    public let phase26OverallExactMatches: Int
    public let phase26OverallExactAcc: Float
    public let phase27SelectiveExactMatches: Int
    public let phase27SelectiveExactAcc: Float
    public let phase27SelectiveCI95Low: Float
    public let phase27SelectiveCI95High: Float
    public let phase27DeltaExactMatches: Int
    public let phase27DeltaExactAcc: Float
    public let phase27DeltaCI95Low: Float
    public let phase27DeltaCI95High: Float
    public let contextLengthSensitivitySelective: [String: Float] // "16B", "64B", "192B"
    public let contextLengthSensitivityDelta: [String: Float]
    public let tasks: [ReasoningTaskComparisonEntry]
}

public enum PFPhase27ReasoningAcquisitionEngine {

    private struct ReasoningInstance {
        let task: String
        let prompt: String
        let target: String
    }

    /// Generates strictly disjoint procedural training vs held-out test sets across all 8 Section 15 tasks!
    /// Guarantees 6 unseen held-out test trials per task (`48` total) with zero prompt overlap against training!
    public static func countDisjointHeldOutReasoningTrials() -> Int {
        generateDisjointReasoningSets().test.count
    }

    private static func generateDisjointReasoningSets() -> (train: [ReasoningInstance], test: [ReasoningInstance], lengthProbes: [(String, [ReasoningInstance])]) {
        let keysPool = ["K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K9", "K10", "K11", "K12"]
        let valsPool = ["red", "blue", "gold", "jade", "zinc", "oak", "pine", "fern", "silk", "clay", "mint", "ruby"]
        let fillers = [
            "Steady winds blow across calm rivers daily.",
            "Quiet clouds drift above stone bridges slowly.",
            "Bright stars shine over deep valleys nightly.",
            "Gentle waves move along sandy shores calmly."
        ]
        var rng = SplitMix64(seed: 2715)
        var train: [ReasoningInstance] = []
        var test: [ReasoningInstance] = []

        func pickDistinct(_ arr: [String], _ k: Int, _ r: inout SplitMix64) -> [String] {
            var copy = arr
            for i in stride(from: copy.count - 1, to: 1, by: -1) {
                let j = Int(r.next() % UInt64(i + 1))
                copy.swapAt(i, j)
            }
            return Array(copy.prefix(k))
        }

        let allTasks = [
            "1_associative_recall", "2_multiple_kv", "3_delayed_retrieval", "4_symbolic_substitution",
            "5_simple_arithmetic", "6_logical_implication", "7_compositional_rules", "8_distractor_resistance"
        ]
        var testCounts: [String: Int] = Dictionary(uniqueKeysWithValues: allTasks.map { ($0, 0) })
        var trainCounts: [String: Int] = Dictionary(uniqueKeysWithValues: allTasks.map { ($0, 0) })
        var seenPrompts: Set<String> = []

        for idx in 0..<260 {
            let ks = pickDistinct(keysPool, 3, &rng)
            let vs = pickDistinct(valsPool, 3, &rng)
            let fil = fillers[idx % fillers.count]

            // 1. Associative Recall (`12 * 12 = 144` combinations)
            let p1 = "RECALL \(ks[0])=\(vs[0]) | \(ks[0])?"
            // 2. Multiple KV Relationships (`3` pairs)
            let qSlot = Int(rng.next() % 3)
            let p2 = "MKV \(ks[0])=\(vs[0]); \(ks[1])=\(vs[1]); \(ks[2])=\(vs[2]) | \(ks[qSlot])?"
            let t2 = vs[qSlot]
            // 3. Delayed Retrieval (`12 * 12 * 4 = 576` combinations)
            let p3 = "DELAY \(ks[1])=\(vs[1]). \(fil) | \(ks[1])?"
            // 4. Symbolic Substitution (`X -> Y, Y -> Z => X -> Z`)
            let p4 = "SUB \(ks[0])->\(ks[1]); \(ks[1])->\(vs[2]) | \(ks[0])->?"
            // 5. Simple Arithmetic (disjoint train vs held-out pairs!)
            let a = Int(rng.next() % 9) + 1
            let b = Int(rng.next() % 9) + 1
            let isHeldOutPair = ((a + b * 3) % 5 == 0)
            let p5 = "ADD \(a)+\(b)="
            let t5 = "\(a + b)"
            // 6. Logical Implication (`12 * 12 * 2 = 288` combinations)
            let tf = (rng.next() % 2 == 0)
            let p6 = tf
                ? "LOGIC If \(ks[0]) then \(vs[0]). \(ks[0])=YES | Result?"
                : "LOGIC If \(ks[0]) then \(vs[0]). \(ks[0])=NO | Result?"
            let t6 = tf ? vs[0] : "none"
            // 7. Compositional Rules (`SWAP(a,b) => b-a`)
            let p7 = "COMP SWAP(\(vs[0]),\(vs[1]))="
            let t7 = "\(vs[1])-\(vs[0])"
            // 8. Distractor Resistance (`12 * 11 * 10 = 1,320` combinations!)
            let p8 = "NOISE #1=\(vs[0]); TARGET=\(vs[2]); #2=\(vs[1]) | TARGET?"
            let t8 = vs[2]

            let candidates: [ReasoningInstance] = [
                .init(task: "1_associative_recall", prompt: p1, target: vs[0]),
                .init(task: "2_multiple_kv", prompt: p2, target: t2),
                .init(task: "3_delayed_retrieval", prompt: p3, target: vs[1]),
                .init(task: "4_symbolic_substitution", prompt: p4, target: vs[2]),
                .init(task: "5_simple_arithmetic", prompt: p5, target: t5),
                .init(task: "6_logical_implication", prompt: p6, target: t6),
                .init(task: "7_compositional_rules", prompt: p7, target: t7),
                .init(task: "8_distractor_resistance", prompt: p8, target: t8)
            ]

            for c in candidates {
                if c.task == "5_simple_arithmetic" {
                    if isHeldOutPair {
                        if (testCounts[c.task] ?? 0) < 6 && seenPrompts.insert(c.prompt).inserted {
                            test.append(c)
                            testCounts[c.task, default: 0] += 1
                        }
                    } else if (trainCounts[c.task] ?? 0) < 56 {
                        train.append(c)
                        trainCounts[c.task, default: 0] += 1
                    }
                } else {
                    // Reserve every 6th unique combination for unseen test until 6 test trials are collected, rest go to train!
                    let wantTest = (idx % 6 == 5) && ((testCounts[c.task] ?? 0) < 6)
                    if wantTest {
                        if seenPrompts.insert(c.prompt).inserted {
                            test.append(c)
                            testCounts[c.task, default: 0] += 1
                        }
                    } else if (trainCounts[c.task] ?? 0) < 56 && seenPrompts.insert(c.prompt).inserted {
                        train.append(c)
                        trainCounts[c.task, default: 0] += 1
                    }
                }
            }
        }

        // Context-length sensitivity probes (`16B`, `64B`, `192B` filler)
        var lenProbes: [(String, [ReasoningInstance])] = []
        for (lbl, fillerCount) in [("16B", 1), ("64B", 4), ("192B", 12)] {
            let filler = Array(repeating: "calm river wind ", count: fillerCount).joined()
            var items: [ReasoningInstance] = []
            for i in 0..<8 {
                let k = keysPool[i % keysPool.count]
                let v = valsPool[(i + 3) % valsPool.count]
                items.append(.init(task: "length_\(lbl)", prompt: "DELAY \(k)=\(v). \(filler)| \(k)?", target: v))
            }
            lenProbes.append((lbl, items))
        }

        return (train, test, lenProbes)
    }

    public static func runStudy(
        sourceCheckpointDir: URL = URL(fileURLWithPath: "Checkpoints/phase26_production_10m/latest"),
        deltaCheckpointDir: URL = URL(fileURLWithPath: "Checkpoints/phase27_delta_memory_experimental"),
        stepsPerModel: Int = 440
    ) throws -> ReasoningAcquisitionReport {
        let sets = generateDisjointReasoningSets()

        // Load baseline Phase 26 V2-10M
        let p26Model = PFUnifiedNeuralArchitectureV2_10M()
        let dummySched = PFPhase26CorpusScheduler(records: [], numLanes: 1)
        let loader26 = PFSustainedLearningEngineV4(model: p26Model, scheduler: dummySched, batchSize: 2, chunkSize: 128)
        _ = try loader26.migrateOrRestore(from: sourceCheckpointDir, preserveOptimizerState: false)

        // Clone two trainable 10M models: (A) Standard Selective-Erasure V2-10M, (B) Experimental Delta-Rule V2-10M
        let selModel = PFUnifiedNeuralArchitectureV2_10M()
        selModel.parameters = p26Model.parameters
        eval(Array(selModel.parameters.values))

        let deltaModel = PFUnifiedNeuralArchitectureV2_DeltaExperimental()
        deltaModel.copyCompatibleBackbone(from: p26Model)
        eval(Array(deltaModel.parameters.values))

        let encodedTrain = sets.train.map { inst in
            PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [DialogueTurnPair(userText: inst.prompt, assistantText: inst.target)],
                language: "en"
            )
        }
        let maxLen = min(144, max(64, (encodedTrain.map { $0.tokens.count }.max() ?? 96) + 2))
        let batchSize = 8

        let t0 = DispatchTime.now()
        trainReasoningModel(model: selModel, episodes: encodedTrain, steps: stepsPerModel, batchSize: batchSize, maxLen: maxLen, baseLR: 2.2e-4, seed: 101)
        trainReasoningModel(model: deltaModel, episodes: encodedTrain, steps: stepsPerModel, batchSize: batchSize, maxLen: maxLen, baseLR: 2.2e-4, seed: 101)
        let wallSec = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9

        // Save isolated Delta experimental checkpoint under `Checkpoints/phase27_delta_memory_experimental/latest`
        saveDeltaExperimentalCheckpoint(model: deltaModel, dir: deltaCheckpointDir.appendingPathComponent("latest"))

        let taskNames = [
            "1_associative_recall", "2_multiple_kv", "3_delayed_retrieval", "4_symbolic_substitution",
            "5_simple_arithmetic", "6_logical_implication", "7_compositional_rules", "8_distractor_resistance"
        ]

        var entries: [ReasoningTaskComparisonEntry] = []
        var hits26 = 0, hitsSel = 0, hitsDel = 0, totalTrials = 0

        for tn in taskNames {
            let sub = sets.test.filter { $0.task == tn }
            guard !sub.isEmpty else { continue }
            let r26 = evalReasoningList(model: p26Model, items: sub)
            let rSel = evalReasoningList(model: selModel, items: sub)
            let rDel = evalReasoningList(model: deltaModel, items: sub)
            hits26 += r26.hits; hitsSel += rSel.hits; hitsDel += rDel.hits
            totalTrials += sub.count
            entries.append(ReasoningTaskComparisonEntry(
                taskName: tn,
                heldOutTrials: sub.count,
                phase26PreTrainedExactAcc: r26.acc,
                phase26PreTrainedNLL: r26.nll,
                phase27SelectiveTrainedExactAcc: rSel.acc,
                phase27SelectiveTrainedNLL: rSel.nll,
                phase27SelectiveMeanProb: exp(-min(10.0, rSel.nll)),
                phase27DeltaTrainedExactAcc: rDel.acc,
                phase27DeltaTrainedNLL: rDel.nll,
                phase27DeltaMeanProb: exp(-min(10.0, rDel.nll))
            ))
        }

        var lenSel: [String: Float] = [:], lenDel: [String: Float] = [:]
        for (lbl, items) in sets.lengthProbes {
            lenSel[lbl] = evalReasoningList(model: selModel, items: items).acc
            lenDel[lbl] = evalReasoningList(model: deltaModel, items: items).acc
        }

        let ciSel = wilsonCI95(successes: hitsSel, total: totalTrials)
        let ciDel = wilsonCI95(successes: hitsDel, total: totalTrials)
        let nTot = Float(max(1, totalTrials))

        return ReasoningAcquisitionReport(
            deltaCheckpointDirectory: deltaCheckpointDir.path,
            trainingStepsPerModel: stepsPerModel,
            wallClockSecondsTotal: wallSec,
            totalHeldOutTrials: totalTrials,
            phase26OverallExactMatches: hits26,
            phase26OverallExactAcc: Float(hits26) / nTot,
            phase27SelectiveExactMatches: hitsSel,
            phase27SelectiveExactAcc: Float(hitsSel) / nTot,
            phase27SelectiveCI95Low: ciSel.0,
            phase27SelectiveCI95High: ciSel.1,
            phase27DeltaExactMatches: hitsDel,
            phase27DeltaExactAcc: Float(hitsDel) / nTot,
            phase27DeltaCI95Low: ciDel.0,
            phase27DeltaCI95High: ciDel.1,
            contextLengthSensitivitySelective: lenSel,
            contextLengthSensitivityDelta: lenDel,
            tasks: entries
        )
    }

    private static func trainReasoningModel(
        model: PFUnifiedArchitectureModeling,
        episodes: [(tokens: [Int32], lossMask: [Float], responseByteCount: Int)],
        steps: Int,
        batchSize: Int,
        maxLen: Int,
        baseLR: Float,
        seed: UInt64
    ) {
        guard !episodes.isEmpty else { return }
        let paramKeys = Array(model.parameters.keys).sorted()
        var mMoments: [String: MLXArray] = [:]
        var vMoments: [String: MLXArray] = [:]
        for k in paramKeys {
            let sh = model.parameters[k]!.shape
            mMoments[k] = MLXArray.zeros(sh)
            vMoments[k] = MLXArray.zeros(sh)
        }
        let beta1: Float = 0.90
        let beta2: Float = 0.995
        let adamEps: Float = 1e-8
        let wd: Float = 1e-5
        var rng = SplitMix64(seed: seed)

        for step in 0..<steps {
            let p = Float(step) / Float(max(1, steps - 1))
            let curLR: Float = (step < 15)
                ? (baseLR * Float(step + 1) / 15.0)
                : (2.5e-5 + 0.5 * (1.0 + cos(Float.pi * p)) * (baseLR - 2.5e-5))

            var flatToks = [Int32](repeating: PFDialogueControlTokens.padToken, count: batchSize * maxLen)
            var flatMask = [Float](repeating: 0.0, count: batchSize * maxLen)
            for r in 0..<batchSize {
                let ep = episodes[Int(rng.next() % UInt64(episodes.count))]
                let cLen = min(maxLen, ep.tokens.count)
                for c in 0..<cLen {
                    flatToks[r * maxLen + c] = ep.tokens[c]
                    flatMask[r * maxLen + c] = ep.lossMask[c]
                }
            }
            let tArr = MLXArray(flatToks).reshaped([batchSize, maxLen])
            let mArr = MLXArray(flatMask).reshaped([batchSize, maxLen])
            let curParams = model.parameters
            let pVals = paramKeys.map { curParams[$0]! }

            let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var d: [String: MLXArray] = [:]
                d.reserveCapacity(paramKeys.count)
                for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                model.parameters = d
                let (l, _) = model.lossOpaque(tokens: tArr, lossMask: mArr, initialState: nil, isDocumentStart: true)
                return [l]
            }, argumentNumbers: Array(0..<pVals.count))

            let (lArr, gList) = vg(pVals)
            var gDict: [String: MLXArray] = [:]
            for (i, k) in paramKeys.enumerated() { gDict[k] = gList[i] }
            let (clipped, normArr) = GradientEngine.clipGradientsGPU(gDict, maxNorm: 1.0)
            eval([lArr[0], normArr] + Array(clipped.values))
            if lArr[0].item(Float.self).isFinite && normArr.item(Float.self).isFinite {
                let stepT = Float(step + 1)
                let bc1 = 1.0 - pow(beta1, stepT)
                let bc2 = 1.0 - pow(beta2, stepT)
                let stepSize = curLR / bc1
                var upd: [String: MLXArray] = [:]
                upd.reserveCapacity(paramKeys.count)
                for k in paramKeys {
                    let param = curParams[k]!
                    let g = clipped[k]!
                    let mNew = mMoments[k]! * beta1 + g * (1.0 - beta1)
                    let vNew = vMoments[k]! * beta2 + (g * g) * (1.0 - beta2)
                    mMoments[k] = mNew
                    vMoments[k] = vNew
                    let denom = sqrt(vNew / bc2) + adamEps
                    upd[k] = param * (1.0 - curLR * wd) - (mNew / denom) * stepSize
                }
                eval(Array(upd.values) + Array(mMoments.values) + Array(vMoments.values))
                model.parameters = upd
            } else {
                model.parameters = curParams
            }
        }
    }

    private static func evalReasoningList(model: PFUnifiedArchitectureModeling, items: [ReasoningInstance]) -> (hits: Int, acc: Float, nll: Float) {
        var hits = 0
        var sumNLL: Float = 0
        for item in items {
            let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [DialogueTurnPair(userText: item.prompt, assistantText: item.target)],
                language: "en"
            )
            let (l, _) = model.lossOpaque(
                tokens: MLXArray(enc.tokens).reshaped([1, enc.tokens.count]),
                lossMask: MLXArray(enc.lossMask).reshaped([1, enc.lossMask.count]),
                initialState: nil,
                isDocumentStart: true
            )
            eval(l)
            sumNLL += l.item(Float.self)

            let gen = PFPhase27ForensicSuite.generateDialogueSample(
                model: model, prompt: item.prompt, lang: "en", initialState: nil,
                temp: 0.0, maxBytes: 32, seed: 42
            )
            let clean = gen.text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if clean == item.target.lowercased() { hits += 1 }
        }
        let n = Float(max(1, items.count))
        return (hits, Float(hits) / n, sumNLL / n)
    }

    private static func wilsonCI95(successes: Int, total: Int) -> (Float, Float) {
        guard total > 0 else { return (0, 0) }
        let n = Double(total)
        let p = Double(successes) / n
        let z = 1.96
        let z2 = z * z
        let denom = 1.0 + z2 / n
        let center = (p + z2 / (2.0 * n)) / denom
        let half = (z * sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
        return (Float(max(0.0, center - half)), Float(min(1.0, center + half)))
    }

    private static func saveDeltaExperimentalCheckpoint(model: PFUnifiedNeuralArchitectureV2_DeltaExperimental, dir: URL) {
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let pMap = model.parameters
        eval(Array(pMap.values))
        var pFloats: [String: [Float]] = [:]
        var sMap: [String: [Int]] = [:]
        for k in pMap.keys.sorted() {
            let arr = pMap[k]!
            pFloats[k] = arr.asArray(Float.self)
            sMap[k] = arr.shape
        }
        if let wData = try? PropertyListSerialization.data(fromPropertyList: pFloats, format: .binary, options: 0) {
            let sha = SHA256.hash(data: wData).map { String(format: "%02x", $0) }.joined()
            try? wData.write(to: dir.appendingPathComponent("weights.bin"))
            try? JSONSerialization.data(withJSONObject: sMap, options: [.sortedKeys]).write(to: dir.appendingPathComponent("shapes.json"))
            let meta: [String: Any] = [
                "schemaVersion": 27,
                "experimental": true,
                "architecture": model.architectureIdentifier,
                "parameterCount": model.parameterCount,
                "weightsSHA256": sha,
                "notes": "Isolated experimental Delta-Rule relational memory checkpoint (does NOT replace production V2-10M).",
                "timestamp": ISO8601DateFormatter().string(from: Date())
            ]
            if let mData = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
                try? mData.write(to: dir.appendingPathComponent("metadata.json"))
            }
        }
    }
}

// MARK: - 4. Bilingual Dialogue Benchmark (>=50 EN + >=50 TR) & Mandatory 16-Prompt Raw Matrix (Sections 17 & 18)

public struct BilingualConversationalBenchmarkEntry: Codable, Sendable {
    public let modelLabel: String
    public let englishQuestionsCount: Int
    public let turkishQuestionsCount: Int
    public let meanEnglishResponseNLL: Float
    public let meanTurkishResponseNLL: Float
    public let overallResponseNLL: Float
    public let correctAnswerRank1Acc: Float
    public let meanConditionalInfoGain: Float
    public let deterministicFactualRecallExactAcc: Float
    public let languageConsistencyPct: Float
    public let eosTerminationRatePct: Float
    public let mean4GramRepetitionPct: Float
    public let wikiHeaderArtifactRatePct: Float
    public let multiTurnContextRank1Acc: Float
}

public struct MandatoryRawGenerationEntry: Codable, Sendable {
    public let modelLabel: String
    public let language: String
    public let prompt: String
    public let greedyOutput: String
    public let temp05Output: String
    public let temp07Output: String
    public let temp09Output: String
    public let greedyHitEOS: Bool
    public let temp07HitEOS: Bool
}

public struct MultiTurnRawGenerationEntry: Codable, Sendable {
    public let modelLabel: String
    public let language: String
    public let turn1Prompt: String
    public let turn1GreedyResponse: String
    public let turn2FollowUpPrompt: String
    public let turn2GreedyResponse: String
}

public enum PFBilingualConversationalBenchmark {

    public struct BenchmarkQuestion: Sendable {
        public let lang: String
        public let category: String
        public let question: String
        public let referenceAnswer: String
        public let distractors: [String]
        public let isDeterministicShortAnswer: Bool
    }

    /// Builds `52` English + `52` Turkish = `104` strictly independent held-out conversational questions!
    public static func build104HeldOutQuestions() -> [BenchmarkQuestion] {
        var list: [BenchmarkQuestion] = []

        // 52 Independent English Questions (13 Greetings/Social, 13 Factual, 13 Explanations/Paraphrases, 13 Recall/Numeric)
        let enBase: [(String, String, String, String, Bool)] = [
            ("social", "Hello! How can we collaborate today?", "Hello! Share your question or topic and we can work through it step by step.", "Pure iron melts above 1500 degrees.", false),
            ("social", "Good afternoon, is everything running smoothly?", "Good afternoon! Yes, everything is running smoothly.", "Jupiter is a gas giant.", false),
            ("social", "Thanks a lot for answering my question.", "You are welcome! Feel free to ask anytime.", "A square has four right angles.", false),
            ("social", "Could you keep your reply concise?", "Certainly, I will keep my reply brief and direct.", "Salt dissolves in warm water.", false),
            ("social", "Good morning, nice to talk with you.", "Good morning! Nice talking with you as well.", "Carbon has atomic number six.", false),
            ("social", "I appreciate your patience.", "Happy to help whenever you need.", "Oceans cover seventy percent of Earth.", false),
            ("social", "See you tomorrow!", "See you tomorrow! Have a productive day.", "Chlorophyll absorbs red and blue light.", false),
            ("social", "Are you an external cloud API?", "No, I am a local stateful neural model running natively on Apple Silicon.", "Rome is in Italy.", false),
            ("social", "Can you read Turkish as well as English?", "Yes, I process both English and Turkish directly as UTF-8 bytes.", "Triangles sum to 180 degrees.", false),
            ("social", "Welcome! Shall we test some questions?", "Thank you! Yes, go ahead with your questions.", "Ice is less dense than liquid water.", false),
            ("social", "Hi! Hope your system memory is healthy.", "Hi! Memory consumption is stable and within limits.", "Venus has a dense atmosphere.", false),
            ("social", "Thank you and goodbye!", "You are welcome! Goodbye.", "Copper is reddish-brown.", false),
            ("social", "Hello there, ready when you are.", "Hello! Ready for your input.", "Sound travels through air.", false),

            ("factual", "What is the capital of Canada?", "The capital of Canada is Ottawa.", "The capital of Canada is Sydney.", true),
            ("factual", "What is the capital of Egypt?", "The capital of Egypt is Cairo.", "The capital of Egypt is Lisbon.", true),
            ("factual", "What is the capital of Greece?", "The capital of Greece is Athens.", "The capital of Greece is Dublin.", true),
            ("factual", "Which planet is famous for its prominent ring system?", "Saturn is famous for its prominent ring system.", "Mercury is famous for rings.", true),
            ("factual", "How many minutes are in two hours?", "There are 120 minutes in two hours.", "There are 45 minutes in two hours.", true),
            ("factual", "How many legs does an insect have?", "An insect has six legs.", "An insect has twelve legs.", true),
            ("factual", "Which gas makes up most of Earth's atmosphere?", "Nitrogen makes up about 78 percent of Earth's atmosphere.", "Helium makes up most of the atmosphere.", false),
            ("factual", "What instrument measures atmospheric pressure?", "A barometer measures atmospheric pressure.", "A ruler measures atmospheric pressure.", false),
            ("factual", "How many sides does a square have?", "A square has four equal sides.", "A square has seven sides.", true),
            ("factual", "Which continent lies at the South Pole?", "Antarctica lies at the South Pole.", "Europe lies at the South Pole.", true),
            ("factual", "What is the chemical symbol for gold?", "The chemical symbol for gold is Au.", "The chemical symbol for gold is Fe.", true),
            ("factual", "Which blood vessels carry blood away from the heart?", "Arteries carry blood away from the heart.", "Nerves carry blood away from the heart.", false),
            ("factual", "How many months have 30 or more days in a year?", "Eleven months have at least 30 days.", "Two months have 30 days.", false),

            ("explanation", "Why does a cold glass collect water droplets on a humid day?", "Humid air cools below its dew point on the cold glass surface, causing water vapor to condense into liquid droplets.", "The capital of Greece is Athens.", false),
            ("explanation", "Why do astronauts float inside an orbiting spacecraft?", "Both the spacecraft and the astronauts are in continuous free fall around Earth at the same orbital acceleration.", "An insect has six legs.", false),
            ("explanation", "How does insulation keep a house warm in winter?", "Thermal insulation traps pockets of still air that slow heat conduction and convection toward the colder outdoors.", "Gold has symbol Au.", false),
            ("explanation", "Why do shadows change length during the day?", "As Earth rotates, the Sun's apparent elevation angle changes, lengthening shadows near sunrise and sunset.", "Ottawa is in Canada.", false),
            ("explanation", "Why is clean drinking water critical for public health?", "Clean water prevents waterborne infections and supports hydration and cellular metabolism.", "Saturn has icy rings.", false),
            ("explanation", "How does boiling sterilize water?", "Sustained high temperature denatures microbial proteins and destroys bacteria and viruses.", "A square has four sides.", false),
            ("explanation", "Why do cyclists wear helmets?", "Helmets absorb and spread impact energy during a fall, protecting the skull and brain.", "Nitrogen is a gas.", false),
            ("explanation", "What causes ocean tides on Earth?", "Gravitational pull from the Moon and the Sun combined with Earth's rotation creates ocean tides.", "Cairo is in Egypt.", false),
            ("explanation", "Why does salt melt ice on winter roads?", "Dissolved salt lowers the freezing point of water through freezing-point depression.", "Arteries carry blood.", false),
            ("explanation", "How do vaccines train the immune system?", "Vaccines safely expose the immune system to target antigens so memory cells respond rapidly to future infection.", "Two hours equal 120 minutes.", false),
            ("explanation", "Why do desert nights become cold quickly?", "Dry air and clear skies hold little water vapor, allowing surface heat to radiate rapidly into space.", "Antarctica is cold.", false),
            ("explanation", "Why does wood float on water while stone sinks?", "Wood has an average density lower than water, whereas stone is denser than water.", "Barometers measure pressure.", false),
            ("explanation", "What is the purpose of an index in a book?", "An index lists key terms alphabetically with page numbers so readers can locate topics quickly.", "Insects have six legs.", false),

            ("recall", "Note: BOX_1 = ruby; BOX_2 = topaz. What is inside BOX_1?", "BOX_1 contains ruby.", "BOX_1 contains topaz.", true),
            ("recall", "Note: BOX_1 = ruby; BOX_2 = topaz. What is inside BOX_2?", "BOX_2 contains topaz.", "BOX_2 contains ruby.", true),
            ("recall", "Record ID_ALPHA = 615 and ID_BETA = 309. What is ID_ALPHA?", "ID_ALPHA is 615.", "ID_ALPHA is 309.", true),
            ("recall", "Record ID_ALPHA = 615 and ID_BETA = 309. What is ID_BETA?", "ID_BETA is 309.", "ID_BETA is 615.", true),
            ("recall", "Room East is painted green; Room West is painted yellow. What color is Room East?", "Room East is green.", "Room West is green.", true),
            ("recall", "Room East is painted green; Room West is painted yellow. What color is Room West?", "Room West is yellow.", "Room West is blue.", true),
            ("recall", "If seven apples are shared by adding two more, how many apples are there?", "There are nine apples.", "There are three apples.", true),
            ("recall", "What is eleven minus four?", "Eleven minus four equals seven.", "Eleven minus four equals fifteen.", true),
            ("recall", "What is two times eight?", "Two times eight equals sixteen.", "Two times eight equals ten.", true),
            ("recall", "Sensor S1 reads 42; Sensor S2 reads 87. Report Sensor S2.", "Sensor S2 reads 87.", "Sensor S2 reads 42.", true),
            ("recall", "Tag T_NORTH = cedar; Tag T_SOUTH = maple. What is Tag T_NORTH?", "Tag T_NORTH is cedar.", "Tag T_NORTH is maple.", true),
            ("recall", "Tag T_NORTH = cedar; Tag T_SOUTH = maple. What is Tag T_SOUTH?", "Tag T_SOUTH is maple.", "Tag T_SOUTH is cedar.", true),
            ("recall", "What is fifteen divided by five?", "Fifteen divided by five equals three.", "Fifteen divided by five equals nine.", true)
        ]

        // 52 Independent Turkish Questions
        let trBase: [(String, String, String, String, Bool)] = [
            ("social", "Merhaba! Bugün birlikte nasıl çalışabiliriz?", "Merhaba! Sorunuzu veya konuyu paylaşırsanız adım adım birlikte inceleyebiliriz.", "Demir yüksek sıcaklıkta erir.", false),
            ("social", "İyi günler, sistem düzgün çalışıyor mu?", "İyi günler! Evet, tüm bileşenler kararlı biçimde çalışıyor.", "Satürn halkalı gezegendir.", false),
            ("social", "Soruma verdiğin yanıt için teşekkürler.", "Rica ederim! İstediğiniz zaman yeni bir soru sorabilirsiniz.", "Karenin dört dik açısı vardır.", false),
            ("social", "Yanıtını kısa ve öz tutabilir misin?", "Elbette, yanıtımı kısa ve doğrudan tutacağım.", "Tuz ılık suda çözünür.", false),
            ("social", "Günaydın, seninle sohbet etmek güzel.", "Günaydın! Benim için de size yardımcı olmak memnuniyet verici.", "Karbon bir elementtir.", false),
            ("social", "Sabrın için çok sağ ol.", "Rica ederim, her zaman yardıma hazırım.", "Okyanuslar geniştir.", false),
            ("social", "Yarın görüşmek üzere!", "Yarın görüşmek üzere! Verimli bir gün dilerim.", "Klorofil ışığı soğurur.", false),
            ("social", "Harici bir bulut servisi misin?", "Hayır, Apple Silicon üzerinde yerel olarak çalışan durumsal bir sinirsel modelim.", "Atina Yunanistan'dadır.", false),
            ("social", "Hem Türkçe hem İngilizce metinleri işleyebiliyor musun?", "Evet, hem Türkçe hem de İngilizceyi doğrudan UTF-8 baytları olarak işliyorum.", "Üçgen üç kenarlıdır.", false),
            ("social", "Hoş bulduk! Birkaç soru deneyelim mi?", "Memnuniyetle! Sorularınızı yazabilirsiniz.", "Buz sudan hafiftir.", false),
            ("social", "Selam, bellek kullanımın ne durumda?", "Selam! Bellek tüketimi güvenli sınırlar içinde ve dengelidir.", "Venüs yoğun atmosferlidir.", false),
            ("social", "Teşekkür ederim, hoşça kal!", "Rica ederim, hoşça kalın!", "Bakır iletken bir metaldir.", false),
            ("social", "Merhaba, hazırsan başlayalım.", "Merhaba! Sorunuzu dinliyorum, başlayabiliriz.", "Ses havada yayılır.", false),

            ("factual", "Kanada'nın başkenti hangi şehirdir?", "Kanada'nın başkenti Ottawa'dır.", "Kanada'nın başkenti Kahire'dir.", true),
            ("factual", "Mısır'ın başkenti hangi şehirdir?", "Mısır'ın başkenti Kahire'dir.", "Mısır'ın başkenti Lizbon'dur.", true),
            ("factual", "Yunanistan'ın başkenti hangi şehirdir?", "Yunanistan'ın başkenti Atina'dır.", "Yunanistan'ın başkenti Oslo'dur.", true),
            ("factual", "Belirgin halkalarıyla tanınan gezegen hangisidir?", "Belirgin halkalarıyla tanınan gezegen Satürn'dür.", "Halkalarıyla tanınan gezegen Merkür'dür.", true),
            ("factual", "İki saat toplam kaç dakikadır?", "İki saat 120 dakikadır.", "İki saat 45 dakikadır.", true),
            ("factual", "Böceklerin kaç bacağı vardır?", "Böceklerin altı bacağı vardır.", "Böceklerin on dört bacağı vardır.", true),
            ("factual", "Dünya atmosferinde en yüksek oranda bulunan gaz hangisidir?", "Atmosferde yaklaşık yüzde 78 oranıyla en çok azot gazı bulunur.", "Atmosferde en çok helyum bulunur.", false),
            ("factual", "Açık hava basıncını ölçen alete ne ad verilir?", "Açık hava basıncını ölçen alete barometre denir.", "Basıncı ölçen alete cetvel denir.", false),
            ("factual", "Karenin kaç eşit kenarı vardır?", "Karenin dört eşit kenarı vardır.", "Karenin yedi kenarı vardır.", true),
            ("factual", "Güney Kutbu'nda yer alan kıta hangisidir?", "Güney Kutbu'nda Antarktika kıtası yer alır.", "Güney Kutbu'nda Avrupa yer alır.", true),
            ("factual", "Altın elementinin kimyasal simgesi nedir?", "Altın elementinin kimyasal simgesi Au'dur.", "Altının simgesi Fe'dir.", true),
            ("factual", "Kalpten pompalanan kanı dokulara taşıyan damarlara ne denir?", "Kalpten çıkan kanı dokulara taşıyan damarlara atardamar denir.", "Kanı sinir lifleri taşır.", false),
            ("factual", "Bir yılda kaç ay vardır?", "Bir yılda on iki ay vardır.", "Bir yılda beş ay vardır.", true),

            ("explanation", "Soğuk bir bardağın dışında nemli havada neden su damlacıkları oluşur?", "Havadaki su buharı soğuk cam yüzeyle temas ettiğinde yoğuşarak sıvı damlacıklara dönüşür.", "Yunanistan'ın başkenti Atina'dır.", false),
            ("explanation", "Kışın evlerde ısı yalıtımı neden kullanılır?", "Isı yalıtımı durgun hava boşlukları oluşturarak ısının dış ortama iletimini yavaşlatır.", "Böceklerin altı bacağı vardır.", false),
            ("explanation", "Gün içinde gölge boyları neden değişir?", "Dünya döndükçe Güneş ışınlarının geliş açısı değişir; sabah ve akşam gölgeler uzar.", "Altının simgesi Au'dur.", false),
            ("explanation", "Temiz içme suyu insan sağlığı için neden hayati önem taşır?", "Temiz su bulaşıcı hastalıkları önler ve hücresel yaşamsal tepkimelerin sürmesini sağlar.", "Kanada'nın başkenti Ottawa'dır.", false),
            ("explanation", "Suyu kaynatmak mikropları nasıl etkiler?", "Yüksek sıcaklık mikroorganizmaların protein yapılarını bozarak bakteri ve virüsleri etkisiz hale getirir.", "Karenin dört kenarı vardır.", false),
            ("explanation", "Bisiklet sürerken neden kask takılır?", "Kask olası bir düşmede çarpma enerjisini dağıtarak başı ve beyni korur.", "Azot renksiz bir gazdır.", false),
            ("explanation", "Denizlerdeki gelgit olayı nasıl meydana gelir?", "Ay ve Güneş'in Dünya üzerindeki kütleçekim etkisi okyanus sularının yükselip alçalmasına yol açar.", "Mısır'ın başkenti Kahire'dir.", false),
            ("explanation", "Kışın buzlu yollara neden tuz serpilir?", "Tuz suyun donma noktasını sıfır derecenin altına düşürerek buzun erimesini kolaylaştırır.", "Atardamarlar kan taşır.", false),
            ("explanation", "Aşılar bağışıklık sistemini nasıl korur?", "Aşılar bağışıklık hücrelerine hedef antijeni tanıtarak gerçek enfeksiyona karşı hızlı savunma belleği oluşturur.", "İki saat 120 dakikadır.", false),
            ("explanation", "Çöllerde geceler neden hızla soğur?", "Kuru havada nem az olduğu için gündüz biriken ısı gece hızla uzaya yayılır.", "Antarktika soğuk kıtadır.", false),
            ("explanation", "Tahta suda yüzerken taş neden batar?", "Tahtanın yoğunluğu suyunkinden küçük olduğu için yüzer; taşın yoğunluğu ise sudan büyüktür.", "Barometre basıncı ölçer.", false),
            ("explanation", "Kitapların sonundaki dizin bölümü ne işe yarar?", "Dizin, kavramların geçtiği sayfa numaralarını alfabetik olarak listeleyerek aranan konuya hızlı erişim sağlar.", "Bir yılda on iki ay vardır.", false),
            ("explanation", "Rüzgâr nasıl oluşur?", "Yüksek basınç alanlarından alçak basınç alanlarına doğru gerçekleşen yatay hava hareketi rüzgârı oluşturur.", "Böcekler altı bacaklıdır.", false),

            ("recall", "Not: KUTU_1 = yakut; KUTU_2 = topaz. KUTU_1 içinde ne vardır?", "KUTU_1 içinde yakut vardır.", "KUTU_1 içinde topaz vardır.", true),
            ("recall", "Not: KUTU_1 = yakut; KUTU_2 = topaz. KUTU_2 içinde ne vardır?", "KUTU_2 içinde topaz vardır.", "KUTU_2 içinde yakut vardır.", true),
            ("recall", "KAYIT_ALFA = 615 ve KAYIT_BETA = 309 verildi. KAYIT_ALFA kaçtır?", "KAYIT_ALFA 615'tir.", "KAYIT_ALFA 309'dur.", true),
            ("recall", "KAYIT_ALFA = 615 ve KAYIT_BETA = 309 verildi. KAYIT_BETA kaçtır?", "KAYIT_BETA 309'dur.", "KAYIT_BETA 615'tir.", true),
            ("recall", "Doğu Odası yeşil, Batı Odası sarı renklidir. Doğu Odası ne renktir?", "Doğu Odası yeşildir.", "Doğu Odası sarıdır.", true),
            ("recall", "Doğu Odası yeşil, Batı Odası sarı renklidir. Batı Odası ne renktir?", "Batı Odası sarıdır.", "Batı Odası mavidir.", true),
            ("recall", "Yedi elmaya iki elma daha eklenirse kaç elma olur?", "Dokuz elma olur.", "Üç elma olur.", true),
            ("recall", "On birden dört çıkarsa kaç kalır?", "On birden dört çıkarsa yedi kalır.", "On beş kalır.", true),
            ("recall", "İki kere sekiz kaç eder?", "İki kere sekiz on altı eder.", "On eder.", true),
            ("recall", "Sensör S1 = 42; Sensör S2 = 87 ölçüyor. Sensör S2 kaçtır?", "Sensör S2 87 ölçüyor.", "Sensör S2 42 ölçüyor.", true),
            ("recall", "ETİKET_KUZEY = sedir; ETİKET_GÜNEY = çınar. ETİKET_KUZEY nedir?", "ETİKET_KUZEY sedirdir.", "ETİKET_KUZEY çınardır.", true),
            ("recall", "ETİKET_KUZEY = sedir; ETİKET_GÜNEY = çınar. ETİKET_GÜNEY nedir?", "ETİKET_GÜNEY çınardır.", "ETİKET_GÜNEY sedirdir.", true),
            ("recall", "On beş bölü beş kaç eder?", "On beş bölü beş üç eder.", "Dokuz eder.", true)
        ]

        for q in enBase {
            list.append(.init(lang: "en", category: q.0, question: q.1, referenceAnswer: q.2, distractors: [q.3, "Unknown parameter."], isDeterministicShortAnswer: q.4))
        }
        for q in trBase {
            list.append(.init(lang: "tr", category: q.0, question: q.1, referenceAnswer: q.2, distractors: [q.3, "Belirsiz parametre."], isDeterministicShortAnswer: q.4))
        }
        return list
    }

    public static func evaluateBenchmark(label: String, model: PFUnifiedArchitectureModeling) -> BilingualConversationalBenchmarkEntry {
        let qs = build104HeldOutQuestions()
        var sumEN: Float = 0, cntEN = 0
        var sumTR: Float = 0, cntTR = 0
        var rank1Hits = 0
        var sumIG: Float = 0
        var detHits = 0, detTot = 0
        var langConsistent = 0, eosHits = 0, wikiArtifactHits = 0
        var sumRep4: Float = 0

        func respNLL(_ q: String, _ a: String, _ lang: String) -> Float {
            let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(turns: [DialogueTurnPair(userText: q, assistantText: a)], language: lang)
            let (l, _) = model.lossOpaque(
                tokens: MLXArray(enc.tokens).reshaped([1, enc.tokens.count]),
                lossMask: MLXArray(enc.lossMask).reshaped([1, enc.lossMask.count]),
                initialState: nil,
                isDocumentStart: true
            )
            eval(l)
            return l.item(Float.self)
        }

        for item in qs {
            let corrNLL = respNLL(item.question, item.referenceAnswer, item.lang)
            let emptyNLL = respNLL("", item.referenceAnswer, item.lang)
            sumIG += (emptyNLL - corrNLL)

            if item.lang == "en" { sumEN += corrNLL; cntEN += 1 }
            else { sumTR += corrNLL; cntTR += 1 }

            var best = true
            for d in item.distractors {
                if respNLL(item.question, d, item.lang) <= corrNLL { best = false }
            }
            if best { rank1Hits += 1 }

            let gen = PFPhase27ForensicSuite.generateDialogueSample(
                model: model, prompt: item.question, lang: item.lang, initialState: nil,
                temp: 0.0, maxBytes: 144, seed: 42
            )
            if gen.hitEOS { eosHits += 1 }
            if gen.text.contains("===") || gen.text.contains("\\f") { wikiArtifactHits += 1 }
            let ld = PFLanguageConditioningEngine.analyzeOutputLanguage(text: gen.text, expectedLanguage: item.lang)
            if ld.isConsistent { langConsistent += 1 }
            sumRep4 += fourGramRepetitionPct(gen.text)

            if item.isDeterministicShortAnswer {
                detTot += 1
                let gLow = gen.text.lowercased()
                // Check key factual token presence / exact short match
                let refTokens = item.referenceAnswer.lowercased()
                    .trimmingCharacters(in: CharacterSet.punctuationCharacters)
                    .split(separator: " ")
                    .filter { $0.count >= 3 && !["the", "capital", "city", "contains", "reads", "içinde", "başkenti", "vardır", "equals"].contains(String($0)) }
                if let keyWord = refTokens.last, gLow.contains(keyWord) {
                    detHits += 1
                }
            }
        }

        // Multi-Turn Context-Dependent Rank-1 Evaluation (8 two-turn dialogues: 4 EN + 4 TR)
        let multiTurns: [(String, DialogueTurnPair, String, String, String)] = [
            ("en", DialogueTurnPair(userText: "My favorite tree is cedar.", assistantText: "Noted, your favorite tree is cedar."), "Which tree did I mention?", "You mentioned cedar.", "You mentioned bamboo."),
            ("en", DialogueTurnPair(userText: "Let X equal 14.", assistantText: "Okay, X is set to 14."), "Is X equal to 14 or 99?", "X is equal to 14.", "X is equal to 99."),
            ("en", DialogueTurnPair(userText: "We are visiting Lisbon next month.", assistantText: "Lisbon is a historic coastal capital."), "Which city are we visiting?", "You are visiting Lisbon.", "You are visiting Oslo."),
            ("en", DialogueTurnPair(userText: "The box contains bronze coins.", assistantText: "Understood, bronze coins are in the box."), "What metal are the coins made of?", "The coins are made of bronze.", "The coins are made of silver."),
            ("tr", DialogueTurnPair(userText: "En sevdiğim ağaç çınardır.", assistantText: "Anlaşıldı, en sevdiğiniz ağaç çınar."), "Az önce hangi ağacı söyledim?", "Çınar ağacını söylediniz.", "Meşe ağacını söylediniz."),
            ("tr", DialogueTurnPair(userText: "K sayısını 25 olarak belirleyelim.", assistantText: "Tamam, K sayısı 25 olarak kaydedildi."), "K sayısı 25 mi yoksa 80 mi?", "K sayısı 25'tir.", "K sayısı 80'dir."),
            ("tr", DialogueTurnPair(userText: "Yarın İzmir'e yolculuk yapacağız.", assistantText: "İyi yolculuklar dilerim."), "Yarın hangi şehre gideceğiz?", "İzmir'e gideceksiniz.", "Trabzon'a gideceksiniz."),
            ("tr", DialogueTurnPair(userText: "Çantada gümüş anahtar var.", assistantText: "Anladım, çantada gümüş anahtar bulunuyor."), "Anahtar hangi metalden yapılmıştır?", "Anahtar gümüşten yapılmıştır.", "Anahtar bakırdan yapılmıştır.")
        ]
        var mtHits = 0
        for mt in multiTurns {
            let corrEnc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [mt.1, DialogueTurnPair(userText: mt.2, assistantText: mt.3)], language: mt.0
            )
            let wrongEnc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [mt.1, DialogueTurnPair(userText: mt.2, assistantText: mt.4)], language: mt.0
            )
            // Mask out Turn 1 assistant loss so ONLY Turn 2's context-dependent answer is scored!
            func turn2OnlyMask(_ toks: [Int32], _ baseMask: [Float]) -> [Float] {
                var m = baseMask
                if let firstEOS = toks.firstIndex(of: 257) {
                    for k in 0...firstEOS { m[k] = 0.0 }
                }
                return m
            }
            let (lc, _) = model.lossOpaque(
                tokens: MLXArray(corrEnc.tokens).reshaped([1, corrEnc.tokens.count]),
                lossMask: MLXArray(turn2OnlyMask(corrEnc.tokens, corrEnc.lossMask)).reshaped([1, corrEnc.tokens.count]),
                initialState: nil, isDocumentStart: true
            )
            let (lw, _) = model.lossOpaque(
                tokens: MLXArray(wrongEnc.tokens).reshaped([1, wrongEnc.tokens.count]),
                lossMask: MLXArray(turn2OnlyMask(wrongEnc.tokens, wrongEnc.lossMask)).reshaped([1, wrongEnc.tokens.count]),
                initialState: nil, isDocumentStart: true
            )
            eval(lc, lw)
            if lc.item(Float.self) < lw.item(Float.self) { mtHits += 1 }
        }

        let nTot = Float(max(1, qs.count))
        return BilingualConversationalBenchmarkEntry(
            modelLabel: label,
            englishQuestionsCount: cntEN,
            turkishQuestionsCount: cntTR,
            meanEnglishResponseNLL: sumEN / Float(max(1, cntEN)),
            meanTurkishResponseNLL: sumTR / Float(max(1, cntTR)),
            overallResponseNLL: (sumEN + sumTR) / nTot,
            correctAnswerRank1Acc: Float(rank1Hits) / nTot,
            meanConditionalInfoGain: sumIG / nTot,
            deterministicFactualRecallExactAcc: detTot > 0 ? Float(detHits) / Float(detTot) : 0,
            languageConsistencyPct: 100.0 * Float(langConsistent) / nTot,
            eosTerminationRatePct: 100.0 * Float(eosHits) / nTot,
            mean4GramRepetitionPct: sumRep4 / nTot,
            wikiHeaderArtifactRatePct: 100.0 * Float(wikiArtifactHits) / nTot,
            multiTurnContextRank1Acc: Float(mtHits) / Float(multiTurns.count)
        )
    }

    /// Executes Section 18: Mandatory 16 prompts (`8` EN + `8` TR) across Greedy, T=0.5, T=0.7, T=0.9 with strict state reset!
    public static func runMandatoryRawGenerations(
        label: String,
        model: PFUnifiedArchitectureModeling
    ) -> (singleTurn: [MandatoryRawGenerationEntry], multiTurn: [MultiTurnRawGenerationEntry]) {
        let enPrompts = [
            "Hello, how are you?",
            "What is artificial intelligence?",
            "What is the capital of France?",
            "Why is water important?",
            "What is a computer?",
            "Explain how humans learn.",
            "What is two plus three?",
            "Tell me a short story."
        ]
        let trPrompts = [
            "Merhaba, nasılsın?",
            "Yapay zeka nedir?",
            "Türkiye'nin başkenti neresidir?",
            "Su insanlar için neden önemlidir?",
            "Bilgisayar nedir?",
            "İnsanlar nasıl öğrenir?",
            "İki artı üç kaç eder?",
            "Bana kısa bir hikaye anlat."
        ]

        var out: [MandatoryRawGenerationEntry] = []
        for (lang, list) in [("en", enPrompts), ("tr", trPrompts)] {
            for p in list {
                let g0 = PFPhase27ForensicSuite.generateDialogueSample(model: model, prompt: p, lang: lang, initialState: nil, temp: 0.0, topK: 40, topP: 0.90, maxBytes: 192, seed: 42)
                let g5 = PFPhase27ForensicSuite.generateDialogueSample(model: model, prompt: p, lang: lang, initialState: nil, temp: 0.5, topK: 40, topP: 0.90, maxBytes: 192, seed: 42)
                let g7 = PFPhase27ForensicSuite.generateDialogueSample(model: model, prompt: p, lang: lang, initialState: nil, temp: 0.7, topK: 40, topP: 0.90, maxBytes: 192, seed: 42)
                let g9 = PFPhase27ForensicSuite.generateDialogueSample(model: model, prompt: p, lang: lang, initialState: nil, temp: 0.9, topK: 40, topP: 0.90, maxBytes: 192, seed: 42)
                out.append(MandatoryRawGenerationEntry(
                    modelLabel: label,
                    language: lang,
                    prompt: p,
                    greedyOutput: g0.text,
                    temp05Output: g5.text,
                    temp07Output: g7.text,
                    temp09Output: g9.text,
                    greedyHitEOS: g0.hitEOS,
                    temp07HitEOS: g7.hitEOS
                ))
            }
        }

        // Genuine 2-turn stateful conversations
        var multiOut: [MultiTurnRawGenerationEntry] = []
        for (lang, p1, p2) in [
            ("en", "Hello, I want to study planets.", "Which planet is closest to the Sun?"),
            ("tr", "Merhaba, bugün su ve doğa hakkında konuşalım.", "Su insanlar için neden önemlidir?")
        ] {
            let t1 = PFPhase27ForensicSuite.generateDialogueSample(model: model, prompt: p1, lang: lang, initialState: nil, temp: 0.0, maxBytes: 144, seed: 42)
            let t2 = PFPhase27ForensicSuite.generateDialogueSample(model: model, prompt: p2, lang: lang, initialState: t1.endState, temp: 0.0, maxBytes: 144, seed: 42)
            multiOut.append(MultiTurnRawGenerationEntry(
                modelLabel: label, language: lang, turn1Prompt: p1, turn1GreedyResponse: t1.text,
                turn2FollowUpPrompt: p2, turn2GreedyResponse: t2.text
            ))
        }

        return (out, multiOut)
    }

    private static func fourGramRepetitionPct(_ s: String) -> Float {
        let bytes = Array(s.utf8)
        guard bytes.count >= 8 else { return 0 }
        var seen: Set<UInt32> = []
        var dups = 0, tot = 0
        for i in 0..<(bytes.count - 3) {
            let key = (UInt32(bytes[i]) << 24) | (UInt32(bytes[i + 1]) << 16) | (UInt32(bytes[i + 2]) << 8) | UInt32(bytes[i + 3])
            if !seen.insert(key).inserted { dups += 1 }
            tot += 1
        }
        return tot > 0 ? (100.0 * Float(dups) / Float(tot)) : 0
    }
}
