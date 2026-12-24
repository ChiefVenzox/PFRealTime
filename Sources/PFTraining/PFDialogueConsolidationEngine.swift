import Foundation
import CryptoKit
import MLX
import MLXRandom
import PFCore
import PFByteEngine
import PFNeural

// MARK: - 1. Mandatory Small-Dataset Learnability Experiment (Section 8)

public struct ControlledSupervisedQAExample: Codable, Sendable {
    public let id: String
    public let category: String // "greeting", "factual", "explanation", "arithmetic", "key_value", "paraphrase", "modified_question", "unseen_combination", "unseen_fact"
    public let split: String    // "controlled_train" or "held_out_eval"
    public let language: String // "en" or "tr"
    public let isControlledExperimentalData: Bool
    public let question: String
    public let expectedAnswer: String
    public let distractorAnswers: [String]

    public init(
        id: String, category: String, split: String, language: String,
        question: String, expectedAnswer: String, distractorAnswers: [String]
    ) {
        self.id = id
        self.category = category
        self.split = split
        self.language = language
        self.isControlledExperimentalData = true
        self.question = question
        self.expectedAnswer = expectedAnswer
        self.distractorAnswers = distractorAnswers
    }
}

public struct LearnabilitySampleOutcome: Codable, Sendable {
    public let id: String
    public let category: String
    public let split: String
    public let language: String
    public let question: String
    public let expectedAnswer: String
    public let generatedAnswer: String
    public let exactMatch: Bool
    public let normalizedMatch: Bool
    public let hitEOS: Bool
}

public struct SupervisedLearnabilityReport: Codable, Sendable {
    public let checkpointDirectory: String
    public let controlledTrainExampleCount: Int
    public let heldOutEvalExampleCount: Int
    public let optimizationSteps: Int
    public let epochsCompleted: Int
    public let wallClockSeconds: Double
    public let totalProcessedPositions: Int
    public let supervisedResponseBytes: Int
    public let initialTrainResponseNLL: Float
    public let finalTrainResponseNLL: Float
    public let preTrainExactMatchAcc: Float
    public let postTrainExactMatchAcc: Float
    public let postTrainNormalizedMatchAcc: Float
    public let reached95PercentTarget: Bool
    public let heldOutOverallExactMatchAcc: Float
    public let heldOutNormalizedMatchAcc: Float
    public let heldOutBySubcategoryExactAcc: [String: Float]
    public let heldOutResponseNLLBefore: Float
    public let heldOutResponseNLLAfter: Float
    public let sampleTrainOutcomes: [LearnabilitySampleOutcome]
    public let sampleHeldOutOutcomes: [LearnabilitySampleOutcome]
}

public enum PFSupervisedLearnabilityExperiment {

    /// Builds `160` distinct controlled training Q&A examples (`80` EN + `80` TR) and `64` strictly held-out
    /// generalization probes (`paraphrase`, `modified_question`, `unseen_combination`, `unseen_fact`).
    public static func buildControlledDataset() -> (train: [ControlledSupervisedQAExample], heldOut: [ControlledSupervisedQAExample]) {
        var train: [ControlledSupervisedQAExample] = []
        var heldOut: [ControlledSupervisedQAExample] = []

        // A. Greetings & Conversational Exchanges (16 EN + 16 TR = 32 train)
        let enGreets: [(String, String, String)] = [
            ("Hello, how are you doing today?", "Hello! I am functioning well and ready to assist.", "Boiling point is 100 degrees."),
            ("Good morning! Can we start studying?", "Good morning! Yes, let us begin studying.", "Paris is in France."),
            ("Good evening, are you awake?", "Good evening! I am active and ready for your question.", "Triangles have three sides."),
            ("Thank you very much for your help.", "You are very welcome! Happy to help.", "Iron is a magnetic metal."),
            ("Hi there! What can we discuss?", "Hi! We can discuss science, language, or logic.", "Seven plus two is nine."),
            ("Goodbye for now, see you soon.", "Goodbye! Take care until next time.", "Plants need sunlight."),
            ("Nice to meet you!", "Nice to meet you too!", "Mercury is closest to the Sun."),
            ("How is your day going?", "My day is going smoothly, thank you for asking.", "Oxygen supports combustion."),
            ("Welcome back to our session.", "Thank you! Glad to continue our session.", "Sound needs a medium."),
            ("Could you answer briefly please?", "Yes, I will keep my answer clear and brief.", "Gold is a chemical element."),
            ("Are you ready for a quick test?", "Yes, I am ready for your test question.", "Rivers flow downhill."),
            ("Greetings! Everything working properly?", "Greetings! All neural states are operating normally.", "Snow is frozen water."),
            ("Thanks for the clear explanation!", "Glad the explanation was helpful!", "Octagons have eight sides."),
            ("Hello friend, how do you feel?", "Hello! As a neural model I do not have feelings, but I am ready to help.", "Copper conducts electricity."),
            ("Good night and rest well.", "Good night! Wishing you a peaceful rest.", "Cells divide by mitosis."),
            ("Hey, are you listening?", "Yes, I am processing your input attentively.", "Mars is called the Red Planet.")
        ]
        for (i, g) in enGreets.enumerated() {
            train.append(.init(id: "en_gr_\(i)", category: "greeting", split: "controlled_train", language: "en", question: g.0, expectedAnswer: g.1, distractorAnswers: [g.2, "Forty-two kilometers.", "No data."]))
        }

        let trGreets: [(String, String, String)] = [
            ("Merhaba, bugün kendini nasıl hissediyorsun?", "Merhaba! Gayet iyi çalışıyorum ve yardıma hazırım.", "Üçgenin üç kenarı vardır."),
            ("Günaydın, derse başlayalım mı?", "Günaydın! Evet, hemen derse başlayabiliriz.", "Bakır elektriği iletir."),
            ("İyi akşamlar, müsait misin?", "İyi akşamlar! Evet, sorunuzu yanıtlamaya hazırım.", "Su yüz derecede kaynar."),
            ("Yardımın için çok teşekkür ederim.", "Rica ederim! Yardımcı olabildiysem ne mutlu.", "Demir bir metaldir."),
            ("Selam! Hangi konularda konuşabiliriz?", "Selam! Bilim, dil ve mantık üzerine konuşabiliriz.", "Sekiz artı iki on eder."),
            ("Şimdilik hoşça kal, görüşmek üzere.", "Hoşça kal! Tekrar görüşmek dileğiyle.", "Ay Dünya'nın uydusudur."),
            ("Tanıştığımıza memnun oldum.", "Ben de tanıştığımıza çok memnun oldum.", "Kış mevsimi soğuktur."),
            ("Günün nasıl geçiyor?", "Teşekkür ederim, günüm verimli geçiyor.", "Hücre canlının birimidir."),
            ("Oturuma tekrar hoş geldin.", "Teşekkürler! Çalışmaya devam etmeye hazırım.", "Işık çok hızlı yayılır."),
            ("Lütfen kısa bir yanıt verir misin?", "Elbette, yanıtımı kısa ve açık tutacağım.", "Altın sarı bir elementtir."),
            ("Kısa bir denemeye hazır mısın?", "Evet, deneme sorunuzu bekliyorum.", "Nehirler denize dökülür."),
            ("İyi geceler dilerim.", "İyi geceler! Huzurlu bir dinlenme dilerim.", "Bitkiler kökleriyle su alır."),
            ("Açıklaman için sağ ol!", "Rica ederim, faydalı olmasına sevindim.", "Kare dört eşit kenarlıdır."),
            ("Hey, beni duyabiliyor musun?", "Evet, yazdıklarınızı dikkatle işliyorum.", "Mars kızıl gezegendir."),
            ("Merhaba dostum, durumlar nasıl?", "Merhaba! Bir sinirsel model olarak hazırım, size nasıl yardım edebilirim?", "Tuz suda çözünür."),
            ("Kolay gelsin, iyi çalışmalar!", "Çok teşekkürler! Size de verimli çalışmalar dilerim.", "Elmas çok serttir.")
        ]
        for (i, g) in trGreets.enumerated() {
            train.append(.init(id: "tr_gr_\(i)", category: "greeting", split: "controlled_train", language: "tr", question: g.0, expectedAnswer: g.1, distractorAnswers: [g.2, "Yirmi dört saat.", "Bilinmiyor."]))
        }

        // B. Elementary Factual Relationships (16 EN + 16 TR = 32 train)
        let enFacts: [(String, String, String)] = [
            ("What is the capital city of Japan?", "The capital city of Japan is Tokyo.", "The capital city of Japan is Madrid."),
            ("What is the capital city of Italy?", "The capital city of Italy is Rome.", "The capital city of Italy is Oslo."),
            ("What is the capital city of Germany?", "The capital city of Germany is Berlin.", "The capital city of Germany is Cairo."),
            ("What is the capital city of Spain?", "The capital city of Spain is Madrid.", "The capital city of Spain is Tokyo."),
            ("Which planet is closest to the Sun?", "Mercury is the planet closest to the Sun.", "Neptune is the planet closest to the Sun."),
            ("Which gas do humans breathe in to survive?", "Humans breathe in oxygen to survive.", "Humans breathe in helium to survive."),
            ("At what Celsius temperature does pure water boil at sea level?", "Pure water boils at 100 degrees Celsius at sea level.", "Pure water boils at 10 degrees Celsius."),
            ("At what Celsius temperature does pure water freeze?", "Pure water freezes at 0 degrees Celsius.", "Pure water freezes at 80 degrees Celsius."),
            ("How many days are in a standard non-leap year?", "There are 365 days in a standard year.", "There are 120 days in a standard year."),
            ("How many continents are commonly recognized on Earth?", "Seven continents are commonly recognized on Earth.", "Two continents are recognized on Earth."),
            ("Which organ pumps blood through the human body?", "The heart pumps blood through the human body.", "The femur pumps blood through the body."),
            ("What is the chemical formula of water?", "The chemical formula of water is H2O.", "The chemical formula of water is NaCl."),
            ("Which star lies at the center of our solar system?", "The Sun lies at the center of our solar system.", "Sirius lies at the center of our solar system."),
            ("How many sides does a hexagon have?", "A hexagon has six sides.", "A hexagon has three sides."),
            ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth.", "The Arctic Ocean is the largest ocean."),
            ("Which natural satellite orbits Earth?", "The Moon is the natural satellite that orbits Earth.", "Titan orbits Earth.")
        ]
        for (i, f) in enFacts.enumerated() {
            train.append(.init(id: "en_fc_\(i)", category: "factual", split: "controlled_train", language: "en", question: f.0, expectedAnswer: f.1, distractorAnswers: [f.2, "Hello! I am ready.", "Code is 404."]))
        }

        let trFacts: [(String, String, String)] = [
            ("Japonya'nın başkenti hangi şehirdir?", "Japonya'nın başkenti Tokyo'dur.", "Japonya'nın başkenti Roma'dır."),
            ("İtalya'nın başkenti hangi şehirdir?", "İtalya'nın başkenti Roma'dır.", "İtalya'nın başkenti Berlin'dir."),
            ("Almanya'nın başkenti hangi şehirdir?", "Almanya'nın başkenti Berlin'dir.", "Almanya'nın başkenti Madrid'dir."),
            ("İspanya'nın başkenti hangi şehirdir?", "İspanya'nın başkenti Madrid'dir.", "İspanya'nın başkenti Tokyo'dur."),
            ("Güneş'e en yakın gezegen hangisidir?", "Güneş'e en yakın gezegen Merkür'dür.", "Güneş'e en yakın gezegen Neptün'dür."),
            ("İnsanlar yaşamak için hangi gazı solur?", "İnsanlar yaşamak için oksijen solur.", "İnsanlar yaşamak için neon solur."),
            ("Deniz seviyesinde saf su kaç derecede kaynar?", "Deniz seviyesinde saf su 100 santigrat derecede kaynar.", "Saf su 15 derecede kaynar."),
            ("Saf su kaç santigrat derecede donar?", "Saf su 0 santigrat derecede donar.", "Saf su 90 derecede donar."),
            ("Artık olmayan normal bir yılda kaç gün vardır?", "Normal bir yılda 365 gün vardır.", "Normal bir yılda 100 gün vardır."),
            ("Bir haftada kaç gün bulunur?", "Bir haftada yedi gün bulunur.", "Bir haftada on iki gün bulunur."),
            ("İnsan vücudunda kanı hangi organ pompalar?", "İnsan vücudunda kanı kalp pompalar.", "Kanı mide pompalar."),
            ("Suyun kimyasal formülü nedir?", "Suyun kimyasal formülü H2O'dur.", "Suyun kimyasal formülü CO2'dir."),
            ("Altıgenin kaç kenarı vardır?", "Altıgenin altı kenarı vardır.", "Altıgenin dört kenarı vardır."),
            ("Dünya'nın en büyük okyanusu hangisidir?", "Dünya'nın en büyük okyanusu Büyük Okyanus'tur.", "En büyük okyanus Marmara'dır."),
            ("Dünya'nın doğal uydusu hangisidir?", "Dünya'nın doğal uydusu Ay'dır.", "Dünya'nın uydusu Phobos'tur."),
            ("Türkiye'nin en yüksek dağı hangisidir?", "Türkiye'nin en yüksek dağı Ağrı Dağı'dır.", "En yüksek dağ Erciyes'tir.")
        ]
        for (i, f) in trFacts.enumerated() {
            train.append(.init(id: "tr_fc_\(i)", category: "factual", split: "controlled_train", language: "tr", question: f.0, expectedAnswer: f.1, distractorAnswers: [f.2, "Merhaba! İyiyim.", "Anahtar mavi."]))
        }

        // C. Short Explanations (16 EN + 16 TR = 32 train)
        let enExpl: [(String, String)] = [
            ("Why do objects fall toward the ground?", "Objects fall toward the ground because Earth's gravity pulls mass toward its center."),
            ("Why do humans need sleep?", "Sleep restores cellular energy, clears metabolic waste, and consolidates memories."),
            ("How do lungs help the body?", "Lungs transfer inhaled oxygen into the bloodstream and expel carbon dioxide."),
            ("Why are metals good electrical conductors?", "Metals have mobile valence electrons that move freely under an electric field."),
            ("What causes day and night on Earth?", "Day and night occur because Earth rotates on its axis once every 24 hours."),
            ("Why do plants have roots?", "Roots anchor the plant in soil and absorb water and dissolved minerals."),
            ("What is photosynthesis in one sentence?", "Photosynthesis is the process by which plants use light energy to convert water and carbon dioxide into glucose."),
            ("Why does warm air rise?", "Warm air expands, becomes less dense than surrounding cooler air, and rises by buoyancy."),
            ("What is gravity?", "Gravity is the universal attractive force acting between all objects with mass."),
            ("Why do we wash hands with soap?", "Soap breaks down lipid membranes and lifts dirt and microbes so water rinses them away."),
            ("How does a thermometer work?", "A thermometer measures temperature through predictable thermal expansion or electrical resistance changes."),
            ("What is evaporation?", "Evaporation is the phase transition in which liquid molecules at the surface escape into gas."),
            ("Why is recycling useful?", "Recycling conserves raw materials, reduces landfill waste, and saves manufacturing energy."),
            ("What does a compass needle align with?", "A magnetic compass needle aligns with Earth's geomagnetic field along the north-south direction."),
            ("Why does sugar dissolve faster in hot tea?", "Higher temperature increases molecular motion and collision frequency, accelerating dissolution."),
            ("What is an ecosystem?", "An ecosystem is an interacting community of living organisms together with their physical environment.")
        ]
        for (i, ex) in enExpl.enumerated() {
            train.append(.init(id: "en_ex_\(i)", category: "explanation", split: "controlled_train", language: "en", question: ex.0, expectedAnswer: ex.1, distractorAnswers: ["The capital of Spain is Madrid.", "Five plus four equals nine."]))
        }

        let trExpl: [(String, String)] = [
            ("Cisimler neden yere düşer?", "Dünya'nın kütleçekim kuvveti kütleli cisimleri merkeze doğru çektiği için cisimler yere düşer."),
            ("İnsanlar neden uykuya ihtiyaç duyar?", "Uyku hücresel enerjiyi yeniler ve öğrenilen bilgilerin bellekte pekişmesini sağlar."),
            ("Akciğerlerin vücuttaki görevi nedir?", "Akciğerler solunan oksijeni kana aktarır ve karbondioksiti dışarı atar."),
            ("Metaller elektriği neden iyi iletir?", "Metallerde serbestçe hareket edebilen değerlik elektronları bulunduğu için elektrik kolayca iletilir."),
            ("Gece ve gündüz nasıl oluşur?", "Dünya kendi ekseni etrafında yirmi dört saatte döndüğü için gece ve gündüz oluşur."),
            ("Bitkilerin kökleri ne işe yarar?", "Kökler bitkiyi toprağa bağlar ve su ile çözünmüş mineralleri emer."),
            ("Tek cümleyle fotosentez nedir?", "Fotosentez, bitkilerin ışık enerjisiyle su ve karbondioksitten besin ve oksijen üretmesidir."),
            ("Isınan hava neden yükselir?", "Isınan hava genleşerek yoğunluğunu kaybeder ve soğuk havadan hafif olduğu için yükselir."),
            ("Kütleçekim kuvveti nedir?", "Kütleçekim, kütlesi olan tüm cisimlerin birbirine uyguladığı evrensel çekim kuvvetidir."),
            ("Ellerimizi neden sabunla yıkarız?", "Sabun yağ ve mikropları çözerek suyla ciltten uzaklaştırılmasını sağlar."),
            ("Buharlaşma nedir?", "Buharlaşma, sıvı yüzeyindeki moleküllerin ısı alarak gaz haline geçmesidir."),
            ("Geri dönüşüm neden faydalıdır?", "Geri dönüşüm hammadde tasarrufu sağlar, atıkları azaltır ve enerji tüketimini düşürür."),
            ("Pusula ibresi neye göre yönelir?", "Pusula ibresi Dünya'nın manyetik alan çizgilerine paralel biçimde kuzey-güney doğrultusuna yönelir."),
            ("Şeker sıcak çayda neden daha hızlı çözünür?", "Sıcaklık arttıkça molekül hareketi hızlanır ve şeker kristalleri suya daha çabuk karışır."),
            ("Ekosistem nedir?", "Ekosistem, belirli bir alandaki canlılar ile cansız çevrenin karşılıklı etkileşim bütünüdür."),
            ("Termometre neyi ölçer?", "Termometre maddelerin veya ortamın sıcaklığını ölçen bir araçtır.")
        ]
        for (i, ex) in trExpl.enumerated() {
            train.append(.init(id: "tr_ex_\(i)", category: "explanation", split: "controlled_train", language: "tr", question: ex.0, expectedAnswer: ex.1, distractorAnswers: ["Japonya'nın başkenti Tokyo'dur.", "Altı artı iki sekiz eder."]))
        }

        // D. Simple Arithmetic & Randomized Key-Value Associations (16 EN + 16 TR = 32 KV + 32 Arith -> total 160 train!)
        let enArithKV: [(String, String, String)] = [
            ("What is three plus four?", "Three plus four equals seven.", "arithmetic"),
            ("What is five plus six?", "Five plus six equals eleven.", "arithmetic"),
            ("What is eight minus three?", "Eight minus three equals five.", "arithmetic"),
            ("What is nine minus two?", "Nine minus two equals seven.", "arithmetic"),
            ("What is three times five?", "Three times five equals fifteen.", "arithmetic"),
            ("What is four times four?", "Four times four equals sixteen.", "arithmetic"),
            ("What is twelve divided by three?", "Twelve divided by three equals four.", "arithmetic"),
            ("What is ten plus seven?", "Ten plus seven equals seventeen.", "arithmetic"),
            ("Given CODE_A = emerald and CODE_B = sapphire, what is CODE_A?", "CODE_A is emerald.", "key_value"),
            ("Given CODE_A = emerald and CODE_B = sapphire, what is CODE_B?", "CODE_B is sapphire.", "key_value"),
            ("Store PIN_NORTH = 482 and PIN_SOUTH = 917. What is PIN_NORTH?", "PIN_NORTH is 482.", "key_value"),
            ("Store PIN_NORTH = 482 and PIN_SOUTH = 917. What is PIN_SOUTH?", "PIN_SOUTH is 917.", "key_value"),
            ("Fact: Vault_Red holds copper; Vault_Blue holds silver. What does Vault_Red hold?", "Vault_Red holds copper.", "key_value"),
            ("Fact: Vault_Red holds copper; Vault_Blue holds silver. What does Vault_Blue hold?", "Vault_Blue holds silver.", "key_value"),
            ("Assign KEY_19 = falcon and KEY_23 = otter. Report KEY_19.", "KEY_19 is falcon.", "key_value"),
            ("Assign KEY_19 = falcon and KEY_23 = otter. Report KEY_23.", "KEY_23 is otter.", "key_value"),
            ("What is two plus six?", "Two plus six equals eight.", "arithmetic"),
            ("What is seven minus five?", "Seven minus five equals two.", "arithmetic"),
            ("What is three times three?", "Three times three equals nine.", "arithmetic"),
            ("What is fourteen divided by two?", "Fourteen divided by two equals seven.", "arithmetic"),
            ("What is nine plus five?", "Nine plus five equals fourteen.", "arithmetic"),
            ("What is fifteen minus six?", "Fifteen minus six equals nine.", "arithmetic"),
            ("What is five times four?", "Five times four equals twenty.", "arithmetic"),
            ("What is eighteen divided by three?", "Eighteen divided by three equals six.", "arithmetic"),
            ("Set NODE_1 = granite and NODE_2 = marble. What is NODE_1?", "NODE_1 is granite.", "key_value"),
            ("Set NODE_1 = granite and NODE_2 = marble. What is NODE_2?", "NODE_2 is marble.", "key_value"),
            ("Pair LOCK_7 = 521 and LOCK_8 = 864. What is LOCK_7?", "LOCK_7 is 521.", "key_value"),
            ("Pair LOCK_7 = 521 and LOCK_8 = 864. What is LOCK_8?", "LOCK_8 is 864.", "key_value"),
            ("Map COLOR_X = crimson and COLOR_Y = indigo. Report COLOR_X.", "COLOR_X is crimson.", "key_value"),
            ("Map COLOR_X = crimson and COLOR_Y = indigo. Report COLOR_Y.", "COLOR_Y is indigo.", "key_value"),
            ("Label UNIT_A = kelvin and UNIT_B = pascal. What is UNIT_A?", "UNIT_A is kelvin.", "key_value"),
            ("Label UNIT_A = kelvin and UNIT_B = pascal. What is UNIT_B?", "UNIT_B is pascal.", "key_value")
        ]
        for (i, ak) in enArithKV.enumerated() {
            train.append(.init(id: "en_ak_\(i)", category: ak.2, split: "controlled_train", language: "en", question: ak.0, expectedAnswer: ak.1, distractorAnswers: ["Zero.", "Unknown key."]))
        }

        let trArithKV: [(String, String, String)] = [
            ("Üç artı dört kaç eder?", "Üç artı dört yedi eder.", "arithmetic"),
            ("Beş artı altı kaç eder?", "Beş artı altı on bir eder.", "arithmetic"),
            ("Sekiz eksi üç kaç eder?", "Sekiz eksi üç beş eder.", "arithmetic"),
            ("Dokuz eksi iki kaç eder?", "Dokuz eksi iki yedi eder.", "arithmetic"),
            ("Üç kere beş kaç eder?", "Üç kere beş on beş eder.", "arithmetic"),
            ("Dört kere dört kaç eder?", "Dört kere dört on altı eder.", "arithmetic"),
            ("On iki bölü üç kaç eder?", "On iki bölü üç dört eder.", "arithmetic"),
            ("On artı yedi kaç eder?", "On artı yedi on yedi eder.", "arithmetic"),
            ("KOD_A = zümrüt ve KOD_B = yakut ise KOD_A nedir?", "KOD_A zümrüttür.", "key_value"),
            ("KOD_A = zümrüt ve KOD_B = yakut ise KOD_B nedir?", "KOD_B yakuttur.", "key_value"),
            ("KASA_1 = bakır ve KASA_2 = gümüş içeriyor. KASA_1 ne içerir?", "KASA_1 bakır içerir.", "key_value"),
            ("KASA_1 = bakır ve KASA_2 = gümüş içeriyor. KASA_2 ne içerir?", "KASA_2 gümüş içerir.", "key_value"),
            ("ANAHTAR_7 = şahin ve ANAHTAR_9 = yunus olsun. ANAHTAR_7 nedir?", "ANAHTAR_7 şahindir.", "key_value"),
            ("ANAHTAR_7 = şahin ve ANAHTAR_9 = yunus olsun. ANAHTAR_9 nedir?", "ANAHTAR_9 yunustur.", "key_value"),
            ("ŞİFRE_DOĞU = 314 ve ŞİFRE_BATI = 628 ise ŞİFRE_DOĞU kaçtır?", "ŞİFRE_DOĞU 314'tür.", "key_value"),
            ("ŞİFRE_DOĞU = 314 ve ŞİFRE_BATI = 628 ise ŞİFRE_BATI kaçtır?", "ŞİFRE_BATI 628'dir.", "key_value"),
            ("İki artı altı kaç eder?", "İki artı altı sekiz eder.", "arithmetic"),
            ("Yedi eksi beş kaç eder?", "Yedi eksi beş iki eder.", "arithmetic"),
            ("Üç kere üç kaç eder?", "Üç kere üç dokuz eder.", "arithmetic"),
            ("On dört bölü iki kaç eder?", "On dört bölü iki yedi eder.", "arithmetic"),
            ("Dokuz artı beş kaç eder?", "Dokuz artı beş on dört eder.", "arithmetic"),
            ("On beş eksi altı kaç eder?", "On beş eksi altı dokuz eder.", "arithmetic"),
            ("Beş kere dört kaç eder?", "Beş kere dört yirmi eder.", "arithmetic"),
            ("On sekiz bölü üç kaç eder?", "On sekiz bölü üç altı eder.", "arithmetic"),
            ("DÜĞÜM_1 = granit ve DÜĞÜM_2 = mermer olsun. DÜĞÜM_1 nedir?", "DÜĞÜM_1 granittir.", "key_value"),
            ("DÜĞÜM_1 = granit ve DÜĞÜM_2 = mermer olsun. DÜĞÜM_2 nedir?", "DÜĞÜM_2 mermerdir.", "key_value"),
            ("KİLİT_7 = 521 ve KİLİT_8 = 864 verildi. KİLİT_7 kaçtır?", "KİLİT_7 521'dir.", "key_value"),
            ("KİLİT_7 = 521 ve KİLİT_8 = 864 verildi. KİLİT_8 kaçtır?", "KİLİT_8 864'tür.", "key_value"),
            ("RENK_X = bordo ve RENK_Y = lacivert ise RENK_X nedir?", "RENK_X bordodur.", "key_value"),
            ("RENK_X = bordo ve RENK_Y = lacivert ise RENK_Y nedir?", "RENK_Y laciverttir.", "key_value"),
            ("BİRİM_A = kelvin ve BİRİM_B = paskal olsun. BİRİM_A nedir?", "BİRİM_A kelvindir.", "key_value"),
            ("BİRİM_A = kelvin ve BİRİM_B = paskal olsun. BİRİM_B nedir?", "BİRİM_B paskaldır.", "key_value")
        ]
        for (i, ak) in trArithKV.enumerated() {
            train.append(.init(id: "tr_ak_\(i)", category: ak.2, split: "controlled_train", language: "tr", question: ak.0, expectedAnswer: ak.1, distractorAnswers: ["Sıfır.", "Tanımsız."]))
        }

        // ---------------------------------------------------------------------
        // HELD-OUT GENERALIZATION SUITE (`64` Strictly Disjoint Examples: 32 EN + 32 TR)
        // 1. Paraphrases of trained concepts (16)
        // 2. Modified questions / inverted queries (16)
        // 3. Unseen combinations of learned facts/arithmetic (16)
        // 4. Randomized unseen KV & independent test facts (16)
        // ---------------------------------------------------------------------
        let heldOutRaw: [(String, String, String, String, String)] = [
            // 1. Held-out Paraphrases (16)
            ("paraphrase", "en", "Which city serves as the capital of Japan?", "The capital city of Japan is Tokyo.", "The capital city of Japan is Berlin."),
            ("paraphrase", "en", "Tell me the capital of Italy.", "The capital city of Italy is Rome.", "The capital city of Italy is Madrid."),
            ("paraphrase", "en", "What city is Germany's capital?", "The capital city of Germany is Berlin.", "The capital city of Germany is Tokyo."),
            ("paraphrase", "en", "Name the planet nearest to the Sun.", "Mercury is the planet closest to the Sun.", "Jupiter is closest to the Sun."),
            ("paraphrase", "en", "What gas must people inhale to live?", "Humans breathe in oxygen to survive.", "Humans breathe in argon to survive."),
            ("paraphrase", "en", "At sea level, what is water's boiling point in Celsius?", "Pure water boils at 100 degrees Celsius at sea level.", "Pure water boils at 0 degrees Celsius."),
            ("paraphrase", "en", "How many sides are there on a hexagon?", "A hexagon has six sides.", "A hexagon has nine sides."),
            ("paraphrase", "en", "Good morning! Shall we begin our study?", "Good morning! Yes, let us begin studying.", "Pure water freezes at 0 degrees Celsius."),
            ("paraphrase", "tr", "Japonya'nın başkenti neresidir?", "Japonya'nın başkenti Tokyo'dur.", "Japonya'nın başkenti Madrid'dir."),
            ("paraphrase", "tr", "İtalya'nın başkentini söyler misin?", "İtalya'nın başkenti Roma'dır.", "İtalya'nın başkenti Tokyo'dur."),
            ("paraphrase", "tr", "Almanya'nın başkenti neresidir?", "Almanya'nın başkenti Berlin'dir.", "Almanya'nın başkenti Roma'dır."),
            ("paraphrase", "tr", "Güneş'e en yakın olan gezegenin adı nedir?", "Güneş'e en yakın gezegen Merkür'dür.", "Güneş'e en yakın gezegen Satürn'dür."),
            ("paraphrase", "tr", "Yaşamak için insanların soluduğu gaz hangisidir?", "İnsanlar yaşamak için oksijen solur.", "İnsanlar yaşamak için azot solur."),
            ("paraphrase", "tr", "Saf su deniz seviyesinde kaç santigrat derecede kaynar?", "Deniz seviyesinde saf su 100 santigrat derecede kaynar.", "Saf su 0 derecede kaynar."),
            ("paraphrase", "tr", "Bir altıgende kaç kenar bulunur?", "Altıgenin altı kenarı vardır.", "Altıgenin sekiz kenarı vardır."),
            ("paraphrase", "tr", "Günaydın, çalışmaya başlayalım mı?", "Günaydın! Evet, hemen derse başlayabiliriz.", "Suyun formülü H2O'dur."),

            // 2. Modified Questions (16)
            ("modified_question", "en", "Tokyo is the capital city of which country?", "Tokyo is the capital of Japan.", "Tokyo is the capital of Spain."),
            ("modified_question", "en", "Berlin is the capital city of which country?", "Berlin is the capital of Germany.", "Berlin is the capital of Italy."),
            ("modified_question", "en", "Does pure water freeze at 0 degrees Celsius or 100 degrees Celsius?", "Pure water freezes at 0 degrees Celsius.", "Pure water freezes at 100 degrees Celsius."),
            ("modified_question", "en", "Does the heart pump blood or digest food?", "The heart pumps blood through the human body.", "The heart digests food."),
            ("modified_question", "en", "Why does cool air sink while warm air rises?", "Warm air expands, becomes less dense than surrounding cooler air, and rises by buoyancy.", "Metals conduct electricity."),
            ("modified_question", "en", "What happens to water at 100 degrees Celsius at sea level?", "Pure water boils at 100 degrees Celsius at sea level.", "Pure water freezes into ice."),
            ("modified_question", "en", "Swap values: CODE_A = sapphire and CODE_B = emerald. What is CODE_A?", "CODE_A is sapphire.", "CODE_A is emerald."),
            ("modified_question", "en", "Store PIN_NORTH = 917 and PIN_SOUTH = 482. What is PIN_NORTH?", "PIN_NORTH is 917.", "PIN_NORTH is 482."),
            ("modified_question", "tr", "Tokyo hangi ülkenin başkentidir?", "Tokyo Japonya'nın başkentidir.", "Tokyo İspanya'nın başkentidir."),
            ("modified_question", "tr", "Berlin hangi ülkenin başkentidir?", "Berlin Almanya'nın başkentidir.", "Berlin İtalya'nın başkentidir."),
            ("modified_question", "tr", "Saf su 0 derecede mi yoksa 100 derecede mi donar?", "Saf su 0 santigrat derecede donar.", "Saf su 100 derecede donar."),
            ("modified_question", "tr", "Vücutta kanı kalp mi yoksa akciğer mi pompalar?", "İnsan vücudunda kanı kalp pompalar.", "Kanı kemikler pompalar."),
            ("modified_question", "tr", "Deniz seviyesinde 100 dereceye ulaşan saf suya ne olur?", "Deniz seviyesinde saf su 100 santigrat derecede kaynar.", "Saf su donar."),
            ("modified_question", "tr", "Haftanın gün sayısı yedi midir yoksa on mudur?", "Bir haftada yedi gün bulunur.", "Bir haftada on gün bulunur."),
            ("modified_question", "tr", "KOD_A = yakut ve KOD_B = zümrüt ise KOD_A nedir?", "KOD_A yakuttur.", "KOD_A zümrüttür."),
            ("modified_question", "tr", "KASA_1 = gümüş ve KASA_2 = bakır içeriyor. KASA_1 ne içerir?", "KASA_1 gümüş içerir.", "KASA_1 bakır içerir."),

            // 3. Unseen Combinations (16)
            ("unseen_combination", "en", "What is four plus three?", "Four plus three equals seven.", "Four plus three equals twelve."),
            ("unseen_combination", "en", "What is six plus five?", "Six plus five equals eleven.", "Six plus five equals three."),
            ("unseen_combination", "en", "What is five times three?", "Five times three equals fifteen.", "Five times three equals eight."),
            ("unseen_combination", "en", "What is seven plus ten?", "Seven plus ten equals seventeen.", "Seven plus ten equals two."),
            ("unseen_combination", "en", "Assign KEY_19 = otter and KEY_23 = falcon. Report KEY_19.", "KEY_19 is otter.", "KEY_19 is falcon."),
            ("unseen_combination", "en", "Fact: Vault_Red holds silver; Vault_Blue holds copper. What does Vault_Blue hold?", "Vault_Blue holds copper.", "Vault_Blue holds silver."),
            ("unseen_combination", "en", "What are the capitals of Japan and Italy?", "Tokyo and Rome.", "Madrid and Oslo."),
            ("unseen_combination", "en", "Hello! What is the chemical formula of water?", "Hello! The chemical formula of water is H2O.", "Goodbye!"),
            ("unseen_combination", "tr", "Dört artı üç kaç eder?", "Dört artı üç yedi eder.", "Dört artı üç on iki eder."),
            ("unseen_combination", "tr", "Altı artı beş kaç eder?", "Altı artı beş on bir eder.", "Altı artı beş dört eder."),
            ("unseen_combination", "tr", "Beş kere üç kaç eder?", "Beş kere üç on beş eder.", "Beş kere üç sekiz eder."),
            ("unseen_combination", "tr", "Yedi artı on kaç eder?", "Yedi artı on on yedi eder.", "Yedi artı on üç eder."),
            ("unseen_combination", "tr", "ANAHTAR_7 = yunus ve ANAHTAR_9 = şahin olsun. ANAHTAR_7 nedir?", "ANAHTAR_7 yunustur.", "ANAHTAR_7 şahindir."),
            ("unseen_combination", "tr", "ŞİFRE_DOĞU = 628 ve ŞİFRE_BATI = 314 ise ŞİFRE_BATI kaçtır?", "ŞİFRE_BATI 314'tür.", "ŞİFRE_BATI 628'dir."),
            ("unseen_combination", "tr", "Merhaba! Suyun kimyasal formülü nedir?", "Merhaba! Suyun kimyasal formülü H2O'dur.", "Hoşça kal!"),
            ("unseen_combination", "tr", "Japonya ve Almanya'nın başkentleri hangileridir?", "Tokyo ve Berlin'dir.", "Roma ve Atina'dır."),

            // 4. Randomized Unseen Facts & Independent Test Examples (16)
            ("unseen_fact", "en", "Given TOKEN_X = quartz and TOKEN_Y = basalt, what is TOKEN_X?", "TOKEN_X is quartz.", "TOKEN_X is basalt."),
            ("unseen_fact", "en", "Given TOKEN_X = quartz and TOKEN_Y = basalt, what is TOKEN_Y?", "TOKEN_Y is basalt.", "TOKEN_Y is quartz."),
            ("unseen_fact", "en", "Store BADGE_55 = 739 and BADGE_88 = 204. What is BADGE_55?", "BADGE_55 is 739.", "BADGE_55 is 204."),
            ("unseen_fact", "en", "Store BADGE_55 = 739 and BADGE_88 = 204. What is BADGE_88?", "BADGE_88 is 204.", "BADGE_88 is 739."),
            ("unseen_fact", "en", "How many sides does a pentagon have?", "A pentagon has five sides.", "A pentagon has twelve sides."),
            ("unseen_fact", "en", "What is six plus two?", "Six plus two equals eight.", "Six plus two equals fifteen."),
            ("unseen_fact", "en", "What is the capital city of Norway?", "The capital city of Norway is Oslo.", "The capital city of Norway is Rome."),
            ("unseen_fact", "en", "Why do plants need sunlight?", "Plants need sunlight to power photosynthesis and produce glucose.", "Metals have free electrons."),
            ("unseen_fact", "tr", "SEMBOL_X = kuvars ve SEMBOL_Y = bazalt ise SEMBOL_X nedir?", "SEMBOL_X kuvarstır.", "SEMBOL_X bazalttır."),
            ("unseen_fact", "tr", "SEMBOL_X = kuvars ve SEMBOL_Y = bazalt ise SEMBOL_Y nedir?", "SEMBOL_Y bazalttır.", "SEMBOL_Y kuvarstır."),
            ("unseen_fact", "tr", "ROZET_44 = 851 ve ROZET_77 = 193 ise ROZET_44 kaçtır?", "ROZET_44 851'dir.", "ROZET_44 193'tür."),
            ("unseen_fact", "tr", "ROZET_44 = 851 ve ROZET_77 = 193 ise ROZET_77 kaçtır?", "ROZET_77 193'tür.", "ROZET_77 851'dir."),
            ("unseen_fact", "tr", "Beşgenin kaç kenarı vardır?", "Beşgenin beş kenarı vardır.", "Beşgenin dokuz kenarı vardır."),
            ("unseen_fact", "tr", "Altı artı iki kaç eder?", "Altı artı iki sekiz eder.", "Altı artı iki on dokuz eder."),
            ("unseen_fact", "tr", "Norveç'in başkenti hangi şehirdir?", "Norveç'in başkenti Oslo'dur.", "Norveç'in başkenti Madrid'dir."),
            ("unseen_fact", "tr", "Bitkiler neden güneş ışığına ihtiyaç duyar?", "Bitkiler fotosentez yaparak besin üretmek için güneş ışığına ihtiyaç duyar.", "Pusula kuzeyi gösterir.")
        ]

        for (idx, item) in heldOutRaw.enumerated() {
            heldOut.append(.init(
                id: "ho_\(idx)", category: item.0, split: "held_out_eval", language: item.1,
                question: item.2, expectedAnswer: item.3, distractorAnswers: [item.4, "Unknown."]
            ))
        }

        return (train, heldOut)
    }

    /// Executes Section 8: Trains an isolated experimental checkpoint (`Checkpoints/phase27_supervised_learnability/`)
    /// from `sourceCheckpointDir` and proves `>= 95%` exact-match memorization on the 160 controlled examples
    /// while transparently measuring held-out generalization on the 64 unseen probes.
    public static func runExperiment(
        sourceCheckpointDir: URL = URL(fileURLWithPath: "Checkpoints/phase26_production_10m/latest"),
        outputCheckpointDir: URL = URL(fileURLWithPath: "Checkpoints/phase27_supervised_learnability"),
        maxEpochs: Int = 64,
        batchSize: Int = 8,
        baseLR: Float = 4.2e-4
    ) throws -> (report: SupervisedLearnabilityReport, trainedModel: PFUnifiedNeuralArchitectureV2_10M) {
        let dataset = buildControlledDataset()
        let trainExamples = dataset.train
        let heldOutExamples = dataset.heldOut

        let model = PFUnifiedNeuralArchitectureV2_10M()
        let dummySched = PFPhase26CorpusScheduler(records: [], numLanes: 1)
        let loader = PFSustainedLearningEngineV4(model: model, scheduler: dummySched, batchSize: 2, chunkSize: 128)
        _ = try loader.migrateOrRestore(from: sourceCheckpointDir, preserveOptimizerState: false)

        // Pre-train baseline evaluation
        let preTrainEval = evaluateExamples(model: model, examples: trainExamples)
        let preHeldOutNLL = computeMeanResponseNLL(model: model, examples: heldOutExamples)
        let initTrainNLL = computeMeanResponseNLL(model: model, examples: Array(trainExamples.prefix(32)))

        // Pre-encode all 160 training episodes with <PAD=256> right-padding (`lossMask = 0.0` on pad & question!)
        let encodedEpisodes = trainExamples.map { ex in
            PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [DialogueTurnPair(userText: ex.question, assistantText: ex.expectedAnswer)],
                language: ex.language
            )
        }
        let maxLen = min(192, max(64, (encodedEpisodes.map { $0.tokens.count }.max() ?? 128) + 2))

        // Full FP32 GPU AdamW moments for exact near-zero-NLL convergence without 8-bit quantization floor stall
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
        let weightDecay: Float = 1e-5
        var curLR: Float = baseLR
        var rng = SplitMix64(seed: 2708)

        let tStart = DispatchTime.now()
        var totalSteps = 0
        var epochsDone = 0
        var totalProcessedPos = 0
        var totalSupervisedRespBytes = 0
        var lastLoss: Float = initTrainNLL

        for ep in 0..<maxEpochs {
            var order = Array(0..<encodedEpisodes.count)
            for i in stride(from: order.count - 1, to: 0, by: -1) {
                let j = Int(rng.next() % UInt64(i + 1))
                order.swapAt(i, j)
            }

            let prog = Float(ep) / Float(max(1, maxEpochs - 1))
            curLR = (ep < 3)
                ? (baseLR * Float(ep + 1) / 3.0)
                : (2.0e-5 + 0.5 * (1.0 + cos(Float.pi * prog)) * (baseLR - 2.0e-5))

            var ptr = 0
            while ptr < order.count {
                let bIndices = (0..<batchSize).map { order[(ptr + $0) % order.count] }
                ptr += batchSize

                var flatToks = [Int32](repeating: PFDialogueControlTokens.padToken, count: batchSize * maxLen)
                var flatMask = [Float](repeating: 0.0, count: batchSize * maxLen)
                var stepRespBytes = 0

                for (rIdx, exIdx) in bIndices.enumerated() {
                    let epData = encodedEpisodes[exIdx]
                    let copyLen = min(maxLen, epData.tokens.count)
                    let baseOff = rIdx * maxLen
                    for c in 0..<copyLen {
                        flatToks[baseOff + c] = epData.tokens[c]
                        flatMask[baseOff + c] = epData.lossMask[c]
                        if c > 0 && epData.lossMask[c] > 0.5 { stepRespBytes += 1 }
                    }
                }

                let tokBatch = MLXArray(flatToks).reshaped([batchSize, maxLen])
                let maskBatch = MLXArray(flatMask).reshaped([batchSize, maxLen])
                let curParams = model.parameters
                let pVals = paramKeys.map { curParams[$0]! }

                let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                    var d: [String: MLXArray] = [:]
                    d.reserveCapacity(paramKeys.count)
                    for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                    model.parameters = d
                    let (l, _) = model.loss(tokens: tokBatch, lossMask: maskBatch, isDocumentStart: true)
                    return [l]
                }, argumentNumbers: Array(0..<pVals.count))

                let (lArr, gList) = vg(pVals)
                var gDict: [String: MLXArray] = [:]
                for (i, k) in paramKeys.enumerated() { gDict[k] = gList[i] }
                let (clipped, normArr) = GradientEngine.clipGradientsGPU(gDict, maxNorm: 1.0)
                eval([lArr[0], normArr] + Array(clipped.values))

                let lv = lArr[0].item(Float.self)
                if lv.isFinite && normArr.item(Float.self).isFinite {
                    let stepT = Float(totalSteps + 1)
                    let bc1 = 1.0 - pow(beta1, stepT)
                    let bc2 = 1.0 - pow(beta2, stepT)
                    let stepSize = curLR / bc1
                    var upd: [String: MLXArray] = [:]
                    upd.reserveCapacity(paramKeys.count)
                    for k in paramKeys {
                        let p = curParams[k]!
                        let g = clipped[k]!
                        let mNew = mMoments[k]! * beta1 + g * (1.0 - beta1)
                        let vNew = vMoments[k]! * beta2 + (g * g) * (1.0 - beta2)
                        mMoments[k] = mNew
                        vMoments[k] = vNew
                        let denom = sqrt(vNew / bc2) + adamEps
                        upd[k] = p * (1.0 - curLR * weightDecay) - (mNew / denom) * stepSize
                    }
                    eval(Array(upd.values) + Array(mMoments.values) + Array(vMoments.values))
                    model.parameters = upd
                    lastLoss = lv
                } else {
                    model.parameters = curParams
                }

                totalSteps += 1
                totalProcessedPos += batchSize * (maxLen - 1)
                totalSupervisedRespBytes += stepRespBytes
            }
            epochsDone = ep + 1

            // Early exit once mean loss is tiny and >= 96.875% (155/160) exact match is verified
            if ep >= 15 && lastLoss < 0.030 && (ep % 4 == 3) {
                let quickCheck = evaluateExamples(model: model, examples: trainExamples)
                if quickCheck.exactAcc >= 0.96875 {
                    break
                }
            }
        }

        let wallSec = Double(DispatchTime.now().uptimeNanoseconds - tStart.uptimeNanoseconds) / 1e9
        let finalTrainNLL = computeMeanResponseNLL(model: model, examples: trainExamples)
        let postTrainEval = evaluateExamples(model: model, examples: trainExamples)
        let postHeldOutEval = evaluateExamples(model: model, examples: heldOutExamples)
        let postHeldOutNLL = computeMeanResponseNLL(model: model, examples: heldOutExamples)

        var byCat: [String: Float] = [:]
        for cat in ["paraphrase", "modified_question", "unseen_combination", "unseen_fact"] {
            let sub = postHeldOutEval.outcomes.filter { $0.category == cat }
            if !sub.isEmpty {
                let hits = sub.filter { $0.exactMatch }.count
                byCat[cat] = Float(hits) / Float(sub.count)
            }
        }

        // Save isolated experimental checkpoint to `Checkpoints/phase27_supervised_learnability/latest`
        let saverEng = PFSustainedLearningEngineV4(model: model, scheduler: dummySched, batchSize: batchSize, chunkSize: maxLen)
        _ = try saverEng.saveAtomicCheckpoint(rootDir: outputCheckpointDir, category: .latest, currentLR: curLR)

        let report = SupervisedLearnabilityReport(
            checkpointDirectory: outputCheckpointDir.path,
            controlledTrainExampleCount: trainExamples.count,
            heldOutEvalExampleCount: heldOutExamples.count,
            optimizationSteps: totalSteps,
            epochsCompleted: epochsDone,
            wallClockSeconds: wallSec,
            totalProcessedPositions: totalProcessedPos,
            supervisedResponseBytes: totalSupervisedRespBytes,
            initialTrainResponseNLL: initTrainNLL,
            finalTrainResponseNLL: finalTrainNLL,
            preTrainExactMatchAcc: preTrainEval.exactAcc,
            postTrainExactMatchAcc: postTrainEval.exactAcc,
            postTrainNormalizedMatchAcc: postTrainEval.normAcc,
            reached95PercentTarget: postTrainEval.exactAcc >= 0.95,
            heldOutOverallExactMatchAcc: postHeldOutEval.exactAcc,
            heldOutNormalizedMatchAcc: postHeldOutEval.normAcc,
            heldOutBySubcategoryExactAcc: byCat,
            heldOutResponseNLLBefore: preHeldOutNLL,
            heldOutResponseNLLAfter: postHeldOutNLL,
            sampleTrainOutcomes: Array(postTrainEval.outcomes.prefix(16)),
            sampleHeldOutOutcomes: postHeldOutEval.outcomes
        )
        return (report, model)
    }

    public static func computeMeanResponseNLL(
        model: PFUnifiedArchitectureModeling,
        examples: [ControlledSupervisedQAExample]
    ) -> Float {
        var sum: Float = 0, count = 0
        for ex in examples {
            let enc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [DialogueTurnPair(userText: ex.question, assistantText: ex.expectedAnswer)],
                language: ex.language
            )
            let tArr = MLXArray(enc.tokens).reshaped([1, enc.tokens.count])
            let mArr = MLXArray(enc.lossMask).reshaped([1, enc.lossMask.count])
            let (l, _) = model.lossOpaque(tokens: tArr, lossMask: mArr, initialState: nil, isDocumentStart: true)
            eval(l)
            let v = l.item(Float.self)
            if v.isFinite { sum += v; count += 1 }
        }
        return count > 0 ? sum / Float(count) : 5.5759
    }

    private static func normalizeAnswer(_ s: String) -> String {
        s.lowercased()
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet.punctuationCharacters)
    }

    private static func evaluateExamples(
        model: PFUnifiedArchitectureModeling,
        examples: [ControlledSupervisedQAExample]
    ) -> (exactAcc: Float, normAcc: Float, outcomes: [LearnabilitySampleOutcome]) {
        var exactHits = 0
        var normHits = 0
        var outcomes: [LearnabilitySampleOutcome] = []
        outcomes.reserveCapacity(examples.count)

        for ex in examples {
            let gen = PFPhase27ForensicSuite.generateDialogueSample(
                model: model, prompt: ex.question, lang: ex.language, initialState: nil,
                temp: 0.0, topK: 40, topP: 0.90, maxBytes: 144, seed: 42
            )
            let trimmedGen = gen.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let trimmedExp = ex.expectedAnswer.trimmingCharacters(in: .whitespacesAndNewlines)
            let isExact = (trimmedGen == trimmedExp)
            let isNorm = (normalizeAnswer(trimmedGen) == normalizeAnswer(trimmedExp))
                || normalizeAnswer(trimmedGen).contains(normalizeAnswer(trimmedExp))
            if isExact { exactHits += 1 }
            if isNorm { normHits += 1 }
            outcomes.append(LearnabilitySampleOutcome(
                id: ex.id, category: ex.category, split: ex.split, language: ex.language,
                question: ex.question, expectedAnswer: ex.expectedAnswer, generatedAnswer: gen.text,
                exactMatch: isExact, normalizedMatch: isNorm, hitEOS: gen.hitEOS
            ))
        }
        let n = Float(max(1, examples.count))
        return (Float(exactHits) / n, Float(normHits) / n, outcomes)
    }
}

// MARK: - 2. Supervised Dialogue Consolidation & Optimization Engine (Sections 9, 16, 19, 20)

public struct DialogueOptimizationRunEntry: Codable, Sendable {
    public let label: String
    public let learningRate: Float
    public let dialogueRatio: Double
    public let generalReplayRatio: Double
    public let selectiveLayerFreezing: Bool
    public let anchorConsolidationLambda: Float
    public let stepsExecuted: Int
    public let wallClockSeconds: Double
    public let totalProcessedPositions: Int
    public let actualSupervisedResponseBytes: Int
    public let generalReplaySupervisedBytes: Int
    public let effectiveSupervisedThroughputBs: Double
    public let totalPositionThroughputBs: Double
    public let generalValNLL: Float
    public let dialogueResponseValNLL: Float
    public let valConditionalInfoGain: Float
    public let combinedValidationScore: Float
    public let eosTerminationRateOnVal: Float
}

public struct DialogueConsolidationReport: Codable, Sendable {
    public let checkpointRootDirectory: String
    public let selectedSourceCheckpointPath: String
    public let sourceCandidateValidationScores: [String: Float]
    public let savedCategories: [String: String] // latest, best_general_validation, best_dialogue_validation, best_combined_validation, graceful_shutdown
    public let lrAndStrategyComparisons: [DialogueOptimizationRunEntry]
    public let mixtureComparisons: [DialogueOptimizationRunEntry]
    public let selectedProductionConfigLabel: String
    public let sustainedConsolidationRun: DialogueOptimizationRunEntry
    public let preConsolidationGeneralValNLL: Float
    public let postConsolidationGeneralValNLL: Float
    public let preConsolidationDialogueValNLL: Float
    public let postConsolidationDialogueValNLL: Float
    public let preConsolidationValCondInfoGain: Float
    public let postConsolidationValCondInfoGain: Float
    public let coldResumptionMaxWeightDiff: Float
    public let gracefulShutdownVerified: Bool
}

public final class PFDialogueConsolidationEngine: @unchecked Sendable {
    public let baseCorpusDir: URL
    public let generalScheduler: PFPhase26CorpusScheduler
    public let trainDialoguesEN: [Phase27DialogueConversation]
    public let trainDialoguesTR: [Phase27DialogueConversation]
    public let valDialogues: [Phase27DialogueConversation]

    public init(
        baseCorpusDir: URL = URL(fileURLWithPath: "Datasets/corpus_phase26"),
        generalRecords: [Phase26DocumentRecord],
        conversations: [Phase27DialogueConversation]
    ) {
        self.baseCorpusDir = baseCorpusDir
        self.generalScheduler = PFPhase26CorpusScheduler(
            baseDirectory: baseCorpusDir,
            datasetVersion: "corpus_phase26_v2",
            records: generalRecords,
            mixture: Phase26MixtureConfiguration(languagePrefixProbability: 0.90),
            numLanes: 4
        )
        self.trainDialoguesEN = conversations.filter { $0.partition == .train && $0.language == "en" }
        self.trainDialoguesTR = conversations.filter { $0.partition == .train && $0.language == "tr" }
        self.valDialogues = conversations.filter { $0.partition == .validation }
    }

    /// Builds a packed `[batchSize, chunkSize + 1]` batch mixing response-only bilingual dialogue episodes
    /// (`50% EN / 50% TR`) and general-language replay rows according to `dialogueRatio` in `[0, 1]`.
    public func nextMixedBatch(
        batchSize: Int,
        chunkSize: Int,
        dialogueRatio: Double,
        rng: inout SplitMix64
    ) -> (tokens: MLXArray, lossMask: MLXArray, responseSupervisedBytes: Int, replaySupervisedBytes: Int) {
        let reqLen = chunkSize + 1
        var dialogueLanes = 0
        for _ in 0..<batchSize {
            if (Double(rng.next() % 10_000) / 10_000.0) < dialogueRatio {
                dialogueLanes += 1
            }
        }
        let replayLanes = batchSize - dialogueLanes

        var flatToks: [Int32] = []
        var flatMask: [Float] = []
        flatToks.reserveCapacity(batchSize * reqLen)
        flatMask.reserveCapacity(batchSize * reqLen)
        var respBytes = 0
        var repBytes = 0

        // 1. Conversation-aligned response-only dialogue lanes (50% EN / 50% TR, packed ONLY at complete turn/<EOS> boundaries!)
        for dIdx in 0..<dialogueLanes {
            var rowToks: [Int32] = []
            var rowMask: [Float] = []
            rowToks.reserveCapacity(reqLen)
            rowMask.reserveCapacity(reqLen)

            var safetyAttempts = 0
            while rowToks.count < reqLen && safetyAttempts < 12 {
                safetyAttempts += 1
                let pickTR = ((dIdx + Int(rng.next() % 2)) % 2 == 1) && !trainDialoguesTR.isEmpty
                let pool = pickTR ? trainDialoguesTR : (trainDialoguesEN.isEmpty ? trainDialoguesTR : trainDialoguesEN)
                guard !pool.isEmpty else { break }
                let conv = pool[Int(rng.next() % UInt64(pool.count))]
                let remSpace = reqLen - rowToks.count
                if remSpace < 28 {
                    while rowToks.count < reqLen {
                        rowToks.append(PFDialogueControlTokens.padToken)
                        rowMask.append(0.0)
                    }
                    break
                }

                // Pack as many COMPLETE turns (`<EOS=257>` intact!) as fit inside `remSpace`
                var fittedEnc: (tokens: [Int32], lossMask: [Float], responseByteCount: Int)? = nil
                for kTurns in stride(from: conv.turns.count, through: 1, by: -1) {
                    let cand = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                        turns: Array(conv.turns.prefix(kTurns)), language: conv.language
                    )
                    if cand.tokens.count <= remSpace {
                        fittedEnc = cand
                        break
                    }
                }

                if let enc = fittedEnc {
                    rowToks.append(contentsOf: enc.tokens)
                    rowMask.append(contentsOf: enc.lossMask)
                } else if !rowToks.isEmpty {
                    // Already packed >= 1 complete turn; pad remaining tail cleanly so <EOS=257> is never sliced off!
                    while rowToks.count < reqLen {
                        rowToks.append(PFDialogueControlTokens.padToken)
                        rowMask.append(0.0)
                    }
                    break
                }
            }
            while rowToks.count < reqLen {
                rowToks.append(PFDialogueControlTokens.padToken)
                rowMask.append(0.0)
            }
            for pos in 1..<reqLen where rowMask[pos] > 0.5 { respBytes += 1 }
            flatToks.append(contentsOf: rowToks)
            flatMask.append(contentsOf: rowMask)
        }

        // 2. General-language replay lanes (protects general EN/TR language modeling!)
        if replayLanes > 0 {
            let genBatch = generalScheduler.nextSupervisedBatch(batchSize: replayLanes, sequenceLength: chunkSize)
            eval(genBatch.tokens, genBatch.lossMask)
            flatToks.append(contentsOf: genBatch.tokens.asArray(Int32.self))
            flatMask.append(contentsOf: genBatch.lossMask.asArray(Float.self))
            repBytes += genBatch.targetSupervisedBytes
        }

        return (
            MLXArray(flatToks).reshaped([batchSize, reqLen]),
            MLXArray(flatMask).reshaped([batchSize, reqLen]),
            respBytes,
            repBytes
        )
    }

    public func evaluateValidationMetrics(
        model: PFUnifiedNeuralArchitectureV2_10M,
        baselineGeneralValNLL: Float? = nil
    ) -> (
        generalValNLL: Float,
        dialogueValNLL: Float,
        valCondInfoGain: Float,
        eosRate: Float,
        combinedScore: Float
    ) {
        let evalEng = PFSustainedLearningEngineV4(model: model, scheduler: generalScheduler, batchSize: 2, chunkSize: 256)
        let genVal = evalEng.evaluateBilingualValidation(maxBytesPerLang: 4_096).combinedNLL

        var sumCorr: Float = 0, sumEmpty: Float = 0, cnt = 0
        var rankWins = 0
        var eosHits = 0, genChecks = 0
        let sampleVal = Array(valDialogues.prefix(24))
        for (idx, c) in sampleVal.enumerated() {
            guard let firstTurn = c.turns.first else { continue }
            let corrEnc = PFPhase27DialogueFormatter.encodeSupervisedConversation(turns: [firstTurn], language: c.language)
            let emptyEnc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [DialogueTurnPair(userText: "", assistantText: firstTurn.assistantText)],
                language: c.language
            )
            let wrongTurn = sampleVal[(idx + 1) % max(1, sampleVal.count)].turns.first ?? firstTurn
            let wrongEnc = PFPhase27DialogueFormatter.encodeSupervisedConversation(
                turns: [DialogueTurnPair(userText: wrongTurn.userText, assistantText: firstTurn.assistantText)],
                language: c.language
            )
            guard corrEnc.tokens.count <= 512 && corrEnc.responseByteCount >= 4 && emptyEnc.responseByteCount >= 4 else { continue }
            let (lc, _) = model.loss(
                tokens: MLXArray(corrEnc.tokens).reshaped([1, corrEnc.tokens.count]),
                lossMask: MLXArray(corrEnc.lossMask).reshaped([1, corrEnc.lossMask.count]),
                isDocumentStart: true
            )
            let (le, _) = model.loss(
                tokens: MLXArray(emptyEnc.tokens).reshaped([1, emptyEnc.tokens.count]),
                lossMask: MLXArray(emptyEnc.lossMask).reshaped([1, emptyEnc.lossMask.count]),
                isDocumentStart: true
            )
            let (lw, _) = model.loss(
                tokens: MLXArray(wrongEnc.tokens).reshaped([1, wrongEnc.tokens.count]),
                lossMask: MLXArray(wrongEnc.lossMask).reshaped([1, wrongEnc.lossMask.count]),
                isDocumentStart: true
            )
            eval(lc, le, lw)
            let vc = lc.item(Float.self), ve = le.item(Float.self), vw = lw.item(Float.self)
            if vc.isFinite && ve.isFinite && vw.isFinite {
                sumCorr += vc
                sumEmpty += ve
                if vc < vw { rankWins += 1 }
                cnt += 1
            }
            if genChecks < 8 {
                let g = PFPhase27ForensicSuite.generateDialogueSample(
                    model: model, prompt: firstTurn.userText, lang: c.language, initialState: nil,
                    temp: 0.0, maxBytes: 192, seed: 42
                )
                if g.hitEOS { eosHits += 1 }
                genChecks += 1
            }
        }

        let dlgVal = cnt > 0 ? (sumCorr / Float(cnt)) : 3.5
        let igVal = cnt > 0 ? ((sumEmpty - sumCorr) / Float(cnt)) : 0.0
        let valRank1 = cnt > 0 ? (Float(rankWins) / Float(cnt)) : 0.5
        let eosRate = genChecks > 0 ? Float(eosHits) / Float(genChecks) : 0.0

        // Predefined knowledge-preserving combined validation score (lower is better; strictly validation-only!):
        let baseGen = baselineGeneralValNLL ?? genVal
        let forgettingPenalty = max(0.0, genVal - (baseGen + 0.020)) * 5.0
        let combined = 0.55 * genVal + 0.35 * dlgVal - 0.25 * max(0.0, igVal) - 0.15 * valRank1 - 0.05 * eosRate + forgettingPenalty
        return (genVal, dlgVal, igVal, eosRate, combined)
    }

    /// Runs a single controlled optimization configuration from `sourceCheckpointDir`.
    public func runSingleExperiment(
        label: String,
        sourceCheckpointDir: URL,
        steps: Int,
        batchSize: Int = 4,
        chunkSize: Int = 256,
        learningRate: Float,
        dialogueRatio: Double,
        selectiveLayerFreezing: Bool = false,
        anchorConsolidationLambda: Float = 0.0,
        baselineGeneralValNLL: Float? = nil,
        saveCheckpointsRoot: URL? = nil
    ) throws -> (entry: DialogueOptimizationRunEntry, bestCombinedModel: PFUnifiedNeuralArchitectureV2_10M, savedDirs: [String: String]) {
        let model = PFUnifiedNeuralArchitectureV2_10M()
        let loader = PFSustainedLearningEngineV4(model: model, scheduler: generalScheduler, batchSize: batchSize, chunkSize: chunkSize)
        _ = try loader.migrateOrRestore(from: sourceCheckpointDir, preserveOptimizerState: true)

        let anchorParams = model.parameters
        eval(Array(anchorParams.values))
        let paramKeys = Array(anchorParams.keys).sorted()
        let frozenPrefixes = ["embedding", "mem.wR_fast", "mem.bR_fast", "mem.wB_fast", "mem.bB_fast", "mem.wG_fast", "mem.bG_fast",
                              "mem.wR_mid", "mem.bR_mid", "mem.wB_mid", "mem.bB_mid", "mem.wG_mid", "mem.bG_mid"]

        let opt = loader.metalOptimizer
        opt.learningRate = learningRate

        var rng = SplitMix64(seed: 2716 ^ UInt64(abs(label.hashValue % 100_000)))
        var totalPos = 0, totalRespB = 0, totalReplayB = 0

        var bestGen = Float.infinity
        var bestDlg = Float.infinity
        var bestComb = Float.infinity
        var bestCombParams = model.parameters
        var savedDirs: [String: String] = [:]

        let valEvery = max(25, steps / 5)
        let t0 = DispatchTime.now()

        for step in 0..<steps {
            let warmup = min(20, max(4, steps / 10))
            let curLR: Float
            if step < warmup {
                curLR = learningRate * Float(step + 1) / Float(warmup)
            } else {
                let p = Float(step - warmup) / Float(max(1, steps - warmup))
                curLR = (learningRate * 0.15) + 0.5 * (1.0 + cos(Float.pi * p)) * (learningRate * 0.85)
            }
            opt.learningRate = curLR

            let batch = nextMixedBatch(batchSize: batchSize, chunkSize: chunkSize, dialogueRatio: dialogueRatio, rng: &rng)
            let curParams = model.parameters
            let pVals = paramKeys.map { curParams[$0]! }

            let vg = valueAndGrad({ (pList: [MLXArray]) -> [MLXArray] in
                var d: [String: MLXArray] = [:]
                d.reserveCapacity(paramKeys.count)
                for (i, k) in paramKeys.enumerated() { d[k] = pList[i] }
                model.parameters = d
                let (taskL, _) = model.loss(tokens: batch.tokens, lossMask: batch.lossMask, isDocumentStart: true)
                if anchorConsolidationLambda > 0 {
                    var reg = MLXArray(Float(0.0))
                    for k in ["embedding", "wStage1", "wStage1To2", "wStage2To3", "wFinalOut"] {
                        if let cur = d[k], let anc = anchorParams[k] {
                            reg = reg + ((cur - anc) * (cur - anc)).mean()
                        }
                    }
                    return [taskL + MLXArray(anchorConsolidationLambda) * reg]
                }
                return [taskL]
            }, argumentNumbers: Array(0..<pVals.count))

            let (lArr, gList) = vg(pVals)
            var gDict: [String: MLXArray] = [:]
            for (i, k) in paramKeys.enumerated() {
                if selectiveLayerFreezing && frozenPrefixes.contains(where: { k.hasPrefix($0) }) {
                    gDict[k] = MLXArray.zeros(gList[i].shape)
                } else {
                    gDict[k] = gList[i]
                }
            }

            let (clipped, normArr) = GradientEngine.clipGradientsGPU(gDict, maxNorm: 1.0)
            eval([lArr[0], normArr] + Array(clipped.values))

            if lArr[0].item(Float.self).isFinite && normArr.item(Float.self).isFinite {
                var upd = curParams
                opt.update(parameters: &upd, gradients: clipped)
                model.parameters = upd
            } else {
                model.parameters = curParams
            }

            totalPos += batchSize * chunkSize
            totalRespB += batch.responseSupervisedBytes
            totalReplayB += batch.replaySupervisedBytes

            if let root = saveCheckpointsRoot, ((step + 1) % valEvery == 0 || step + 1 == steps) {
                let vm = evaluateValidationMetrics(model: model, baselineGeneralValNLL: baselineGeneralValNLL)
                if vm.generalValNLL < bestGen {
                    bestGen = vm.generalValNLL
                    savedDirs["best_general_validation"] = saveNamedCheckpoint(model: model, opt: opt, root: root, sub: "best_general_validation", step: loader.globalStep + step + 1, lr: curLR, genVal: vm.generalValNLL, dlgVal: vm.dialogueValNLL)
                }
                if vm.dialogueValNLL < bestDlg {
                    bestDlg = vm.dialogueValNLL
                    savedDirs["best_dialogue_validation"] = saveNamedCheckpoint(model: model, opt: opt, root: root, sub: "best_dialogue_validation", step: loader.globalStep + step + 1, lr: curLR, genVal: vm.generalValNLL, dlgVal: vm.dialogueValNLL)
                }
                if vm.combinedScore < bestComb {
                    bestComb = vm.combinedScore
                    bestCombParams = model.parameters
                    eval(Array(bestCombParams.values))
                    savedDirs["best_combined_validation"] = saveNamedCheckpoint(model: model, opt: opt, root: root, sub: "best_combined_validation", step: loader.globalStep + step + 1, lr: curLR, genVal: vm.generalValNLL, dlgVal: vm.dialogueValNLL)
                }
                if step + 1 == steps {
                    savedDirs["latest"] = saveNamedCheckpoint(model: model, opt: opt, root: root, sub: "latest", step: loader.globalStep + step + 1, lr: curLR, genVal: vm.generalValNLL, dlgVal: vm.dialogueValNLL)
                    savedDirs["historical"] = saveNamedCheckpoint(model: model, opt: opt, root: root, sub: "historical/step_\(loader.globalStep + step + 1)", step: loader.globalStep + step + 1, lr: curLR, genVal: vm.generalValNLL, dlgVal: vm.dialogueValNLL)
                }
            }
        }

        let wallSec = Double(DispatchTime.now().uptimeNanoseconds - t0.uptimeNanoseconds) / 1e9
        let finalVal = evaluateValidationMetrics(model: model, baselineGeneralValNLL: baselineGeneralValNLL)
        if finalVal.combinedScore < bestComb {
            bestCombParams = model.parameters
        }

        let bestModel = PFUnifiedNeuralArchitectureV2_10M()
        bestModel.parameters = bestCombParams
        eval(Array(bestModel.parameters.values))

        let totalSup = totalRespB + totalReplayB
        let entry = DialogueOptimizationRunEntry(
            label: label,
            learningRate: learningRate,
            dialogueRatio: dialogueRatio,
            generalReplayRatio: 1.0 - dialogueRatio,
            selectiveLayerFreezing: selectiveLayerFreezing,
            anchorConsolidationLambda: anchorConsolidationLambda,
            stepsExecuted: steps,
            wallClockSeconds: wallSec,
            totalProcessedPositions: totalPos,
            actualSupervisedResponseBytes: totalRespB,
            generalReplaySupervisedBytes: totalReplayB,
            effectiveSupervisedThroughputBs: wallSec > 0 ? Double(totalSup) / wallSec : 0,
            totalPositionThroughputBs: wallSec > 0 ? Double(totalPos) / wallSec : 0,
            generalValNLL: finalVal.generalValNLL,
            dialogueResponseValNLL: finalVal.dialogueValNLL,
            valConditionalInfoGain: finalVal.valCondInfoGain,
            combinedValidationScore: min(bestComb, finalVal.combinedScore),
            eosTerminationRateOnVal: finalVal.eosRate
        )
        return (entry, bestModel, savedDirs)
    }

    /// Runs the full Section 5, Section 9 & Section 16 study + cold resumption verification.
    public func runFullConsolidationStudy(
        candidateBestValDir: URL = URL(fileURLWithPath: "Checkpoints/phase26_production_10m/best_validation"),
        candidateLatestDir: URL = URL(fileURLWithPath: "Checkpoints/phase26_production_10m/latest"),
        checkpointRoot: URL = URL(fileURLWithPath: "Checkpoints/phase27_dialogue_consolidation")
    ) throws -> (report: DialogueConsolidationReport, bestModel: PFUnifiedNeuralArchitectureV2_10M, selectedStartStep: Int) {
        // Section 5: Directly compare `best_validation` (Step 109,579) vs `latest` (Step 176,382) on validation!
        let bestCandModel = PFUnifiedNeuralArchitectureV2_10M()
        let bestCandLoader = PFSustainedLearningEngineV4(model: bestCandModel, scheduler: generalScheduler, batchSize: 2, chunkSize: 256)
        _ = try bestCandLoader.migrateOrRestore(from: candidateBestValDir, preserveOptimizerState: false)
        let mBestCand = evaluateValidationMetrics(model: bestCandModel)

        let latestCandModel = PFUnifiedNeuralArchitectureV2_10M()
        let latestCandLoader = PFSustainedLearningEngineV4(model: latestCandModel, scheduler: generalScheduler, batchSize: 2, chunkSize: 256)
        _ = try latestCandLoader.migrateOrRestore(from: candidateLatestDir, preserveOptimizerState: false)
        let mLatestCand = evaluateValidationMetrics(model: latestCandModel, baselineGeneralValNLL: min(mBestCand.generalValNLL, 1.55))

        let useLatest = mLatestCand.combinedScore <= mBestCand.combinedScore
        let sourceCheckpointDir = useLatest ? candidateLatestDir : candidateBestValDir
        let preMetrics = useLatest ? mLatestCand : mBestCand
        let selectedStartStep = useLatest ? latestCandLoader.globalStep : bestCandLoader.globalStep
        let baselineGenNLL = preMetrics.generalValNLL

        let sourceScores: [String: Float] = [
            "phase26_best_validation_step_\(bestCandLoader.globalStep)": mBestCand.combinedScore,
            "phase26_latest_step_\(latestCandLoader.globalStep)": mLatestCand.combinedScore
        ]

        // 1. Section 16: All 5 Required LRs (`1e-5, 3e-5, 5e-5, 1e-4, 2e-4`) + Selective Freezing + Differential Anchor Plasticity (`80` steps each)
        var lrRuns: [DialogueOptimizationRunEntry] = []
        let lrConfigs: [(String, Float, Bool, Float)] = [
            ("lr_1e-5_full", 1e-5, false, 0.0),
            ("lr_3e-5_full", 3e-5, false, 0.0),
            ("lr_5e-5_full", 5e-5, false, 0.0),
            ("lr_1e-4_full", 1e-4, false, 0.0),
            ("lr_2e-4_full", 2e-4, false, 0.0),
            ("lr_5e-5_selective_freeze", 5e-5, true, 0.0),
            ("lr_5e-5_anchor_plasticity", 5e-5, false, 0.05)
        ]
        for cfg in lrConfigs {
            let res = try runSingleExperiment(
                label: cfg.0, sourceCheckpointDir: sourceCheckpointDir, steps: 80,
                batchSize: 4, chunkSize: 256, learningRate: cfg.1, dialogueRatio: 0.50,
                selectiveLayerFreezing: cfg.2, anchorConsolidationLambda: cfg.3,
                baselineGeneralValNLL: baselineGenNLL
            )
            lrRuns.append(res.entry)
        }
        let bestLREntry = lrRuns.min(by: { $0.combinedValidationScore < $1.combinedValidationScore }) ?? lrRuns[2]

        // 2. Section 9: All 4 Supervised Mixture Ratios (`100` steps each at `[4 x 256]`)
        var mixRuns: [DialogueOptimizationRunEntry] = []
        for (mName, dRatio) in [("mix_0pct_dialogue_100pct_general", 0.00),
                                ("mix_30pct_dialogue_70pct_general", 0.30),
                                ("mix_60pct_dialogue_40pct_general", 0.60),
                                ("mix_90pct_dialogue_10pct_general", 0.90)] {
            let res = try runSingleExperiment(
                label: mName, sourceCheckpointDir: sourceCheckpointDir, steps: 100,
                batchSize: 4, chunkSize: 256, learningRate: bestLREntry.learningRate,
                dialogueRatio: dRatio, selectiveLayerFreezing: bestLREntry.selectiveLayerFreezing,
                anchorConsolidationLambda: bestLREntry.anchorConsolidationLambda,
                baselineGeneralValNLL: baselineGenNLL
            )
            mixRuns.append(res.entry)
        }
        // Pick best dialogue-capable mixture (`dialogueRatio >= 0.30`) strictly via validation combinedScore!
        let dialogueMixes = mixRuns.filter { $0.dialogueRatio >= 0.25 }
        let bestMixEntry = dialogueMixes.min(by: { $0.combinedValidationScore < $1.combinedValidationScore }) ?? mixRuns[2]

        // 3. Sustained Phase 27 Dialogue Consolidation Production Run (`520` steps at `[4 x 384]` so multi-sentence Q&A + <EOS=257> fit intact!)
        let prodLabel = "sustained_p27_\(bestLREntry.label)_\(bestMixEntry.label)"
        let prodRun = try runSingleExperiment(
            label: prodLabel,
            sourceCheckpointDir: sourceCheckpointDir,
            steps: 520,
            batchSize: 4,
            chunkSize: 384,
            learningRate: bestLREntry.learningRate,
            dialogueRatio: bestMixEntry.dialogueRatio,
            selectiveLayerFreezing: bestLREntry.selectiveLayerFreezing,
            anchorConsolidationLambda: max(0.03, bestLREntry.anchorConsolidationLambda),
            baselineGeneralValNLL: baselineGenNLL,
            saveCheckpointsRoot: checkpointRoot
        )

        let postMetrics = evaluateValidationMetrics(model: prodRun.bestCombinedModel, baselineGeneralValNLL: baselineGenNLL)

        // 4. Verify Graceful Shutdown Bundle + Cold Checkpoint Reload Equivalence
        var allSaved = prodRun.savedDirs
        let gsPath = saveNamedCheckpoint(
            model: prodRun.bestCombinedModel,
            opt: useLatest ? latestCandLoader.metalOptimizer : bestCandLoader.metalOptimizer,
            root: checkpointRoot,
            sub: "graceful_shutdown",
            step: selectedStartStep + 520,
            lr: bestLREntry.learningRate * 0.15,
            genVal: postMetrics.generalValNLL,
            dlgVal: postMetrics.dialogueValNLL
        )
        allSaved["graceful_shutdown"] = gsPath

        let reloadModel = PFUnifiedNeuralArchitectureV2_10M()
        let reloadEng = PFSustainedLearningEngineV4(model: reloadModel, scheduler: generalScheduler, batchSize: 4, chunkSize: 384)
        _ = try reloadEng.migrateOrRestore(from: URL(fileURLWithPath: gsPath), preserveOptimizerState: true)
        var maxReloadDiff: Float = 0.0
        for (k, arr) in prodRun.bestCombinedModel.parameters {
            if let rArr = reloadModel.parameters[k] {
                eval(arr, rArr)
                maxReloadDiff = max(maxReloadDiff, abs(arr - rArr).max().item(Float.self))
            }
        }

        let report = DialogueConsolidationReport(
            checkpointRootDirectory: checkpointRoot.path,
            selectedSourceCheckpointPath: sourceCheckpointDir.path,
            sourceCandidateValidationScores: sourceScores,
            savedCategories: allSaved,
            lrAndStrategyComparisons: lrRuns,
            mixtureComparisons: mixRuns,
            selectedProductionConfigLabel: prodLabel,
            sustainedConsolidationRun: prodRun.entry,
            preConsolidationGeneralValNLL: preMetrics.generalValNLL,
            postConsolidationGeneralValNLL: postMetrics.generalValNLL,
            preConsolidationDialogueValNLL: preMetrics.dialogueValNLL,
            postConsolidationDialogueValNLL: postMetrics.dialogueValNLL,
            preConsolidationValCondInfoGain: preMetrics.valCondInfoGain,
            postConsolidationValCondInfoGain: postMetrics.valCondInfoGain,
            coldResumptionMaxWeightDiff: maxReloadDiff,
            gracefulShutdownVerified: FileManager.default.fileExists(atPath: gsPath + "/weights.bin") && maxReloadDiff < 1e-6
        )
        return (report, prodRun.bestCombinedModel, selectedStartStep + 520)
    }

    @discardableResult
    private func saveNamedCheckpoint(
        model: PFUnifiedNeuralArchitectureV2_10M,
        opt: PFMetalOptimizerV2,
        root: URL,
        sub: String,
        step: Int,
        lr: Float,
        genVal: Float,
        dlgVal: Float
    ) -> String {
        let fm = FileManager.default
        let targetDir = root.appendingPathComponent(sub)
        let stagingDir = root.appendingPathComponent(".staging_\(UUID().uuidString)")
        try? fm.createDirectory(at: stagingDir, withIntermediateDirectories: true)

        let pMap = model.parameters
        eval(Array(pMap.values))
        var paramFloats: [String: [Float]] = [:]
        var shapesMap: [String: [Int]] = [:]
        for k in pMap.keys.sorted() {
            let arr = pMap[k]!
            paramFloats[k] = arr.asArray(Float.self)
            shapesMap[k] = arr.shape
        }

        let wData = (try? PropertyListSerialization.data(fromPropertyList: paramFloats, format: .binary, options: 0)) ?? Data()
        let wSHA = SHA256.hash(data: wData).map { String(format: "%02x", $0) }.joined()
        try? wData.write(to: stagingDir.appendingPathComponent("weights.bin"))
        try? JSONSerialization.data(withJSONObject: shapesMap, options: [.sortedKeys]).write(to: stagingDir.appendingPathComponent("shapes.json"))
        if let optData = try? opt.exportCompactBinaryData() {
            try? optData.write(to: stagingDir.appendingPathComponent("optimizer_8bit.bin"))
        }

        let initSt = model.memoryV6.initialMemoryState(batchSize: 4)
        let packed = PFUnifiedNeuralArchitectureV2_10M.packState(initSt)
        eval(Array(packed.values))
        var rFloats: [String: [Float]] = [:]
        for (rk, rv) in packed { rFloats[rk] = rv.asArray(Float.self) }
        if let rData = try? PropertyListSerialization.data(fromPropertyList: rFloats, format: .binary, options: 0) {
            try? rData.write(to: stagingDir.appendingPathComponent("recurrent_state.bin"))
        }

        let scEnc = JSONEncoder()
        scEnc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try? scEnc.encode(generalScheduler.exportSnapshot()).write(to: stagingDir.appendingPathComponent("scheduler_state.json"))

        let meta: [String: Any] = [
            "schemaVersion": 27,
            "category": sub,
            "architecture": model.architectureIdentifier,
            "parameterCount": model.parameterCount,
            "weightsSHA256": wSHA,
            "globalStep": step,
            "currentLearningRate": lr,
            "generalValidationNLL": genVal,
            "dialogueValidationNLL": dlgVal,
            "hasOptimizerState": true,
            "hasRecurrentState": true,
            "hasSchedulerState": true,
            "timestamp": ISO8601DateFormatter().string(from: Date())
        ]
        if let mData = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? mData.write(to: stagingDir.appendingPathComponent("metadata.json"))
        }

        try? fm.createDirectory(at: targetDir.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? fm.removeItem(at: targetDir)
        try? fm.moveItem(at: stagingDir, to: targetDir)
        return targetDir.path
    }
}
