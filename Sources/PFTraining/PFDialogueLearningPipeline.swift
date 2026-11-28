import Foundation
import PFCore
import PFByteEngine

/// Native Dialogue Control Symbol Assignments using PFRealTime's 264-symbol byte vocabulary (0..255 UTF-8 + 256..263 control).
/// Consistent across both training loss computation and interactive dialogue inference.
public enum PFDialogueControlTokens {
    public static let padToken: Int32       = 256 // <PAD>
    public static let eosToken: Int32       = 257 // <EOS>: End of assistant response turn
    public static let docResetToken: Int32  = 258 // <DOC_RESET>: Clean conversation state reset
    public static let revisionToken: Int32  = 259 // <REVISION>
    public static let generateToken: Int32  = 260 // <GENERATE>: Prompt-to-response transition signal
    public static let userTurnToken: Int32  = 261 // <USER_TURN>: Speaker marker for user input
    public static let assistantTurnToken: Int32 = 262 // <ASSISTANT_TURN>: Speaker marker for assistant reply
    public static let systemContextToken: Int32 = 263 // <SYSTEM_CONTEXT>: Optional framing prefix
}

/// Structured multi-turn dialogue sample supporting optional response-only loss masking.
public struct DialogueTurnPair: Codable, Sendable {
    public let userText: String
    public let assistantText: String

    public init(userText: String, assistantText: String) {
        self.userText = userText
        self.assistantText = assistantText
    }
}

public struct EncodedDialogueSequence: Sendable {
    public let tokenIDs: [Int32]
    public let responseLossMask: [Float] // 1.0 on assistant tokens + <EOS>, userWeight (e.g. 0.15 or 0.0) on user tokens
}

/// Native Curated Pack Entry for Corpus Reconstruction (zero hardcoded inference shortcuts!).
public struct CuratedCorpusPack: Sendable {
    public let title: String
    public let sourceOrigin: String
    public let license: String
    public let language: String
    public let domain: Phase25KnowledgeDomain
    public let text: String
}

/// PFDialogueLearningPipeline: Prepares genuine multi-turn English & Turkish dialogue sequences,
/// verifies control-token consistency between training and inference, and provides rich, non-duplicated
/// foundational natural language, dialogue, literary, scientific, and mathematical texts for training.
public enum PFDialogueLearningPipeline {

    /// Encodes a multi-turn conversation using consistent control tokens:
    /// `<DOC_RESET> <USER_TURN> User: <utf8>\n <ASSISTANT_TURN> <GENERATE> Assistant: <utf8> <EOS>\n ...`
    public static func encodeConversation(
        turns: [DialogueTurnPair],
        language: String,
        userPromptLossWeight: Float = 0.15
    ) -> EncodedDialogueSequence {
        var tokens: [Int32] = [PFDialogueControlTokens.docResetToken]
        var mask: [Float] = [0.0]

        let userHeader = language == "tr" ? "Kullanıcı: " : "User: "
        let asstHeader = language == "tr" ? "Asistan: " : "Assistant: "

        for turn in turns {
            tokens.append(PFDialogueControlTokens.userTurnToken)
            mask.append(userPromptLossWeight)

            for b in (userHeader + turn.userText + "\n").utf8 {
                tokens.append(Int32(b))
                mask.append(userPromptLossWeight)
            }

            tokens.append(PFDialogueControlTokens.assistantTurnToken)
            mask.append(userPromptLossWeight)
            tokens.append(PFDialogueControlTokens.generateToken)
            mask.append(1.0) // Predict first response byte right after <GENERATE>!

            for b in (asstHeader + turn.assistantText).utf8 {
                tokens.append(Int32(b))
                mask.append(1.0)
            }

            tokens.append(PFDialogueControlTokens.eosToken)
            mask.append(1.0)
            tokens.append(Int32(10)) // '\n'
            mask.append(0.5)
        }

        return EncodedDialogueSequence(tokenIDs: tokens, responseLossMask: mask)
    }

    /// Formats a live user prompt for inference in `experimentalDialogue` mode using the exact same
    /// token framing used during dialogue training!
    public static func encodeInferenceDialoguePrompt(
        userPrompt: String,
        language: String,
        isFirstTurn: Bool
    ) -> [Int32] {
        var tokens: [Int32] = []
        if isFirstTurn {
            tokens.append(PFDialogueControlTokens.docResetToken)
        }
        tokens.append(PFDialogueControlTokens.userTurnToken)
        let userHeader = language == "tr" ? "Kullanıcı: " : "User: "
        let asstHeader = language == "tr" ? "Asistan: " : "Assistant: "
        for b in (userHeader + userPrompt + "\n").utf8 {
            tokens.append(Int32(b))
        }
        tokens.append(PFDialogueControlTokens.assistantTurnToken)
        tokens.append(PFDialogueControlTokens.generateToken)
        for b in asstHeader.utf8 {
            tokens.append(Int32(b))
        }
        return tokens
    }

    /// Verifies that all dialogue control symbols fall strictly in [256..<264] and match inference framing.
    public static func verifyControlSymbolConsistency() -> Bool {
        let allControls: [Int32] = [
            PFDialogueControlTokens.padToken,
            PFDialogueControlTokens.eosToken,
            PFDialogueControlTokens.docResetToken,
            PFDialogueControlTokens.revisionToken,
            PFDialogueControlTokens.generateToken,
            PFDialogueControlTokens.userTurnToken,
            PFDialogueControlTokens.assistantTurnToken,
            PFDialogueControlTokens.systemContextToken
        ]
        guard Set(allControls).count == 8 else { return false }
        for c in allControls {
            if c < 256 || c >= Int32(ByteEncoder.vocabSize) { return false }
        }
        let enc = encodeConversation(turns: [DialogueTurnPair(userText: "Hi", assistantText: "Hello!")], language: "en")
        let inf = encodeInferenceDialoguePrompt(userPrompt: "Hi", language: "en", isFirstTurn: true)
        guard enc.tokenIDs.count > inf.count else { return false }
        return Array(enc.tokenIDs.prefix(inf.count)) == inf
    }

    /// Rich, diverse, non-duplicated foundational bilingual corpus packs across all 6 domains
    /// (General, Dialogue, Literature, Scientific, Technical, Mathematics) in both English & Turkish.
    public static func buildFoundationalBilingualCorpusPacks() -> [CuratedCorpusPack] {
        var packs: [CuratedCorpusPack] = []

        // 1. ENGLISH MULTI-TURN NATURAL DIALOGUES (Diverse everyday, Q&A, follow-ups, corrections — never hardcoded at inference!)
        let enDialogues: [(String, String)] = [
            ("Everyday Greetings and Workday Conversation", """
            User: Good morning! How is everything going today?
            Assistant: Good morning! Everything is going smoothly today. How are you feeling this morning, and what are you planning to work on?
            User: I am doing well, thank you. I want to study how memory works when people learn a new language.
            Assistant: That is a fascinating topic. When humans learn a new language, short-term working memory holds unfamiliar sounds and word order while repeated practice consolidates vocabulary and grammar into long-term cortical networks. Sleeping between study sessions also strengthens retention.
            User: Wait, earlier I meant learning musical instruments too, not only spoken languages. Does the same principle apply?
            Assistant: Thank you for clarifying! Yes, motor and auditory skill acquisition in music relies on a very similar consolidation cycle: deliberate practice builds short-term sensorimotor associations, while rest and spaced repetition stabilize timing and sequence fluency.
            """),
            ("Questions and Answers on Everyday Science and Nature", """
            User: Why is water important for living organisms?
            Assistant: Water is essential because it acts as a universal solvent inside cells, transports nutrients and oxygen, regulates body temperature through evaporation, and participates directly in metabolic reactions such as photosynthesis and cellular respiration.
            User: Does the sun rise in the west or in the east?
            Assistant: The sun rises in the east and sets in the west because Earth rotates on its axis from west to east once every twenty-four hours.
            User: And what causes the seasons to change during the year?
            Assistant: Seasons change primarily because Earth's rotational axis is tilted by about 23.5 degrees relative to its orbital plane around the Sun, causing different hemispheres to receive more direct sunlight at different times of the year.
            """),
            ("Dialogue on Geography, History, and Culture", """
            User: What is the capital of France, and why did it grow along a river?
            Assistant: The capital of France is Paris. Like many historic cities, Paris grew along the Seine River because navigable waterways provided fresh drinking water, fertile agricultural floodplains, natural island defenses, and reliable trade routes.
            User: Which river flows through London instead?
            Assistant: The River Thames flows through London, connecting the city to the North Sea and serving as a major trade artery for centuries.
            User: Correction: let us compare Ankara instead of London. Is Ankara on the coast?
            Assistant: Good correction—Ankara is not on the coast. Ankara is the capital of Turkey and lies inland on the central Anatolian plateau, whereas Istanbul straddles the Bosphorus strait between the Black Sea and the Sea of Marmara.
            """),
            ("Conversation on Computers, Algorithms, and Neural Learning", """
            User: In simple words, what is a computer?
            Assistant: A computer is a programmable machine that receives information as input, stores and transforms that information according to precise logical and arithmetic instructions, and produces useful results as output.
            User: How does artificial intelligence differ from a traditional rule-based program?
            Assistant: In a traditional rule-based program, human engineers explicitly write every conditional rule in advance. In artificial intelligence and machine learning, the system adjusts internal numerical parameters from examples so it can recognize patterns, make predictions, and generalize to inputs that were not manually scripted.
            User: Can a small neural network understand everything after seeing only a few megabytes of text?
            Assistant: No, a small model trained on a few megabytes learns character transitions, common words, and basic phrase structure first. Genuine broad world knowledge and reliable multi-step reasoning require balanced, diverse training data, sufficient memory capacity, and careful optimization.
            """),
            ("Multi-Turn Problem Solving and Logical Corrections", """
            User: Suppose a basket has seven apples and I add five more apples. How many apples are in the basket?
            Assistant: Seven plus five equals twelve, so there are twelve apples in the basket.
            User: Actually, three of the original apples were taken out before I added the five new ones. Can you recalculate?
            Assistant: Certainly! Starting with seven apples and removing three leaves four apples. Adding five new apples to those four gives nine apples in total.
            User: Why is it helpful to explain intermediate steps instead of giving a single number?
            Assistant: Breaking a calculation into intermediate steps makes each assumption visible, reduces arithmetic mistakes, and makes it easy to revise the result when one piece of information changes.
            """)
        ]

        for (title, body) in enDialogues {
            packs.append(CuratedCorpusPack(
                title: title,
                sourceOrigin: "PFRealTime Native Dialogue Curriculum (EN)",
                license: "CC0-1.0 / Public Domain",
                language: "en",
                domain: .dialogue,
                text: body
            ))
        }

        // 2. TURKISH MULTI-TURN NATURAL DIALOGUES
        let trDialogues: [(String, String)] = [
            ("Günlük Selamlaşma ve Öğrenme Üzerine Sohbet", """
            Kullanıcı: Merhaba, bugün nasılsın?
            Asistan: Merhaba! Teşekkür ederim, gayet iyiyim ve yardımcı olmaya hazırım. Sen nasılsın, bugün nelerle ilgileniyorsun?
            Kullanıcı: Ben de iyiyim. İnsanların neden merak ettiğini ve yeni şeyler öğrendiğini düşünüyorum.
            Asistan: İnsanlar çevresindeki dünyayı anlamlandırmak, karşılaştıkları sorunları çözmek ve değişen koşullara uyum sağlamak için öğrenir. Merak duygusu, beynin bilinmeyen durumları keşfederek belirsizliği azaltma eğiliminden beslenir.
            Kullanıcı: Peki öğrendiğimiz bir bilgiyi tekrar etmezsek ne olur?
            Asistan: Tekrar edilmeyen ve günlük hayatta kullanılmayan bilgiler zamanla zayıflar. Ancak aralıklı tekrar yapmak ve yeni kavramları önceki bilgilerle ilişkilendirmek hafızadaki izleri kalıcı hale getirir.
            """),
            ("Coğrafya, Doğa ve Günlük Yaşam Soruları", """
            Kullanıcı: Türkiye'nin başkenti neresidir ve hangi bölgede yer alır?
            Asistan: Türkiye'nin başkenti Ankara'dır ve İç Anadolu Bölgesi'nde yer alır. Cumhuriyetin ilanından kısa süre önce, 13 Ekim 1923 tarihinde başkent ilan edilmiştir.
            Kullanıcı: Su insanlar ve doğa için neden bu kadar önemlidir?
            Asistan: Su, canlı hücrelerin temel yapı taşıdır; besinlerin taşınmasını, vücut ısısının dengelenmesini ve yaşamsal kimyasal tepkimelerin gerçekleşmesini sağlar. Ayrıca tarım, temizlik ve ekosistemlerin devamlılığı doğrudan temiz su kaynaklarına bağlıdır.
            Kullanıcı: Bugün hava çok güzel ve güneşli, açık havada yürüyüş yapmak faydalı mıdır?
            Asistan: Evet, güneşli ve temiz havada düzenli yürüyüş yapmak kalp ve damar sağlığını destekler, D vitamini sentezine katkıda bulunur ve zihinsel yorgunluğu azaltarak odaklanmayı güçlendirir.
            """),
            ("Bilgisayar, Yazılım ve Yapay Zeka Diyaloğu", """
            Kullanıcı: Bilgisayar nedir, kısaca açıklayabilir misin?
            Asistan: Bilgisayar; kendisine verilen verileri aritmetik ve mantıksal kurallara göre işleyen, belleğinde saklayan ve elde ettiği sonuçları kullanıcıya sunan elektronik bir bilgi işleme makinesidir.
            Kullanıcı: Yapay zeka nedir ve normal bir hesap makinesinden farkı ne?
            Asistan: Hesap makinesi yalnızca önceden tanımlanmış sabit aritmetik işlemleri uygular. Yapay zeka sistemleri ise verilerdeki örüntüleri öğrenerek tahmin yürütebilir, metin veya görüntüleri sınıflandırabilir ve daha önce birebir görmediği örneklere uyum sağlayabilir.
            Kullanıcı: Az önce hesap makinesi dedim ama aslında klasik otomasyon yazılımlarını kastetmiştim.
            Asistan: Düzeltme için teşekkürler! Klasik otomasyon yazılımları insan tarafından yazılan kesin karar ağaçlarını izler; oysa öğrenen sinirsel mimariler ağırlık parametrelerini veriden gelen hata sinyalleriyle güncelleyerek esnek temsiller oluşturur.
            """),
            ("Matematiksel Düşünme ve Kısa Öykü İsteği", """
            Kullanıcı: Matematik nedir ve günlük hayatta ne işe yarar?
            Asistan: Matematik; sayılar, şekiller, nicelikler ve yapılar arasındaki soyut ilişkileri kesin bir mantık diliyle inceleyen bilim dalıdır. Alışveriş hesaplarından köprü mühendisliğine, şifrelemeden doğa yasalarının modellenmesine kadar her alanda temel araçtır.
            Kullanıcı: Bir sepette sekiz elma varsa ve üçünü arkadaşıma verirsem kaç elma kalır?
            Asistan: Sekiz elmadan üç elma çıkarıldığında geriye beş elma kalır.
            Kullanıcı: Şimdi bana sabır ve öğrenme hakkında çok kısa bir hikaye anlatır mısın?
            Asistan: Bir zamanlar küçük bir kasabada ahşap oymacılığı öğrenmek isteyen genç bir çırak yaşarmış. İlk haftalarda yaptığı figürler hep pürüzlü olmuş, fakat ustası ona her hatanın elini biraz daha eğittiğini söylemiş. Aylar boyunca sabırla çalışan çırak, sonunda ağacın damarlarını dinlemeyi öğrenmiş ve kasabanın en zarif eserlerini üretmeye başlamış.
            """)
        ]

        for (title, body) in trDialogues {
            packs.append(CuratedCorpusPack(
                title: title,
                sourceOrigin: "PFRealTime Native Dialogue Curriculum (TR)",
                license: "CC0-1.0 / Public Domain",
                language: "tr",
                domain: .dialogue,
                text: body
            ))
        }

        // 3. EVERYDAY GENERAL LANGUAGE & NARRATIVE PROSE (EN & TR)
        let generalAndLit: [(String, String, Phase25KnowledgeDomain, String)] = [
            ("Everyday Human Learning and Curiosity", "en", .general, """
            Humans learn from infancy through observation, experimentation, feedback, and social communication. When a child touches a cold windowpane or hears a new word in context, sensory impressions connect with existing expectations. Whenever reality differs from expectation, the brain updates internal connections so future predictions become more accurate. Reading books, asking thoughtful questions, writing summaries, and explaining ideas to others turn fleeting impressions into durable understanding. Clear communication depends on listening carefully to the question being asked and responding directly with relevant, well-organized thoughts.
            """),
            ("Günlük Yaşamda Öğrenme, Dil ve İletişim", "tr", .general, """
            İnsanlar doğumdan itibaren gözlem yaparak, deneyimleyerek, sorular sorarak ve başkalarıyla iletişim kurarak öğrenir. Yeni bir kavramla karşılaşıldığında beyin bu bilgiyi önceki deneyimlerle karşılaştırır ve anlamlı bağlar kurar. Düzenli kitap okumak, not tutmak ve öğrenilen konuyu kendi cümleleriyle anlatmak bilginin kalıcılığını büyük ölçüde artırır. İyi bir iletişim, karşıdaki kişinin ne söylediğini dikkatle dinlemekle ve sorulan soruya açık, anlaşılır, tutarlı bir dille yanıt vermekle başlar. Doğa yürüyüşleri, dengeli beslenme ve yeterli uyku da zihinsel berraklığı koruyan temel alışkanlıklardır.
            """),
            ("Once Upon a Time: The Lantern Maker of Harbor Hill", "en", .literature, """
            Once upon a time, on a quiet hillside overlooking a misty harbor, lived an old lantern maker named Clara. Every evening before dusk, fishermen climbed the stone path to mend their brass lamps and listen to stories of distant coastlines. One winter night a fierce gale extinguished the beacon on the outer breakwater while two small boats were still at sea. Clara gathered every polished reflector in her workshop, aligned them along the ridge, and kindled a steady row of golden flames that pierced the fog until both crews rowed safely home. From that night onward, the townspeople remembered that modest tools guided by calm ingenuity could outshine the darkest storm.
            """),
            ("Bir Zamanlar Anadolu'da: Çınar Ağacı ile Gezgin", "tr", .literature, """
            Bir zamanlar geniş bir ovanın ortasında, dalları gökyüzüne uzanan asırlık bir çınar ağacı vardı. Yaz sıcağında yoldan geçen yolcular bu ağacın serin gölgesinde dinlenir, yanındaki pınardan berrak su içerdi. Genç bir gezgin bir gün pınarın başında yaşlı bir bilgeyle karşılaştı ve bilgelik kazanmanın en kısa yolunu sordu. Bilge, çınarın toprağa derinlemesine yayılan köklerini göstererek hiçbir ulu ağacın bir gecede büyümediğini, sağlam bilginin de sabır, gözlem ve emekle kök saldığını anlattı. Gezgin o günden sonra gittiği her şehirde acele etmeden dinlemeyi ve öğrendiklerini özenle kaydetmeyi ilke edindi.
            """),
            ("Foundations of Mathematics, Arithmetic, and Logical Structure", "en", .mathematics, """
            Mathematics studies patterns, quantities, structures, and logical consequences derived from clear axioms. In arithmetic, addition combines quantities such that 2 + 3 = 5, 7 + 8 = 15, and 12 + 19 = 31, while multiplication represents repeated addition such that 4 * 6 = 24 and 9 * 7 = 63. Subtraction and division invert these operations. In algebra, variables represent unknown or general numbers: if 2x + 5 = 17, subtracting 5 gives 2x = 12, and dividing by 2 yields x = 6. In probability and information theory, probabilities lie between 0 and 1 and sum to 1 across mutually exclusive outcomes, allowing uncertainty to be quantified rigorously in bits or nats.
            """),
            ("Matematiğin Temelleri, Sayılar ve Mantıksal Çıkarım", "tr", .mathematics, """
            Matematik; nicelikleri, geometrik biçimleri, değişim oranlarını ve mantıksal bağıntıları tutarlı kurallar çerçevesinde inceleyen evrensel bir bilimdir. Aritmetikte toplama işlemi miktarları birleştirir: 3 + 4 = 7, 8 + 6 = 14 ve 15 + 25 = 40 sonucunu verir. Çarpma işlemi ise tekrarlı toplamayı ifade eder; örneğin 5 * 7 = 35 ve 6 * 8 = 48 olur. Cebirde bilinmeyen nicelikler harflerle gösterilir: 3x + 4 = 19 denkleminde her iki taraftan 4 çıkarıldığında 3x = 15 bulunur ve üçe bölündüğünde x = 5 elde edilir. Mantıksal çıkarımda öncüller doğruysa ve çıkarım kuralı geçerliyse ulaşılan sonuç da zorunlu olarak doğrudur.
            """),
            ("Principles of Stateful Neural Stream Processing", "en", .scientific, """
            Stateful neural architectures process sequential signals incrementally by maintaining bounded internal memory vectors and associative matrices across time. Multi-timescale decay bands allow rapid phonotactic features to update every byte while slower syntactic and discourse bands preserve context across clauses and paragraphs. Content-addressed matrix memory stores outer-product associations between keys and values so specific facts introduced earlier in a passage can be retrieved selectively when queried later, avoiding quadratic growth in memory consumption.
            """),
            ("Durumlu Sinirsel Akış İşleme ve Çok Ölçekli Hafıza", "tr", .scientific, """
            Durumlu sinirsel mimariler, ardışık veri akışlarını sabit boyutlu içsel bellek vektörleri ve ilişkisel matrisler yardımıyla adım adım işler. Çoklu zaman ölçekli sönümleme bantları sayesinde hızlı bantlar harf ve hece geçişlerini anlık olarak takip ederken, orta ve yavaş bantlar cümle yapısını ve paragraf bağlamını korur. İçerik adreslemeli matris bellek ise anahtar ve değer vektörlerinin dış çarpımını saklayarak metnin önceki bölümlerinde geçen kavramların gerektiğinde seçici biçimde geri çağrılmasına olanak tanır.
            """)
        ]

        for (title, lang, dom, txt) in generalAndLit {
            packs.append(CuratedCorpusPack(
                title: title,
                sourceOrigin: "PFRealTime Native Foundational Library (\(lang.uppercased()))",
                license: "CC0-1.0 / Public Domain",
                language: lang,
                domain: dom,
                text: txt
            ))
        }

        return packs
    }
}
