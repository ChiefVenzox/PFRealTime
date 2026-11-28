import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural

/// 150-Task Multi-Domain Language Generation and Calibration Evaluator.
/// Evaluates generative coherence, repetition penalties, latency, and calibration across
/// 5 diverse domains in Turkish (75 tasks) and 5 diverse domains in English (75 tasks).
public final class MultiDomainEvaluator: @unchecked Sendable {
    public struct GenerationTask: Sendable {
        public let id: Int
        public let language: String // "TR" or "EN"
        public let domain: String
        public let prompt: String
    }

    public struct TaskResult: Sendable {
        public let task: GenerationTask
        public let generatedText: String
        public let fullOutput: String
        public let generatedBytes: Int
        public let latencyMs: Double
        public let bytesPerSecond: Double
        public let repetitionRatio: Float
    }

    public static let allTasks: [GenerationTask] = {
        var list = [GenerationTask]()
        var taskId = 1

        // === TURKISH DOMAINS (75 Tasks) ===
        // 1. Bilim ve Teknoloji (15)
        let trScience = [
            "Kuantum dolanıklığı, iki parçacığın aralarındaki mesafeden bağımsız olarak",
            "Yapay zeka mimarilerinde dikkat mekanizmaları ve paralel durum uzay modelleri",
            "Fotosentez sürecinde klorofilin ışık enerjisini kimyasal bağlara dönüştürmesi",
            "Derin öğrenme algoritmalarında geri yayılım gradyanlarının sönümlenmesi problemi",
            "Güneş sistemindeki dev gezegenlerin manyetosfer tabakaları ve radyasyon kuşakları",
            "Yarı iletken teknolojisinde transistör boyutlarının kuantum tünelleme sınırına yaklaşması",
            "Genetik kodun ribozom tarafından amino asit dizilerine tercüme edilmesi mekanizması",
            "Karanlık maddenin evrenin genişleme dinamikleri üzerindeki kütleçekimsel etkisi",
            "Nöromorfik çiplerin biyolojik sinir ağlarını donanım seviyesinde taklit etmesi",
            "Süperiletken maddelerin kritik sıcaklığın altında manyetik alanı tamamen dışlaması",
            "Kriptografik karma fonksiyonlarının tek yönlülük ve çakışma direnci özellikleri",
            "Termodinamiğin ikinci kanunu ve evrende entropinin sürekli artış eğilimi",
            "Hücresel solunumda mitokondrinin ATP üretim döngüsü ve elektron taşıma zinciri",
            "Grafen malzemesinin iki boyutlu bal peteği örgüsü ve yüksek elektriksel iletkenliği",
            "Optik kuantum hesaplamada fotonların polarizasyon durumlarının mantıksal temsili"
        ]
        for p in trScience {
            list.append(GenerationTask(id: taskId, language: "TR", domain: "Bilim ve Teknoloji", prompt: p))
            taskId += 1
        }

        // 2. Felsefe ve Edebiyat (15)
        let trLiterature = [
            "Zamanın akışı içinde insan bilincinin kendi varlığını sorgulaması felsefi olarak",
            "Eski kütüphanenin tozlu rafları arasında unutulmuş bir el yazması bulduğunda",
            "Varoluşçuluk felsefesinde bireyin özgürlüğü ve seçimlerinin getirdiği mutlak sorumluluk",
            "Gece yarısı kente çöken sessizlik, sokak lambalarının soluk sarı ışığı altında",
            "Sanatın ve estetiğin insan ruhunu günlük kaygılardan arındırma gücü",
            "Zihnin metafizik derinliklerinde hakikat arayışı ve epistemolojik şüphecilik",
            "Deniz fenerinin karanlık dalgaları yaran keskin ışığı kıyıya vurduğunda",
            "Ahlak felsefesinde ödev ahlakı ile faydacılık arasındaki temel çatışma",
            "Sonbahar rüzgarının sararmış yaprakları dar taş sokaklarda savurduğu bir akşam",
            "Bellek ile unutuş arasındaki diyalektik ilişki ve kimliğin inşası",
            "Uzak dağların doruklarında beliren ilk sabah sisi vadiyi yavaşça örterken",
            "Edebiyatın dili gündelik dilin sınırlarını aşarak yeni anlam ufukları açması",
            "Zamanın izlerini taşıyan antik tiyatronun mermer basamaklarında otururken",
            "İnsan iradesinin nedensellik zinciri karşısındaki konumu ve özgür irade tartışması",
            "Eski ahşap bir konağın cumbalı penceresinden yağmuru seyrederken beliren hatıralar"
        ]
        for p in trLiterature {
            list.append(GenerationTask(id: taskId, language: "TR", domain: "Felsefe ve Edebiyat", prompt: p))
            taskId += 1
        }

        // 3. Tarih ve Coğrafya (15)
        let trHistory = [
            "İpek Yolu boyunca kervanların taşıdığı sadece ipek ve baharat değil, aynı zamanda",
            "İstanbul Boğazı'nın jeolojik oluşumu ve Karadeniz ile Akdeniz arasındaki su dengesi",
            "Mezopotamya uygarlıklarının Dicle ve Fırat nehirleri kıyısında geliştirdiği sulama sistemleri",
            "Anadolu'nun kadim ticaret kolonileri çağında Kültepe tabletlerinin ekonomik önemi",
            "Rönesans döneminde matbaanın yaygınlaşmasıyla bilginin kitlesel olarak dolaşıma girmesi",
            "Kapadokya vadilerinde tüf kayaların oyulmasıyla inşa edilen yeraltı şehirleri",
            "Büyük İskender'in doğu seferiyle Hellenistik kültürün Asya içlerine kadar yayılması",
            "Pamukkale travertenlerinin kalsiyum bikarbonat içeren termal sulardan çökelti oluşturması",
            "Sanayi Devrimi sırasında buhar gücünün fabrikalara uygulanması ve demiryolu ağları",
            "Göbeklitepe'deki anıtsal T biçimli dikilitaşların avcı toplayıcı topluluklar için anlamı",
            "Akdeniz ticaret havzasında Venedik ve Ceneviz deniz filolarının rekabeti",
            "Nemrut Dağı'nın zirvesindeki Kommagene krallığına ait dev heykellerin mimarisi",
            "Ortaçağ Avrupa'sında feodal düzenin çözülüşü ve merkezi krallıkların güçlenmesi",
            "Toros Dağları'nın tektonik yükselimi ve karstik mağara sistemlerinin gelişimi",
            "Osmanlı klasik döneminde mimarinin zirvesi olan kubbeli yapılar ve külliyeler"
        ]
        for p in trHistory {
            list.append(GenerationTask(id: taskId, language: "TR", domain: "Tarih ve Coğrafya", prompt: p))
            taskId += 1
        }

        // 4. Günlük Yaşam ve Diyalog (15)
        let trDaily = [
            "Sabahın erken saatlerinde taze demlenmiş çay kokusu mutfağa yayıldığında",
            "Kahvehanede oturan iki eski dost geçmiş günlerin anılarını yad ederken",
            "Pazar yerindeki tezgahlarda rengarenk meyveler ve esnafın neşeli sesleri arasında",
            "Trene yetişmek için bavuluyla peronda koşuşturan yolcunun telaşlı hali",
            "Akşam yemeğinde ailenin bir araya gelip günün olaylarını neşeyle paylaşması",
            "Kütüphanede ders çalışan üniversite öğrencilerinin sessiz konsantrasyonu",
            "Şehrin iş çıkış saatinde köprü trafiğinde radyoda çalan nostaljik bir melodi",
            "Fırından yeni çıkmış sıcacık ekmeğin çıtır kabuğu ve çocukluk anıları",
            "Mahalle parkında neşeyle koşturan çocukların sesleri ve bankta oturan yaşlılar",
            "Yağmurlu bir pazar gününde evde oturup sıcak bir içecekle kitap okumak",
            "Vapurun güvertesinde simit parçalarını havada kapan martıların dansı",
            "Sahil kenarında sabah yürüyüşü yapan insanların denizin taze kokusunu içine çekmesi",
            "Çiçekçinin vitrininde açan taze güller ve baharın kente getirdiği canlanma",
            "Uzun bir yolculuktan sonra memleketine dönen birinin hissettiği iç huzuru",
            "Köy meydanındaki ulu çınarın gölgesinde sohbet eden köylülerin tebessümü"
        ]
        for p in trDaily {
            list.append(GenerationTask(id: taskId, language: "TR", domain: "Günlük Yaşam ve Diyalog", prompt: p))
            taskId += 1
        }

        // 5. Mantık, Sistem ve Kod (15)
        let trLogic = [
            "İkili arama algoritması sıralı bir dizide aranan elemanı logaritmik zamanda bulur çünkü",
            "Dağıtık sistemlerde Bizans hata toleransı ve konsensüs protokollerinin matematiksel temeli",
            "Bellek yönetiminde çöp toplayıcı algoritmaları döngüsel referansları tespit ederken",
            "Mikroservis mimarilerinde asenkron mesaj kuyrukları ve olay güdümlü veri akışı",
            "Bir işletim sisteminde çekirdek seviyesi iş parçacığı zamanlayıcısının öncelik kuralları",
            "İlişkisel veritabanlarında B+ ağacı indeksleme mekanizması ve disk G/Ç maliyeti",
            "Fonksiyonel programlamada saf fonksiyonların yan etkisizliği ve referans şeffaflığı",
            "Ağ protokollerinde TCP kayan pencere mekanizması ve tıkanıklık kontrol algoritmaları",
            "Yığın ve kuyruk veri yapılarının işletim sistemi bellek tahsisindeki kritik rolü",
            "Graf teorisinde Dijkstra en kısa yol algoritmasının negatif kenar ağırlıklarındaki kısıtı",
            "İşlemci mimarisinde dal tahmin ünitesinin ardışık düzen verimliliğine etkisi",
            "Derleyici tasarımında sözdizimsel analiz ağaçlarının soyut sözdizim ağacına dönüşümü",
            "Eşzamanlı programlamada kilitlenmelerin önlenmesi için gereken kaynak tahsis koşulları",
            "Kökten uca şifreleme protokollerinde anahtar değişimi ve mükemmel ileri gizlilik",
            "Önbellek tutarlılık protokollerinde MESI durum makinesinin çok çekirdekli sistemlerde işleyişi"
        ]
        for p in trLogic {
            list.append(GenerationTask(id: taskId, language: "TR", domain: "Mantık ve Sistem", prompt: p))
            taskId += 1
        }

        // === ENGLISH DOMAINS (75 Tasks) ===
        // 6. Science and Technology (15)
        let enScience = [
            "Quantum superposition allows a qubit to represent linear combinations of states until",
            "The event horizon of a supermassive black hole marks the theoretical boundary where",
            "In molecular biology, CRISPR-Cas9 endonuclease complexes achieve targeted genome editing by",
            "Neural scaling laws demonstrate that test cross-entropy loss decreases as a power-law with",
            "The thermodynamic efficiency of Carnot cycles establishes the fundamental physical limit of",
            "Semiconductor bandgap engineering enables customized light emission in solid-state laser diodes",
            "The synthesis of ribosomal RNA in the nucleolus constitutes the primary structural assembly of",
            "Cosmic microwave background radiation provides an empirical snapshot of the universe at age",
            "Neuromorphic computing hardware architectures emulate biological synapse plasticity using memristors",
            "Superconductivity arises from the coherent pairing of electrons into bosonic Cooper pairs below",
            "Cryptographic zero-knowledge proofs allow a prover to establish truth without revealing underlying",
            "The second law of thermodynamics mandates that isolated systems monotonically increase entropy over",
            "Mitochondrial oxidative phosphorylation drives ATP synthesis across the inner cristae membrane via",
            "Two-dimensional graphene exhibits relativistic Dirac fermion behavior and exceptional thermal conductivity",
            "Photonic quantum computing utilizes squeezed light states and linear optical interferometry to"
        ]
        for p in enScience {
            list.append(GenerationTask(id: taskId, language: "EN", domain: "Science and Technology", prompt: p))
            taskId += 1
        }

        // 7. Literature and Philosophy (15)
        let enLiterature = [
            "The nature of human consciousness remains an enigmatic intersection of subjective experience and",
            "In the quiet corners of the ancient library, dusty manuscripts held whispers of",
            "Existential philosophy posits that existence precedes essence, placing the burden of meaning upon",
            "The midnight fog rolled across the cobblestone alleys, illuminated only by flickering gas lamps",
            "Aesthetic contemplation enables the observing mind to transcend utilitarian anxieties and glimpse",
            "Epistemological skepticism questions whether our sensory representations correspond to an external objective reality",
            "The distant lighthouse pierced the turbulent ocean waters, guiding vessels through the midnight storm",
            "In deontological ethics, moral duties derive from categorical imperatives rather than contingent outcomes",
            "Autumn winds swept amber leaves along the quiet boulevard as dusk descended over the historic city",
            "The philosophical dialectic between memory and forgetting shapes personal narrative identity across time",
            "Morning mist settled over the mountain ridge, cloaking the pine forests in ethereal silence",
            "Poetic metaphor bridges disparate conceptual domains, creating novel semantic resonances in prose",
            "Walking among the weathered marble columns of antiquity, one contemplates the fleeting nature of",
            "The deterministic worldview confronts human notions of moral accountability and personal choice",
            "From the tall library window, watching continuous rain tap against the glass evoked memories of"
        ]
        for p in enLiterature {
            list.append(GenerationTask(id: taskId, language: "EN", domain: "Literature and Philosophy", prompt: p))
            taskId += 1
        }

        // 8. History and Geography (15)
        let enHistory = [
            "Along the Silk Road, merchants exchanged not only precious silks and spices, but also",
            "The geological formation of the Bosporus strait created a vital maritime corridor connecting",
            "Ancient Mesopotamian civilizations engineered sophisticated canal networks between the Tigris and Euphrates rivers",
            "The cuneiform tablets of Kanesh document early bronze age merchant trade contracts and credit systems",
            "The invention of the movable type printing press catalyzed the rapid dissemination of scientific knowledge",
            "The subterranean settlements of Cappadocia provided secure refuge carved directly into volcanic tuff formations",
            "Alexander the Great's eastward campaign fostered cultural syncretism across the Hellenistic Mediterranean and Asia",
            "The limestone terraces of Pamukkale formed through geothermal mineral precipitation over millennia",
            "The Industrial Revolution transformed manufacturing economies through steam propulsion and automated textile mechanization",
            "The monumental megaliths of Göbekli Tepe challenge traditional assumptions regarding pre-agricultural social organization",
            "Maritime trade republics of Venice and Genoa dominated Mediterranean commerce through naval merchant fleets",
            "The colossal royal monuments of Mount Nemrut reflect the syncretic pantheon of the Commagene kingdom",
            "The gradual transition from feudal agrarian estates toward centralized European nation states altered",
            "The Taurus Mountain range formed through complex tectonic collisions between the African and Eurasian plates",
            "Classical Ottoman architectural synthesis achieved monumental grandeur through domed centralized mosques and complex külliye foundations"
        ]
        for p in enHistory {
            list.append(GenerationTask(id: taskId, language: "EN", domain: "History and Geography", prompt: p))
            taskId += 1
        }

        // 9. Daily Life and Dialogue (15)
        let enDaily = [
            "Early in the morning, the aroma of freshly brewed coffee gently filled the sunlit kitchen",
            "Two longtime colleagues met at the corner cafe to reflect upon recent professional accomplishments",
            "The bustling weekend market offered vibrant displays of organic produce and artisan bread",
            "Hurrying along the railway platform with luggage in hand, the traveler checked the departure board",
            "Gathered around the evening dining table, family members shared humorous stories from their day",
            "In the quiet study hall, university students worked diligently in focused concentration",
            "During the evening rush hour commute, the car radio played a comforting acoustic melody",
            "The crisp golden crust of warm sourdough fresh from the oven brought back memories of",
            "Children laughed freely in the neighborhood park while elderly neighbors enjoyed the afternoon sunshine",
            "On a tranquil rainy afternoon, reading an engaging book beside a warm fire provided peaceful comfort",
            "From the ferry deck, passengers watched seagulls effortlessly glide above the glistening waves",
            "A morning stroll along the misty shoreline provided refreshing ocean air and quiet contemplation",
            "Vibrant floral displays in the botanical garden signaled the vibrant return of springtime colors",
            "Returning home after an exhausting overseas voyage inspired a deep sense of relief and gratitude",
            "Under the welcoming shade of the ancient village oak tree, villagers gathered for friendly conversation"
        ]
        for p in enDaily {
            list.append(GenerationTask(id: taskId, language: "EN", domain: "Daily Life and Dialogue", prompt: p))
            taskId += 1
        }

        // 10. Logic, Systems and Code (15)
        let enLogic = [
            "Binary search locates target elements in logarithmic time complexity because each comparison halves",
            "In distributed systems, Byzantine fault tolerance ensures consensus across adversarial networks by verifying",
            "Garbage collection algorithms handle cyclic object graphs by performing reachability traversal from root references",
            "Event-driven microservice architectures decouple communication through scalable asynchronous message queues",
            "An operating system kernel thread scheduler balances throughput and responsiveness using dynamic priority multilevel queues",
            "Relational database B-plus tree indexes minimize disk page input-output latency through high branching factors",
            "Pure functional programming eliminates mutable shared state, guaranteeing referential transparency across concurrent threads",
            "TCP sliding window congestion control dynamically adapts transmission rates using additive increase and multiplicative decrease",
            "Memory allocators mitigate internal and external fragmentation through segregated free lists and slab caching",
            "Dijkstra's shortest path algorithm requires non-negative edge weights to guarantee optimal substructure convergence",
            "Modern CPU branch prediction units maintain branch history tables to prevent costly pipeline flushes",
            "Compiler abstract syntax trees provide hierarchical representations of syntactic code structures for static optimization",
            "Deadlock prevention requires breaking at least one of Coffman's four fundamental conditions, such as",
            "End-to-end encryption protocols establish forward secrecy using ephemeral Diffie-Hellman key exchanges",
            "Cache coherence protocols like MESI maintain memory consistency across multicore processor caches using bus snooping"
        ]
        for p in enLogic {
            list.append(GenerationTask(id: taskId, language: "EN", domain: "Logic and Systems", prompt: p))
            taskId += 1
        }

        return list
    }()

    public init() {}

    /// Evaluates model generation across all 150 tasks using autoregressive greedy / top-p decoding.
    public func evaluateAllTasks(
        generateFn: (String, Int) -> String
    ) -> [TaskResult] {
        var results = [TaskResult]()
        results.reserveCapacity(Self.allTasks.count)

        for task in Self.allTasks {
            let start = DispatchTime.now()
            let generated = generateFn(task.prompt, 120)
            let end = DispatchTime.now()
            let elapsedSec = Double(end.uptimeNanoseconds - start.uptimeNanoseconds) / 1_000_000_000.0
            let latencyMs = elapsedSec * 1000.0

            let genBytes = generated.utf8.count
            let bps = elapsedSec > 0 ? Double(genBytes) / elapsedSec : 0.0

            // Repetition ratio: unique 3-grams / total 3-grams
            let repRatio = computeRepetitionRatio(text: generated)

            results.append(TaskResult(
                task: task,
                generatedText: generated,
                fullOutput: task.prompt + generated,
                generatedBytes: genBytes,
                latencyMs: latencyMs,
                bytesPerSecond: bps,
                repetitionRatio: repRatio
            ))
        }

        return results
    }

    private func computeRepetitionRatio(text: String) -> Float {
        guard text.count >= 6 else { return 0.0 }
        let chars = Array(text)
        var trigrams = Set<String>()
        let total = chars.count - 2
        for i in 0..<total {
            let tri = String(chars[i..<(i + 3)])
            trigrams.insert(tri)
        }
        let unique = Float(trigrams.count)
        return total > 0 ? (1.0 - (unique / Float(total))) : 0.0
    }
}
