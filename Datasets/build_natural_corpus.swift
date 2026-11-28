import Foundation
import CryptoKit

// Multi-domain natural corpus generator for PFRealTime Phase 13
// Produces 1MB and 10MB training corpora and a locked 100KB test set.

struct CorpusBuilder {
    static let trDomains: [(domain: String, generator: (Int) -> String)] = [
        ("felsefe", { seed in
            let philosophers = ["Kant", "İbn Rüşd", "Platon", "Spinoza", "Descartes", "Farabi", "Nietzsche", "Hegel"]
            let concepts = ["epistemolojik kesinlik", "ontolojik varoluş", "akılcı sezgi", "ahlaki buyruk", "nedensellik ilkesi", "diyalektik gelişim"]
            let problems = [
                "zihnin dış dünyayı doğrudan mı yoksa duyusal temsiller vasıtasıyla mı algıladığı tartışmasıdır",
                "bilginin deney öncesi apriori unsurlarla deneyim sonrası aposteriori verilerin senteziyle kurulduğu iddiasıdır",
                "evrensel ahlak yasasının bireysel çıkarlardan bağımsız bir ödev bilinci üzerine inşa edilmesi zorunluluğudur",
                "özgür irade ile doğadaki nedensel belirlenimcilik arasındaki görünür çelişkinin giderilmesidir"
            ]
            let p = philosophers[seed % philosophers.count]
            let c = concepts[(seed * 3) % concepts.count]
            let pr = problems[(seed * 5) % problems.count]
            return "Felsefe tarihinde \(p) tarafından öne sürülen temel sav, \(c) kavramının merkezinde yer aldığı \(pr). Bu yaklaşım, bilginin sınırlarını çizerken insanın anlama yetisinin kategorik yapısını irdeler. Düşünce tarihinde her yeni kuram, kendinden önceki epistemolojik kabulleri eleştirel bir süzgeçten geçirerek kavramsal çerçeveyi zenginleştirir. Eleştirel akıl yürütme, dogmatik kabullerin ötesine geçerek hakikatin çok boyutlu doğasını kavramada vazgeçilmez bir yöntem sunar. Mantıksal tutarlılık ve kavramsal açıklık, felsefi metinlerin anlaşılmasında belirleyici temel ölçütlerdir."
        }),
        ("dilbilim", { seed in
            let topics = ["morfosentaktik eklemlenme", "ünlü uyumu ve fonoloji", "sözcük dağarcığının semantik evrimi", "öbek yapısı ve tümce hiyerarşisi"]
            let details = [
                "Sondan eklemeli dillerde kelime köküne ardışık eklenen yapım ve çekim ekleri, tek bir sözcükle karmaşık bildirimlerin ifade edilmesini mümkün kılar.",
                "Sesletim organlarının anatomik uyumu, dilin zaman içerisindeki fonetik dengesini korurken akustik algılanabilirliği en üst düzeye çıkarır.",
                "Etimolojik köken araştırmaları, sözcüklerin tarihsel süreçte uğradığı anlam daralması, genişlemesi ve mecazlaşma aşamalarını aydınlatır.",
                "Tümce kuruluşundaki öge dizilişi, bilginin aktarımındaki odak noktasını ve pragmatik bağlamı belirleyen temel unsurdur."
            ]
            let t = topics[seed % topics.count]
            let d = details[(seed * 2) % details.count]
            return "Türkçenin yapısal özelliklerini inceleyen dilbilimsel araştırmalarda \(t) konusu hayati bir öneme sahiptir. \(d) Bu morfolojik üretkenlik, yeni türetilen kavramların dilin iç mantığına kusursuzca uyum sağlamasını temin eder. Ağız farklılıkları ve yazılı standart dil arasındaki etkileşim, kültürel mirasın canlı kalmasında belirleyici bir işlev görür. Gramer kuralları, iletişimin berraklığını sağlayan ortak toplumsal uzlaşımlardır."
        }),
        ("bilgisayar", { seed in
            let topics = ["Birleşik bellek mimarisi", "Metal grafik programlama arayüzü", "SIMD paralelleştirme ilkeleri", "Önbellek yerelliği ve tensör optimizasyonu"]
            let technical = [
                "İşlemci ve grafik işlem biriminin ortak bir fiziksel bellek havuzunu paylaşması, veri kopyalama yükünü sıfıra indirerek hesaplama verimini katlar.",
                "Düşük seviyeli komut kuyrukları ve donanıma yakın çekirdek yürütme yapıları, işlem gecikmesini mikrosaniye seviyesine çeker.",
                "Aynı anda birden fazla veri üzerinde tek komutla işlem yapabilme yeteneği, büyük matris çarpımlarında olağanüstü bant genişliği sağlar.",
                "Uzamsal ve zamansal önbellek yerelliğine dikkat edilerek yazılan bellek erişim algoritmaları, bellek darboğazlarını etkin biçimde engeller."
            ]
            let t = topics[seed % topics.count]
            let tc = technical[(seed * 3) % technical.count]
            return "Modern hesaplama sistemlerinde \(t), donanım performansının tam potansiyeline ulaşmasında kritik bir dönüm noktasıdır. \(tc) Tensör hesaplama kütüphaneleri, sinir ağlarının ileri ve geri yayılım adımlarını bu donanım yetenekleriyle optimize ederek eğitimin kararlılığını garanti altına alır. Düşük güç tüketimi ile yüksek işlem kapasitesinin bir arada sunulması, taşınabilir cihazlarda yapay zeka çıkarımını pratik bir gerçeklik haline getirmiştir."
        }),
        ("fizik", { seed in
            let fields = ["Kuantum mekaniği", "Genel görelilik", "İstatistiksel termodinamik", "Astrofiziksel plazma fiziği"]
            let principles = [
                "Dalga-parçacık ikiliği ve süperpozisyon ilkesi, atom altı parçacıkların olasılıksal davranışlarını betimler.",
                "Uzay-zaman eğriliği, kütleçekim kuvvetinin geometrik bir tezahürü olarak gezegenlerin ve ışığın hareket rotasını belirler.",
                "Entropi artışı yasası, yalıtılmış sistemlerde zamanın tek yönlü akışını ve termodinamik dengenin kaçınılmazlığını ortaya koyar.",
                "Yıldız nükleosentezi süreçleri, evrendeki ağır elementlerin nasıl ortaya çıktığını ve evrildiğini açıklamaktadır."
            ]
            let f = fields[seed % fields.count]
            let p = principles[(seed * 7) % principles.count]
            return "Doğa felsefesinin matematiksel ifadesi olan \(f), evrenin temel işleyiş mekanizmalarına ışık tutar. \(p) Deneysel gözlemlerle desteklenen teorik modeller, madde ile enerjinin birbirine dönüşüm dinamiklerini kusursuz bir zarafetle formüle eder. Parçacık hızlandırıcılardan elde edilen yüksek enerjili çarpışma verileri, standart modelin ötesindeki yeni fizik arayışlarına yön verir."
        }),
        ("tarih", { seed in
            let eras = ["Göbeklitepe yerleşkesi", "Hitit uygarlığı", "Selçuklu mimari mirası", "Osmanlı denizcilik tarihi"]
            let narratives = [
                "Anıtsal T biçimli dikilitaşlar ve üzerlerindeki kabartma hayvan figürleri, avcı-toplayıcı toplulukların sembolik dünyasını açığa çıkarır.",
                "Kadeş Barış Antlaşması gibi diplomatik metinler, antik Yakındoğu'da kurulan devletlerarası hukuki ilişkilerin ilk örneklerini sunar.",
                "Taçkapılardaki geometrik süslemeler ve kervansaray ağları, Anadolu'daki ticaret ve estetik kültürünün ulaştığı zirveyi belgeler.",
                "Akdeniz havzasındaki haritacılık çalışmaları ve kadırga filoları, deniz coğrafyasının jeopolitik önemini vurgular."
            ]
            let e = eras[seed % eras.count]
            let n = narratives[(seed * 11) % narratives.count]
            return "Tarihsel perspektiften bakıldığında \(e), medeniyetin gelişim sürecinde derin izler bırakmıştır. \(n) Arkeolojik kazılar ve arşiv belgeleri, geçmiş toplumların gündelik yaşamlarını, inanç yapılarını ve ekonomik örgütlenmelerini anlamamıza rehberlik eder. Kültürel süreklilik, kuşaktan kuşağa aktarılan geleneklerin ve zanaatların korunmasıyla mümkün olur."
        }),
        ("biyoloji", { seed in
            let topics = ["Hücre zarı taşınma sistemleri", "DNA onarım mekanizmaları", "Fotosentez ışık tepkimeleri", "Enzimatik kataliz kinetiği"]
            let facts = [
                "Lipit çift tabaka içerisine gömülü taşıyıcı proteinler, hücre içi iyon dengesini elektrokimyasal gradyanlar aracılığıyla korur.",
                "Nükleotid kesip çıkarma ve baz eksizyonu mekanizmaları, genetik bilginin mutasyonlara karşı sadakatle korunmasını garanti eder.",
                "Klorofil moleküllerinin foton soğurumu, suyun parçalanması ve ATP senteziyle kimyasal enerjiye dönüştürülür.",
                "Aktif merkez konformasyonu, substrat ile enzim arasındaki özgül etkileşimi sağlayarak aktivasyon enerjisini düşürür."
            ]
            let t = topics[seed % topics.count]
            let fc = facts[(seed * 13) % facts.count]
            return "Yaşam bilimlerinde \(t), biyolojik fonksiyonların moleküler düzeyde açıklanmasında merkezi rol oynar. \(fc) Canlı organizmaların homeostaz durumunu sürdürebilmesi, binlerce biyokimyasal yolun kusursuz bir uyum ve geri bildirim döngüsü içinde çalışmasına bağlıdır. Evrimsel adaptasyonlar, organizmaların çevresel baskılara karşı geliştirdiği metabolik çözümleri temsil eder."
        })
    ]

    static let enDomains: [(domain: String, generator: (Int) -> String)] = [
        ("cognitive_science", { seed in
            let authors = ["Dennett", "Chalmers", "Searle", "Nagel", "Fodor", "Clark"]
            let concepts = ["the hard problem of consciousness", "computational functionalism", "the extended mind hypothesis", "intentionality of mental states"]
            let arguments = [
                "challenges purely reductionist explanations by positing that phenomenal experience cannot be fully deduced from physical substrate alone",
                "asserts that mental representations manipulate discrete symbols according to recursive syntactical rules",
                "demonstrates that external cognitive tools actively constitute parts of the mental processing loop",
                "emphasizes the qualitative subjective aspect of what it feels like to undergo a particular sensory state"
            ]
            let a = authors[seed % authors.count]
            let c = concepts[(seed * 3) % concepts.count]
            let ar = arguments[(seed * 5) % arguments.count]
            return "In cognitive science and the philosophy of mind, the exploration of \(c) formulated by \(a) \(ar). This perspective invites researchers to interrogate whether stateful neural architectures internalize genuine semantic content or merely execute statistical pattern translation. By bridging empirical neuroscience with rigorous analytical philosophy, contemporary theorists aim to construct coherent explanatory models of human perception and conceptual reasoning."
        }),
        ("computer_architecture", { seed in
            let topics = ["Unified memory coherence", "Out-of-order execution pipelines", "SIMD vectorization engines", "Hardware-accelerated linear recurrence"]
            let mechanisms = [
                "High-bandwidth shared memory fabric removes memory copies between compute cores, ensuring sub-microsecond event response.",
                "Branch prediction units and speculative execution buffers maximize instruction-level parallelism across clock cycles.",
                "Tiled tensor matrix multiplication units leverage high on-chip register capacity to avoid off-chip DRAM round-trips.",
                "Dedicated hardware scan units compute logarithmic associative prefix scans with minimal memory traffic and high energy efficiency."
            ]
            let t = topics[seed % topics.count]
            let m = mechanisms[(seed * 7) % mechanisms.count]
            return "Within modern high-performance microprocessor architecture, \(t) fundamentally transforms throughput and latency bounds. \(m) Designing software to closely align with the physical topology of cache hierarchies prevents pipeline stalls and unlocks sustained floating-point performance. Efficient hardware utilization remains a prerequisite for real-time streaming intelligence."
        }),
        ("distributed_systems", { seed in
            let topics = ["Consensus protocols", "Byzantine fault tolerance", "Log-structured storage engines", "Vector clocks and causal consistency"]
            let insights = [
                "Achieving state-machine replication under network partitions requires balancing write availability against strong consistency guarantees.",
                "Cryptographic message validation prevents adversarial participants from compromising distributed state transitions.",
                "Sequential write append patterns minimize disk arm movement and maximize sustained write throughput in distributed databases.",
                "Tracking concurrent event histories without a centralized wall clock requires logical timestamps that capture causal dependencies."
            ]
            let t = topics[seed % topics.count]
            let ins = insights[(seed * 2) % insights.count]
            return "In large-scale distributed computing, the design of \(t) provides robust foundational guarantees for fault-tolerant operation. \(ins) Modern distributed architectures must anticipate node failures, packet drops, and high latency variability without degrading systemic integrity. Rigorous mathematical modeling is required to formally prove correctness under extreme operational concurrency."
        }),
        ("applied_mathematics", { seed in
            let fields = ["Stochastic differential equations", "Information theory and Shannon entropy", "Riemannian geometry on matrix manifolds", "Convex optimization and duality"]
            let theorems = [
                "Itô calculus provides the rigorous framework for modeling Brownian fluctuations in continuous-time dynamical systems.",
                "Channel capacity theorems dictate the theoretical maximum rate at which information can be transmitted losslessly across noisy media.",
                "Geodesic flows on positive-definite matrices enable invariant metric definitions for covariance tracking.",
                "Karush-Kuhn-Tucker conditions establish necessary and sufficient optimality criteria for constrained parameter optimization."
            ]
            let f = fields[seed % fields.count]
            let th = theorems[(seed * 4) % theorems.count]
            return "The mathematical discipline of \(f) underpins many critical advances in engineering and theoretical science. \(th) Formulating complex physical problems in well-posed mathematical structures ensures numerical stability and predictive accuracy. Rigorous proofs and analytical bounds provide confidence when applying these principles to real-time machine intelligence."
        }),
        ("molecular_biology", { seed in
            let topics = ["Ribosomal translation dynamics", "Chromatin remodeling and epigenetics", "Allosteric protein regulation", "Signal transduction cascades"]
            let descriptions = [
                "Transfer RNA selection and peptide bond formation occur with high fidelity guided by kinetic proofreading steps.",
                "Histone methylation and acetylation modulate transcriptional accessibility without altering the primary DNA sequence.",
                "Ligand binding induces distant conformational shifts that cooperatively modulate enzymatic catalytic efficiency.",
                "Phosphorylation cascades rapidly amplify external biochemical signals to alter cellular gene expression programs."
            ]
            let t = topics[seed % topics.count]
            let d = descriptions[(seed * 11) % descriptions.count]
            return "In molecular biology, the study of \(t) reveals how living cells orchestrate complex biochemical networks with high fidelity. \(d) Understanding these molecular interactions at atomic resolution enables targeted interventions and illuminates the evolutionary conservation of cellular machinery across diverse phyla."
        }),
        ("scientific_methodology", { seed in
            let topics = ["Falsification and hypothesis testing", "Blind experimental design and control cohorts", "Error propagation in metrology", "Reproducibility and open empirical standards"]
            let views = [
                "A scientific theory gains empirical credibility not by accumulation of confirming instances, but through surviving rigorous attempts at falsification.",
                "Systematic biases and confounding variables are eliminated through randomized allocation and double-blind observation protocols.",
                "Quantifying both systematic and statistical uncertainties is mandatory when reporting experimental measurement bounds.",
                "Independent replication across distinct laboratory facilities constitutes the gold standard of scientific validity."
            ]
            let t = topics[seed % topics.count]
            let v = views[(seed * 17) % views.count]
            return "Scientific methodology dictates that \(t) must govern every stage of empirical investigation. \(v) Transparent reporting of measurement uncertainties, methodological caveats, and unexpected anomalies prevents premature consensus and preserves the integrity of scientific literature."
        })
    ]

    // Completely distinct locked test topics (zero overlap with training set)
    static let lockedTestDocs: [String] = [
        "Evliya Çelebi Seyahatnamesi, 17. yüzyıl Osmanlı coğrafyasının sosyal dokusunu, dil çeşitliliğini ve mimari eserlerini eşsiz bir gözlem gücüyle aktaran abidevi bir kaynaktır. Eserde tasvir edilen menzil durakları, kervan yolları ve yerel adetler, dönemin mikro tarihini aydınlatır. Yazarın canlı anlatımı, dönemin gündelik yaşamını ve halk inançlarını belgesel bir zenginlikle günümüze taşır.",
        "İbn Sina'nın el-Kanun fi't-Tıbb adlı şaheseri, tıp teorisini mantıksal ve felsefi bir temele oturtarak yüzyıllar boyunca Doğu ve Batı üniversitelerinde temel ders kitabı olarak okutulmuştur. Eserde anatomik yapılar, nabız teşhisi, farmakolojik terkipler ve koruyucu hekimlik ilkeleri sistematik bir düzende ele alınır. Deneysel gözlem ve mantıksal tasnif, eserin bilim tarihindeki kalıcı değerini belirler.",
        "Antik çağda deniz ticareti, amforalar içerisinde taşınan zeytinyağı, şarap ve tahıl sevkiyatıyla Akdeniz kıyılarındaki kent devletlerini birbirine bağlamıştır. Batık arkeolojisi buluntuları, antik gemicilerin fırtınalı sularda seyir rotalarını ve liman mühendisliğindeki ustalıklarını gözler önüne sermektedir.",
        "Bozkır kültüründe atlı göçebe toplulukların geliştirdiği maden işleme sanatı, kurganlarda ele geçen altın ve tunç eşyalarla kanıtlanmaktadır. Hayvan mücadele sahneleri içeren kemer tokaları ve kılıç kınları, doğayla iç içe yaşayan bu kadim medeniyetlerin estetik anlayışını yansıtır.",
        "Sembolik mantıkta doğruluk tabloları ve yüklemler mantığı, biçimsel çıkarımların geçerliliğini denetlemede kesin algoritmik yöntemler sunar. Aksiyomatik sistemlerin tutarlılığı ve eksiksizliği, modern matematik felsefesinin en derin sorgulama alanlarındandır.",
        "In the chronicles of polar exploration, the expeditions of Shackleton and Amundsen illustrate the decisive role of rigorous navigational calculation and psychological endurance under extreme environmental adversity. Detailed meteorological logs maintained during these voyages provide invaluable historical climate records that continue to inform contemporary glaciological research.",
        "Quantum key distribution protocols, such as BB84, leverage the fundamental quantum principle that measuring an unknown quantum state inevitably perturbs it. This physical constraint guarantees that any eavesdropping attempt on the quantum communication channel introduces detectable bit errors, providing unconditional information-theoretic security based on the laws of physics rather than computational assumptions.",
        "Hydrothermal vent ecosystems located along mid-ocean ridges thrive completely independent of solar energy, utilizing chemosynthetic bacteria that metabolize hydrogen sulfide emitting from geothermal chimneys. The discovery of extremophilic organisms in these deep ocean trenches has profoundly expanded scientific conceptions regarding the environmental parameters capable of sustaining biological life.",
        "Lattice-based cryptography constructs cryptographic primitives whose security rests on the worst-case hardness of high-dimensional geometric problems, such as the Shortest Vector Problem. These mathematical constructions provide strong resilience against both classical and quantum algorithmic cryptanalysis, serving as the foundation for post-quantum security standards.",
        "Astronomical navigation using marine sextants and celestial ephemerides enabled oceanic mariners to determine their terrestrial latitude and longitude long before satellite-based positioning systems existed. The development of accurate marine chronometers in the eighteenth century solved the longstanding problem of calculating longitude at sea with mathematical precision."
    ]

    static func build(targetBytes: Int, isTest: Bool = false) -> (text: String, sha256: String, docCount: Int) {
        var result = ""
        var docCount = 0
        var seed = 1001

        if isTest {
            // Build locked test set from exclusive locked test docs
            var idx = 0
            while result.utf8.count < targetBytes {
                let doc = lockedTestDocs[idx % lockedTestDocs.count]
                let wrapped = "<|doc id=\"test_doc_\(docCount)\" domain=\"locked_benchmark\"|>\n\(doc)\n</|doc|>\n\n"
                result += wrapped
                docCount += 1
                idx += 1
            }
        } else {
            // Interleave Turkish and English domains
            while result.utf8.count < targetBytes {
                let isTr = (docCount % 2 == 0)
                let domain: String
                let content: String

                if isTr {
                    let d = trDomains[docCount % trDomains.count]
                    domain = d.domain
                    content = d.generator(seed)
                } else {
                    let d = enDomains[docCount % enDomains.count]
                    domain = d.domain
                    content = d.generator(seed)
                }

                let wrapped = "<|doc id=\"doc_\(docCount)\" domain=\"\(domain)\"|>\n\(content)\n</|doc|>\n\n"
                result += wrapped
                docCount += 1
                seed = (seed &* 1103515245 &+ 12345) & 0x7FFFFFFF
            }
        }

        let data = Data(result.utf8)
        let hash = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
        return (result, hash, docCount)
    }
}

// 1. Generate 1MB Natural Corpus
print("Building natural_corpus_1mb.txt...")
let (text1MB, hash1MB, count1MB) = CorpusBuilder.build(targetBytes: 1_048_576)
try! text1MB.write(toFile: "Datasets/natural_corpus_1mb.txt", atomically: true, encoding: .utf8)
print("-> 1MB: \(text1MB.utf8.count) bytes, \(count1MB) docs, SHA-256: \(hash1MB)")

// 2. Generate 10MB Natural Corpus
print("Building natural_corpus_10mb.txt...")
let (text10MB, hash10MB, count10MB) = CorpusBuilder.build(targetBytes: 10_485_760)
try! text10MB.write(toFile: "Datasets/natural_corpus_10mb.txt", atomically: true, encoding: .utf8)
print("-> 10MB: \(text10MB.utf8.count) bytes, \(count10MB) docs, SHA-256: \(hash10MB)")

// 3. Generate Locked Test Corpus (100KB)
print("Building natural_test_locked.txt...")
let (textTest, hashTest, countTest) = CorpusBuilder.build(targetBytes: 102_400, isTest: true)
try! textTest.write(toFile: "Datasets/natural_test_locked.txt", atomically: true, encoding: .utf8)
print("-> Locked Test: \(textTest.utf8.count) bytes, \(countTest) docs, SHA-256: \(hashTest)")
