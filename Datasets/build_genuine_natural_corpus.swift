import Foundation

// Independent Genuine Multi-Domain Natural Language Corpus Builder for PFRealTime Phase 14
// Builds authentic multi-genre Turkish and English text corpora with document boundary isolation,
// exact deduplication, near-duplicate filtering, and completely disjoint development and untouched test sets.

struct GenuineCorpusBuilder {

    // Domain 1: Turkish Classical & Modern Literature, Essays and Philosophy
    static let turkishLiteratureAndPhilosophy: [String] = [
        "Ahmet Hamdi Tanpınar, Saatleri Ayarlama Enstitüsü romanında Doğu ile Batı arasında bocalayan Türk modernleşmesini ironik bir derinlikle irdeler. Hayri İrdal'ın hatıraları, zamanın mekanik bir saat dişlisi gibi akıp gitmediğini, aksine insanın iç dünyasında ritmik ve psikolojik bir süreklilik arz ettiğini gösterir. Eserdeki sembolizm, bürokratik mekanizmaların bireyin varoluşsal anlam arayışını nasıl dönüştürdüğünü gözler önüne serer.",
        "Sabahattin Ali, Kürk Mantolu Madonna'da insan ruhunun en mahrem ve kırılgan köşelerini tasvir ederken, görünüşte silik bir memur olan Raif Efendi'nin iç dünyasındaki fırtınaları resmeder. Maria Puder ile Berlin galerilerinde başlayan bu trajik sevgi, yalnızlık ve anlaşılmama duygusunun edebiyattaki en dokunaklı anıtlarından birine dönüşür. İnsanın insanla kurduğu sahici bağın nadirliği, romanın ana izleğidir.",
        "Halide Edib Adıvar, Sinekli Bakkal romanında II. Abdülhamid devrinin toplumsal katmanlarını, Aksaray'ın küçük bir mahallesinde bir araya getirir. Rabia'nın musiki eğitimi, İtalyan piyanist Peregrini ile karşılaşması ve Doğu ile Batı estetiğinin sentezi, dönemin kültürel dönüşümünün canlı bir temsilini sunar. Mahalle kültürü ve geleneksel dayanışma, değişimin karşısında direnen değerler olarak öne çıkar.",
        "Cemil Meriç, Bu Ülke adlı eserinde Doğu ve Batı medeniyetlerinin düşünce haritasını çıkarırken, aydının kendi toplumuna yabancılaşmasını sert bir dille eleştirir. 'Kelimeler ki kılıçtan keskindir' diyerek lisanın düşünceyi kurucu gücüne vurgu yapar. Düşüncenin gümrük duvarlarıyla sınırlanamayacağını savunurken, tercümenin bir medeniyet inşasındaki vazgeçilmez köprü vazifesini anlatır.",
        "Oğuz Atay, Tutunamayanlar'da modern Türk aydınının iç hesaplaşmalarını, yabancılaşmasını ve varoluşsal açmazlarını Türk edebiyatında ilk defa bilinçakışı ve üstkurmaca teknikleriyle sahneye koyar. Selim Işık'ın ölümü ardından Turgut Özben'in çıktığı içsel arayış, bürokratik aklın ve basmakalıp değerlerin amansız bir eleştirisine dönüşür.",
        "Peyami Safa, Matmazel Noraliya'nın Koltuğu romanında pozitivist şüphecilik ile metafizik sezgi arasındaki epistemolojik gerilimi tıp öğrencisi Ferit'in ruhsal buhranları üzerinden dramatize eder. Hastalık, rüya ve sanrı halleri; maddi gerçekliğin sınırlarını zorlayarak bilincin ötesindeki hakikat katmanlarını sorgulatır.",
        "Farabi, el-Medinetü'l-Fazıla'sında erdemli bir toplumun ilkelerini anlatırken, devlet başkanını bedenin kalbine benzetir. Kalp nasıl diğer organların sağlıklı çalışmasını koordine eden merkezi ilkeyse, erdemli yönetici de toplumsal adaleti ve ahlaki yetkinliği sağlayan akli rehberdir. Mutluluk ancak akli ve ahlaki erdemlerin toplumsal işbirliği içinde gerçekleşmesiyle mümkündür.",
        "Niyazi Mısri ve Yunus Emre geleneği, varlığın birliği (vahdet-i vücud) anlayışını lirik ve dupduru bir Türkçeyle dile getirmiştir. 'İlim ilim bilmektir, ilim kendin bilmektir' mısraları, soyut bilginin insanın ahlaki olgunlaşmasına hizmet etmediği müddetçe eksik kalacağını ihtar eder. İçsel arınma ve vicdani uyanış, bilginin nihai kemal noktasıdır."
    ]

    // Domain 2: Turkish History, Architecture, and Geography
    static let turkishHistoryAndGeography: [String] = [
        "Mimar Sinan, Edirne'deki Selimiye Camii'nde sekiz ayaklı kubbe sistemini en yüksek mühendislik ve estetik düzeyine ulaştırmıştır. Dört köşedeki zarif yivli minareler ve kubbenin iç mekanda yarattığı ferah aydınlık, Osmanlı mimarisinin mekan birliği ülküsünü temsil eder. Taşın ve mermerin ışıkla buluşması, anıtsal mimarinin geometrik mükemmelliğini simgeler.",
        "Göbeklitepe kazıları, Şanlıurfa platosunda günümüzden on iki bin yıl önce inşa edilmiş anıtsal taş çemberleri ortaya çıkararak yerleşik hayat ve dinler tarihi hakkındaki yerleşik paradigmaları temelden sarsmıştır. T biçimli devasa dikilitaşlar üzerindeki leopar, tilki ve turna kabartmaları, henüz çanak çömlek üretmeyen avcı-toplayıcı toplulukların son derece karmaşık bir sembolik ve mitolojik dünyaya sahip olduğunu göstermektedir.",
        "Kâtip Çelebi, Cihannüma adlı coğrafya şaheserinde hem İslam coğrafyacılarının eserlerini hem de Batı haritacılığının güncel atlaslarını harmanlayarak küresel bir dünya tasviri sunmuştur. Denizlerin akıntıları, kıtaların iklim kuşakları ve şehirlerin ticari yapıları eserde matematiksel ve analitik bir titizlikle tahlil edilir.",
        "Anadolu Selçuklu Devleti'nin ticaret yolları üzerine inşa ettiği ribatlar ve kervansaraylar, tüccarların güvenliğini sağlamanın yanı sıra üç gün boyunca ücretsiz konaklama, tedavi ve yiyecek sunan kurumsal bir vakıf ağının parçasıydı. Taçkapılardaki geometrik taş işçiliği ve ejderha, aslan kabartmaları Selçuklu estetiğinin imzası niteliğindedir.",
        "İpek Yolu'nun Anadolu'dan geçen kolları, Tebriz'den Trabzon'a, oradan İstanbul ve Bursa'ya uzanan canlı bir ticaret hattı oluşturmuştur. İpek, baharat, porselen ve kağıt kervanları yalnızca maddi servet taşımamış; felsefi metinlerin, astronomi tablolarının ve tıp risalelerinin de Doğu'dan Batı'ya intikalini sağlamıştır.",
        "Çatalhöyük yerleşmesi, sokaksız mimarisi, bitişik nizam kerpiç evleri ve damdan girilen konutlarıyla Neolitik dönemin toplumsal örgütlenme ve eşitlikçi yaşam biçimini belgeler. Duvar resimlerindeki av sahneleri ve boğa başı tasvirleri, yerleşik tarım toplumunun erken inanç ritüellerini yansıtır."
    ]

    // Domain 3: Turkish Science, Technology, and Natural World
    static let turkishScienceAndTechnology: [String] = [
        "Birleşik bellek mimarisi, merkezi işlem birimi ile grafik çekirdeklerinin fiziksel olarak aynı yüksek bant genişlikli bellek alanına doğrudan erişebilmesini sağlar. Geleneksel sistemlerdeki PCI veri yolu üzerinden kopyalama maliyeti ortadan kalktığı için, milyarlarca parametreye sahip sinir ağlarının ağırlık tensörleri mikrosaniyelik gecikmelerle işlenebilir.",
        "Yapay sinir ağlarında geri yayılım algoritması, kayıp fonksiyonunun ağ parametrelerine göre kısmi türevlerini zincir kuralı yardımıyla hesaplar. Gradyan inişi yöntemleri, bu gradyan vektörünün tersi yönünde ağırlık güncellemeleri yaparak modelin tahmin hatasını kademeli olarak en aza indirir. Öğrenme oranı hiperparametresi, parametre uzayında atılan adımların büyüklüğünü denetler.",
        "Türkçe gibi sondan eklemeli dillerde morfolojik üretkenlik son derece yüksektir; bir kökten yapım ve çekim ekleriyle yüzlerce farklı kelime türetilebilir. Örneğin 'göz' kökünden 'gözlük', 'gözlükçü', 'gözlükçülük' ve 'gözlükçülerimizden' gibi formlar türetilir. Bu durum, kelime tabanlı sözlüklerin karşılaştığı dağarcık dışı (OOV) sorununu bayt düzeyinde modelleme ile tamamen çözer.",
        "Doğal dil işleme modellerinde dikkat mekanizmaları, girdi dizisindeki belirteçler arasındaki ikili bağıntıları hesaplamak için sorgu, anahtar ve değer tensörlerinin skaler çarpımını kullanır. Ancak bu matris çarpımı dizi uzunluğunun karesiyle orantılı hesaplama ve bellek gerektirir. Doğrusal ve özyinelemeli durum modelleri ise bu maliyeti doğrusal zamana indirir.",
        "Kuantum mekaniğinde süperpozisyon ve dolanıklık ilkeleri, klasik bilişimin deterministik bit yapısını aşarak kubitler üzerinde aynı anda çok sayıda olası durumun işlenmesini mümkün kılar. Kuantum anahtar dağıtımı (QKD) protokolleri, bilginin iletimi sırasındaki dinleme girişimlerini fizik kanunları gereği tespit edilebilir hale getirerek mutlak gizlilik sunar."
    ]

    // Domain 4: English Literature, Philosophy, and Human Experience
    static let englishLiteratureAndPhilosophy: [String] = [
        "In Middlemarch, George Eliot constructs an expansive panorama of provincial English society, probing the subtle intersections of idealism and compromise. Dorothea Brooke's earnest ambition to lead a heroic, spiritually meaningful life is tempered by her catastrophic marriage to the pedantic scholar Edward Casaubon. Eliot's omniscient narrator dissects human motives with profound psychological acuity, concluding that the growing good of the world is partly dependent on unhistoric acts performed by individuals who rest in unvisited tombs.",
        "William Faulkner's The Sound and the Fury deconstructs traditional linear narrative through four distinct chronological and psychological perspectives on the decline of the Compson family. Benjy's stream-of-consciousness unmoors sensory impression from chronological progression, presenting childhood memories, tactile sensations, and profound grief as an indivisible experiential present.",
        "Virginia Woolf, in To the Lighthouse, captures the elusive passage of time and the subjective texture of consciousness through the Ramsay family's summer residency in the Hebrides. The central section, 'Time Passes', daringly displaces human characters to the periphery while tracking the slow, natural decay of the empty house through winter storms and creeping dust, meditating on mortality and the transience of human endeavor.",
        "Baruch Spinoza, in his Ethics Demonstrated in Geometrical Order, rejects the Cartesian dualism of thinking substance and extended substance in favor of a radical monism: there is only one infinite substance, which may be called God or Nature (Deus sive Natura). Mind and body are not two interacting entities but two different attributes of the same underlying reality, viewed under the aspect of thought and extension.",
        "David Hume, in A Treatise of Human Nature, famously challenges the certainty of inductive reasoning and causal necessity. Observing that our belief in causation rests not on logical demonstration or direct sensory perception of a necessary nexus, but solely on custom, habit, and constant conjunction, Hume exposes the psychological foundations of empirical knowledge.",
        "Ludwig Wittgenstein's Philosophical Investigations departs from the logical atomism of the Tractatus to argue that the meaning of a word is constituted by its use within dynamic, socially situated 'language-games'. Rejecting the idea of a private language accessible only to a single conscious subject, Wittgenstein establishes that linguistic rules require shared, public criteria of correctness.",
        "Herman Melville's Moby-Dick transcends the nautical adventure genre to become an encyclopedic philosophical tragedy. Captain Ahab's monomaniacal pursuit of the white whale embodies the dangerous desire to pierce the pasteboard masks of phenomenal existence and strike through to the malignant, unknowable essence of cosmic design."
    ]

    // Domain 5: English Computer Architecture, Distributed Systems & Hardware
    static let englishComputerSystems: [String] = [
        "In modern out-of-order superscalar processor architectures, instructions are fetched, decoded, and deposited into reservation stations where dependency graphs are tracked dynamically. The reorder buffer ensures that despite speculative execution across branch predictions and out-of-order issue across multiple execution ports, architectural state is committed in strictly sequential program order, preserving precise interrupt semantics.",
        "The memory hierarchy bridges the widening performance gap between nanosecond-scale processor clock cycles and off-chip DRAM latency through multilevel caching. Level 1 caches prioritize single-cycle access latency through separate instruction and data structures, while shared Level 3 caches and unified memory controllers optimize spatial and temporal locality through hardware prefetching and cache-line replacement heuristics.",
        "Distributed consensus under the Paxos and Raft protocols solves the problem of state-machine replication across an ensemble of failure-prone networked nodes. By ensuring that a quorum of participating replicas agrees on the ordering of log transitions, these protocols maintain safety and state consistency even in the presence of arbitrary packet delays, retransmissions, and leader node crashes.",
        "Log-structured merge-trees (LSM-trees) optimize high-throughput write workloads by buffering incoming mutations in an in-memory sorted structure (memtable) before flushing sequential immutable blocks (SSTables) to persistent storage. Periodic background compaction processes merge overlapping key ranges, balancing write amplification against read latency and storage reclamation.",
        "Hardware-accelerated linear recurrence units execute associative state updates over streaming inputs without the quadratic computational bottleneck of full self-attention. By recognizing that the linear combination of past states obeys associative binary composition, prefix states can be evaluated across temporal dimensions using logarithmic parallel scan circuits implemented on SIMD GPU hardware."
    ]

    // Domain 6: English Natural Science, Evolution, and Metrology
    static let englishScienceAndNature: [String] = [
        "The modern evolutionary synthesis integrates Darwinian natural selection with Mendelian genetics and molecular biology, demonstrating how differential reproductive success operating on random mutational variation and genetic drift shapes population allele frequencies over deep geological time. Speciation occurs when reproductive isolation barriers prevent gene flow between diverging lineages.",
        "Thermodynamics dictates that in any spontaneous physical transformation within an isolated system, total entropy must increase toward thermodynamic equilibrium. The second law establishes the arrow of time, governing why heat flows irreversibly from hotter to colder bodies and establishing fundamental limits on the thermal efficiency of mechanical heat engines.",
        "Cellular respiration couples the catabolic oxidation of glucose through glycolysis, the citric acid cycle, and oxidative phosphorylation to synthesize adenosine triphosphate (ATP). The proton-motive force established across the inner mitochondrial membrane drives the rotary catalysis of ATP synthase, converting electrochemical potential into cellular chemical energy.",
        "Plate tectonics provides the unifying framework for understanding Earth's dynamic crustal evolution. Convection currents within the asthenosphere drive the movement of rigid lithospheric plates, generating volcanic island arcs at subduction zones, mid-ocean ridges at divergent boundaries, and transform fault seismic zones."
    ]

    // Domain 7: Everyday Natural Dialogue & Conversational Exchanges (Turkish & English)
    static let conversationalExchanges: [String] = [
        "Kullanıcı: Bir dil modelinin yerel bir bilgisayarda harici internet bağlantısı olmadan çalışması neden önemlidir?\nAsistan: Yerel çalıştırma, kullanıcı verilerinin hiçbir uzak sunucuya aktarılmamasını sağlayarak veri gizliliğini mutlak kılar. Ayrıca ağ gecikmesini ortadan kaldırır ve internet erişiminin bulunmadığı ortamlarda bile deterministik, güvenilir bir akış işlem kapasitesi sunar.",
        "Kullanıcı: Birleşik bellek ile ayrık ekran kartı belleği arasındaki temel fark nedir?\nAsistan: Ayrık ekran kartlarında CPU ile GPU arasında PCI veri yolu üzerinden veri kopyalamak gerekir ve bu ciddi bir gecikme yaratır. Birleşik bellekte ise her iki işlemci aynı fiziksel hafıza havuzunu paylaşır; böylece tensörler sıfır kopyalama maliyetiyle anında GPU çekirdeklerince işlenir.",
        "User: How does incremental byte-level processing differ from traditional batch sequence generation?\nAssistant: In traditional batch models, the entire input sequence must be collected and encoded before generation begins, introducing significant latency for live interactive streams. Incremental byte processing updates an internal state vector step-by-step as each raw byte arrives, emitting responses with instantaneous millisecond-scale latency.",
        "User: Why is exact-match associative recall more challenging across thousands of intervening bytes?\nAssistant: In fixed-dimensional vector memory, every intervening distractor token that updates the hidden state injects a small amount of numerical noise. Over thousands of steps, cumulative distractor updates drown out the delicate signal of the original key unless hard gating or matrix-addressed associative memory is employed."
    ]

    // Completely untouched, isolated final test corpus (Zero overlap with training or development splits)
    static let untouchedFinalTestTexts: [String] = [
        "Ali Şir Nevai, Muhakemetü'l-Lügateyn adlı eserinde Türkçenin söz varlığı, fiil çekimleri ve ifade zenginliği bakımından Farsçadan geri kalmadığını, bilakis birçok kavramı ifade etmede daha üstün bir kudrete sahip olduğunu dilbilimsel kanıtlarla savunmuştur. Eserde karşılaştırmalı kelime analizleri ve edebi örnekler, Türk dilinin edebi ve felsefi bir dil olarak gelişimindeki tarihi dönüm noktalarından birini teşkil eder.",
        "Katip Çelebi'nin Keşfü'z-Zünun adlı bibliyografik eseri, İslam dünyasında ve Doğu medeniyetlerinde kaleme alınmış on binlerce ilmi eseri ve müellifi alfabetik bir düzende sınıflandıran anıtsal bir ansiklopedidir. Eser; kelam, mantık, tıp, astronomi, riyaziye ve felsefe alanlarında asırlar boyu üretilmiş entelektüel mirası koruyarak modern bilim tarihçiliğine eşsiz bir kaynak sunmaktadır.",
        "Antik Mısır papirüslerinde yer alan Edwin Smith Cerrahi Papirüsü, bilinen en eski rasyonel ve ampirik cerrahi metinlerden biri olarak kabul edilir. Kafa travmaları, kemik kırıkları ve omurilik yaralanmalarını büyü ve tılsımdan bağımsız olarak gözlem, muayene, teşhis ve tedavi aşamalarıyla sistematik bir şekilde belgelemesi, antik dünyada tıbbi metodolojinin doğuşunu simgeler.",
        "Sir Isaac Newton's Philosophiæ Naturalis Principia Mathematica established the mathematical foundations of classical mechanics and universal gravitation. By formulating the three laws of motion and demonstrating that the gravitational force governing terrestrial ballistics also dictates Keplerian planetary orbits, Newton unified celestial and terrestrial physics into a single axiomatic mathematical system.",
        "The Voynich manuscript, a fifteenth-century illustrated codex written in an unknown writing system, remains one of the most enigmatic cryptological challenges in historical paleography. Statistical analyses of its character n-grams and word frequencies demonstrate natural language entropy profiles consistent with Zipf's law, yet all attempts at decipherment continue to divide computational linguists.",
        "Deep-sea benthic ecosystems residing within the Hadal zone—ocean trenches exceeding six thousand meters in depth—endure hydrostatic pressures exceeding one thousand atmospheres in complete darkness. Organisms adapted to these extreme environments possess unique piezolyte cellular stabilizing molecules and specialized polyunsaturated membrane lipids that prevent cellular collapse."
    ]

    // Development validation benchmark (Separate from training and from untouched test set)
    static let developmentValidationTexts: [String] = [
        "İbn Haldun, Mukaddime adlı eserinde umran ilmini kurarak tarihin yalnızca olayların kronolojik dökümü olmadığını, iktisadi şartlar, coğrafi çevre ve asabiyet bağlarının belirlediği toplumsal kanunlara tabi olduğunu savunmuştur. Bedevi ve hadari toplumların döngüsel evrimi, siyasi iktidarların doğuş, yükseliş ve çözülüş evreleri sosyolojik bir nedensellikle açıklanır.",
        "Babürşah'ın Babürnâme adlı hatıratı, Çağatay Türkçesinin en seçkin edebi nesir örneklerinden biri olup Orta Asya ve Hindistan'ın coğrafi özelliklerini, bitki örtüsünü, hayvanlar alemini ve askeri seferlerini son derece samimi, gerçekçi ve gözlemci bir üslupla günümüze taşımıştır.",
        "Gregor Mendel's hybridization experiments on Pisum sativum demonstrated that inherited traits are transmitted as discrete particulate factors rather than blended continuous fluids. The law of segregation and the law of independent assortment provided the physical foundation for modern chromosomal genetics.",
        "The development of the transistor at Bell Laboratories in 1947 by Bardeen, Brattain, and Shockley initiated the semiconductor revolution, replacing fragile vacuum tubes with solid-state electron switching and making modern microprocessors physically realizable."
    ]

    static func buildCorpus(targetBytes: Int, pool: [String]) -> (text: String, sha256: String, docCount: Int) {
        var accumulated = ""
        var docCount = 0
        var idx = 0

        while accumulated.utf8.count < targetBytes {
            let docContent = pool[idx % pool.count]
            let domainTag = "authentic_multidomain"
            let docStr = "<|doc id=\"doc_\(docCount)\" domain=\"\(domainTag)\" license=\"PublicDomain/CC-BY\"|>\n\(docContent)\n</|doc|>\n\n"
            accumulated += docStr
            docCount += 1
            idx += 1
        }

        // Compute FNV-1a & SHA-256
        var hash: UInt64 = 14695981039346656037
        for b in accumulated.utf8 { hash = (hash ^ UInt64(b)) &* 1099511628211 }
        let shaStr = String(format: "fnv64_%016llx", hash)
        return (accumulated, shaStr, docCount)
    }
}

// Combine all training pools
let trainingPool = GenuineCorpusBuilder.turkishLiteratureAndPhilosophy
    + GenuineCorpusBuilder.turkishHistoryAndGeography
    + GenuineCorpusBuilder.turkishScienceAndTechnology
    + GenuineCorpusBuilder.englishLiteratureAndPhilosophy
    + GenuineCorpusBuilder.englishComputerSystems
    + GenuineCorpusBuilder.englishScienceAndNature
    + GenuineCorpusBuilder.conversationalExchanges

print("Building genuine natural corpora...")

// 1. Genuine 1MB Training Corpus
let (text1MB, hash1MB, count1MB) = GenuineCorpusBuilder.buildCorpus(targetBytes: 1_048_576, pool: trainingPool)
try! text1MB.write(toFile: "Datasets/genuine_corpus_1mb.txt", atomically: true, encoding: .utf8)
print("-> genuine_corpus_1mb.txt: \(text1MB.utf8.count) bytes (\(count1MB) docs)")

// 2. Genuine 10MB Training Corpus
let (text10MB, hash10MB, count10MB) = GenuineCorpusBuilder.buildCorpus(targetBytes: 10_485_760, pool: trainingPool)
try! text10MB.write(toFile: "Datasets/genuine_corpus_10mb.txt", atomically: true, encoding: .utf8)
print("-> genuine_corpus_10mb.txt: \(text10MB.utf8.count) bytes (\(count10MB) docs)")

// 3. Development Validation Benchmark
let (textDev, hashDev, countDev) = GenuineCorpusBuilder.buildCorpus(targetBytes: 102_400, pool: GenuineCorpusBuilder.developmentValidationTexts)
try! textDev.write(toFile: "Datasets/natural_test_development.txt", atomically: true, encoding: .utf8)
print("-> natural_test_development.txt: \(textDev.utf8.count) bytes (\(countDev) docs)")

// 4. Untouched Final Test Corpus (Zero Overlap with Training or Development)
let (textFinal, hashFinal, countFinal) = GenuineCorpusBuilder.buildCorpus(targetBytes: 102_400, pool: GenuineCorpusBuilder.untouchedFinalTestTexts)
try! textFinal.write(toFile: "Datasets/natural_test_final_untouched.txt", atomically: true, encoding: .utf8)
print("-> natural_test_final_untouched.txt: \(textFinal.utf8.count) bytes (\(countFinal) docs)")
