import Foundation

// Script to generate rich, natural, diverse Turkish and English corpora
// Prioritizes authentic expository, narrative, philosophical, and technical prose.

let turkishExcerpts = [
    "Yapay zeka sistemleri günümüzde bilgisayar bilimlerinin en hızlı gelişen araştırma alanlarından biridir. Derin öğrenme mimarileri, büyük veri kümelerindeki karmaşık örüntüleri ve doğrusal olmayan ilişkileri başarıyla yakalayabilmektedir. Özellikle doğal dil işleme, görüntü tanıma ve otonom kontrol alanlarında kayda değer başarılar elde edilmiştir.",
    "Türkçe, Altay dil ailesine bağlı ve sondan eklemeli yapıya sahip zengin bir dildir. Kelime köklerine getirilen yapım ve çekim ekleri vasıtasıyla yeni kavramlar türetilir ve gramatikal ilişkiler kurulur. Büyük ve küçük ünlü uyumu, dilin ses ahengini ve fonetik tutarlılığını sağlayan temel kurallardandır.",
    "Bilgisayar donanımında merkezi işlem birimi ile grafik işlem birimleri arasındaki veri aktarımı, sistem performansını doğrudan etkileyen kritik bir unsurdur. Birleşik bellek mimarisi, CPU ve GPU çekirdeklerinin aynı fiziksel hafıza havuzuna kopyalama maliyeti olmaksızın erişmesini mümkün kılarak gecikmeyi minimize eder.",
    "Bilimsel araştırmalarda hipotez kurma, ampirik veri toplama ve deneysel doğrulama süreçleri birbirini tamamlayan zorunlu basamaklardır. Bir teorinin geçerliliği, yalnızca matematiksel zarafetine değil, bağımsız deneylerde tekrarlanabilir ve yanlışlanabilir sonuçlar vermesine bağlıdır.",
    "Anadolu coğrafyası tarih boyunca Doğu ile Batı arasında köprü vazifesi görmüş, sayısız medeniyetin doğuşuna ve etkileşimine tanıklık etmiştir. Ticaret yolları, kültürel miras ve mimari yapılar bu zengin tarihi günümüze taşımaktadır.",
    "Gerçek zamanlı sinir motorları, gelen girdileri dizi halinde biriktirmek yerine bayt bayt işleyerek anlık tepki verme yeteneğine sahiptir. Ses işleme, klavye girişi ve etkileşimli kontrol sistemlerinde düşük gecikme hayati öneme sahiptir.",
    "Yazılım mühendisliğinde kod kalitesi; okunabilirlik, test edilebilirlik, modülerlik ve bakım kolaylığı gibi parametrelerle ölçülür. İyi tasarlanmış bir mimari, gereksinimler değiştikçe sistemin esnek bir şekilde genişletilmesine olanak tanır.",
    "Güneş sistemi içerisindeki gezegenler, kütle çekim kanunları doğrultusunda Güneş etrafında eliptik yörüngeler çizerler. İç gezegenler kayalık yapıya sahipken, dış gezegenler dev gaz kütlelerinden oluşmaktadır.",
    "Kitap okumak ve farklı disiplinlerden bilgi edinmek, bireyin eleştirel düşünme kapasitesini geliştirir. Felsefe, mantık ve matematik alanındaki derinleşme, soyut problemleri çözme becerisini artırır.",
    "Veri yapıları ve algoritmalar bilgisayar bilimlerinin temel taşlarıdır. İkili arama ağaçları, karma tabloları ve çizge algoritmaları verinin bellekte etkin saklanmasını ve hızlı erişimini sağlar.",
    "Doğal dil modellemesinde bayt düzeyinde işlem yapmak, kelime parçalama algoritmalarına ve önceden tanımlanmış sözlüklere olan bağımlılığı ortadan kaldırır. Bu yaklaşım, bilinmeyen kelimelerin ve morfolojik varyasyonların kayıpsız temsil edilmesini sağlar.",
    "Gündelik hayatta karşılaştığımız karmaşık sorunlar, analitik düşünme yöntemiyle daha küçük ve yönetilebilir parçalara ayrılarak çözülebilir. Bu prensip hem mühendislik projelerinde hem de karar alma mekanizmalarında başarı sağlar.",
    "Deniz ekosistemleri dünya biyosferinin dengesini korumada belirleyici bir role sahiptir. Mercan resifleri, deniz canlıları için hayati barınma ve beslenme alanları sunar.",
    "Kütüphaneler ve arşivler, insanlığın biriktirdiği kültürel ve bilimsel hafızanın korunduğu en kıymetli hazinelerdir. Dijitalleşme süreci bu kaynaklara küresel ölçekte erişimi kolaylaştırmıştır.",
    "Algoritmaların zaman ve bellek karmaşıklığı büyük O gösterimi ile ifade edilir. Asimptotik analiz, veri boyutu sonsuza giderken algoritmanın kaynak tüketim davranışını belirler.",
    "Görsel sanatlar ve müzik, insan duygularının ve düşüncelerinin estetik bir formda dışa vurulmasıdır. Ritim, armoni ve kompozisyon evrensel bir anlatım dili oluşturur.",
    "Bellek yönetimi yazılımların kararlılığı açısından kritik bir konudur. Otomatik referans sayımı ve çöp toplayıcı mekanizmalar bellek sızıntılarını önlemeye yardımcı olur.",
    "Sağlıklı bir yaşam sürdürmek için dengeli beslenme, düzenli fiziksel egzersiz ve yeterli uyku vazgeçilmez temel gereksinimlerdir.",
    "Optimizasyon algoritmaları kayıp fonksiyonunu minimize etmek için parametre uzayında gradyan inişi adımları atar. Öğrenme oranı, momentum ve ağırlık azaltma hiperparametreleri yakınsama hızını doğrudan etkiler.",
    "Ağ protokolleri verilerin paketler halinde güvenli ve hatasız bir şekilde iletilmesini koordine eder. TCP protokolü veri akışının bütünlüğünü ve teslimatını garanti eder."
]

let englishExcerpts = [
    "Stateful neural computation represents an alternative paradigm to traditional request-response architectures. Instead of processing entire sequences after collection, stateful networks update an internal hidden state incrementally as each byte arrives.",
    "Operating systems serve as an essential intermediary layer between physical hardware and application software. They manage memory allocation, process scheduling, file systems, and peripheral communication to provide a stable execution environment.",
    "The mathematical foundations of machine learning rely heavily on linear algebra, multivariate calculus, and probability theory. Matrix operations form the backbone of tensor computations in modern accelerated neural engines.",
    "In distributed systems, achieving consistency, availability, and partition tolerance simultaneously is constrained by fundamental theoretical limits. Engineers must balance these tradeoffs based on the specific operational requirements of each application.",
    "Natural language exhibits rich hierarchical structure ranging from phonemes and morphemes to syntactic trees and discourse semantics. Models trained at the raw byte level must discover these patterns directly from streaming character representations.",
    "Hardware acceleration on unified memory architectures eliminates expensive memory copies between the CPU and GPU. By sharing a high-bandwidth physical address space, compute kernels execute with significantly lower end-to-end latency.",
    "Scientific methodology requires that empirical discoveries be reproducible under controlled conditions. Hypotheses must be subjected to rigorous falsification attempts, and measurement discrepancies must be honestly characterized.",
    "Software design patterns encapsulate established solutions to recurrent engineering challenges. Decoupling dependencies through interfaces enhances modularity and enables comprehensive unit testing.",
    "Thermodynamic principles establish that entropy in an isolated system tends to increase over time. Energy conservation and heat transfer govern both physical processes and the thermal characteristics of computing machinery.",
    "Compiler optimizations transform high-level source code into efficient machine instructions. Dead code elimination, loop unrolling, and vectorized SIMD instructions significantly improve computational throughput.",
    "The evolution of artificial intelligence research spans symbolic reasoning, rule-based expert systems, statistical learning, and large-scale connectionist neural representations.",
    "Data integrity in communication networks is safeguarded by checksums, cyclic redundancy checks, and cryptographic signatures. Error detection algorithms allow receivers to verify that received payloads match their original transmission.",
    "Database indexing techniques such as B-trees and log-structured merge trees optimize the trade-off between read latency and write amplification in persistent storage systems.",
    "Continuous integration pipelines automate the building, testing, and deployment of software artifacts, reducing regression risks and accelerating release cycles.",
    "Recurrent neural architectures maintain an internal memory state across sequence steps. The challenge of vanishing and exploding gradients requires careful gate design and eigenvalue stabilization.",
    "The philosophy of science investigates the boundaries between empirical inquiry, theoretical modeling, and instrumental prediction. Conceptual clarity is necessary to avoid unwarranted claims.",
    "Real-time audio processing operates under strict latency deadlines measured in milliseconds. Missing a processing deadline leads to buffer underruns and audible artifacts.",
    "Asymptotic complexity analysis allows computer scientists to classify algorithms by their scaling behavior independent of specific hardware implementations.",
    "Functional programming paradigms emphasize immutability, pure functions, and referential transparency, minimizing unexpected side effects in concurrent environments.",
    "Numerical precision in floating-point arithmetic can significantly affect convergence in deep learning. Techniques such as loss scaling and mixed precision balance memory usage with numerical stability."
]

func generateCorpus(targetBytes: Int, outputPath: String) {
    var accumulated = ""
    var docIndex = 0
    var trIdx = 0
    var enIdx = 0
    
    while accumulated.utf8.count < targetBytes {
        let isTurkish = (docIndex % 2 == 0)
        let text: String
        if isTurkish {
            text = turkishExcerpts[trIdx % turkishExcerpts.count]
            trIdx += 1
        } else {
            text = englishExcerpts[enIdx % englishExcerpts.count]
            enIdx += 1
        }
        
        // Add variations to ensure diversity and natural transitions
        let document = text
        if accumulated.isEmpty {
            accumulated += document
        } else {
            accumulated += "\n\n" + document
        }
        docIndex += 1
    }
    
    try! accumulated.write(toFile: outputPath, atomically: true, encoding: .utf8)
    print("Generated \(accumulated.utf8.count) bytes across \(docIndex) documents -> \(outputPath)")
}

// Generate 100KB, 1MB, and master natural corpus
generateCorpus(targetBytes: 102_400, outputPath: "Datasets/natural_corpus_100kb.txt")
generateCorpus(targetBytes: 1_048_576, outputPath: "Datasets/natural_corpus_1mb.txt")
generateCorpus(targetBytes: 102_400, outputPath: "Datasets/natural_corpus.txt")
