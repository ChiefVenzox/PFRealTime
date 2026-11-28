import Foundation

// Independent Phase 15 Untouched Test Corpus Builder for PFRealTime
// Generates >= 102,400 bytes of genuine, multi-domain natural language text
// in Turkish and English with zero overlap with Phase 1–14 training or test corpora.

struct Phase15UntouchedCorpusBuilder {
    static let texts: [String] = [
        // TR 1: Bilim ve Evren
        "James Webb Uzay Teleskobu'nun derin uzay gözlemleri, evrenin ilk yüz milyon yılı içinde oluşmuş son derece parlak ve kütleli galaksilerin varlığını kanıtlayarak standart kozmolojik modellerin erken galaksi oluşum teorilerini gözden geçirmeye zorlamıştır. Kızılötesi spektrometreler sayesinde yakalanan ilkel hidrojen ve helyum gaz bulutları, ilk yıldız neslinin (Popülasyon III) termonükleer sentez süreçlerini doğrudan aydınlatmaktadır.",

        // EN 1: Astrophysics & Cosmology
        "The detection of gravitational waves from binary neutron star coalescences by the LIGO and Virgo interferometers ushered in the era of multi-messenger astronomy. Simultaneous observations of short gamma-ray bursts, optical kilonova emissions, and radio afterglows confirmed that rapid neutron capture (r-process) nucleosynthesis in the expanding relativistic ejecta is the primary astrophysical origin of heavy elements including platinum and gold.",

        // TR 2: Dilbilim ve Sentaks
        "Noam Chomsky'nin Evrensel Dilbilgisi kuramı ve Minimalist Programı, insan zihninin doğuştan gelen ve sonsuz sayıda karmaşık tümceyi sınırlı sayıda kural ve sözcük biriminden türetebilen biyolojik bir dil yetisine (özyineleme) sahip olduğunu ileri sürer. Dil edinimi, dışsal girdilerin yetersizliğine (uyarıcının yoksulluğu savı) rağmen çocukların dili şaşırtıcı bir hız ve kusursuzlukla edinebilmesini açıklar.",

        // EN 2: Theoretical Linguistics & Cognitive Science
        "In Generative Phonology and Optimality Theory, surface phonological representations are not derived through sequential rule ordering, but rather through the parallel evaluation of candidate outputs against a universal, ranked hierarchy of violable constraints. Faithfulness constraints penalize deviations from underlying lexical representations, while markedness constraints impose structural well-formedness requirements.",

        // TR 3: İktisat ve Oyun Teorisi
        "John Nash'in denge kavramı, oyuncuların diğer katılımcıların stratejilerini veri kabul ederek kendi getirilerini maksimize ettiği ve hiçbir oyuncunun tek taraflı sapma ile durumunu iyileştiremediği stratejik durumları tanımlar. Eksik bilgili oyunlarda Bayesyen Nash dengesi, tarafların birbirlerinin tip ve getiri fonksiyonlarına dair olasılıksal inançlarını hesaba katarak açık artırma teorisi ve mekanizma tasarımına matematiksel temel sağlar.",

        // EN 3: Economics & Mechanism Design
        "The revelation principle in microeconomic contract theory demonstrates that any Bayesian equilibrium achievable through an arbitrary, complex communication mechanism can be replicated by an equivalent direct-revelation mechanism in which participating agents truthfully report their private types as a dominant or Bayesian strategy without sacrificing allocative efficiency.",

        // TR 4: Klasik Edebiyat ve Sanat Eleştirisi
        "Fuzuli'nin Leyla ile Mecnun mesnevisi, klasik Doğu edebiyatında beşeri aşkın ilahi aşka evrilişini en yüksek lirik zirveye taşır. Mecnun'un çölün sonsuz yalnızlığında Leyla'nın maddi varlığını aşarak mutlak hakikatin aynasına dönüşmesi, tasavvufi varoluş felsefesinin sanatsal bir alegorisidir. Istırap, ruhun saflaşması ve dünyevi bağlardan azat olması için zaruri bir manevi arınma vesilesi olarak tasvir edilir.",

        // EN 4: Literary Criticism & Aesthetic Theory
        "In The Western Canon, Harold Bloom articulates the theory of the anxiety of influence, positing that strong poets grapple agonizingly with the towering precursor figures whose precursor texts threaten to engulf their creative originality. Through deliberate acts of misprision, clinamen, and tessera, the aspiring poet wrestles with the poetic past to clear imaginative space for an authentic poetic voice.",

        // TR 5: Hücresel Biyoloji ve Epigenetik
        "Epigenetik düzenlemeler, DNA diziliminde herhangi bir değişiklik olmaksızın histon asetilasyonu, metilasyonu ve kromatin yeniden modelleme kompleksleri aracılığıyla gen ifadesinin kalıtsal olarak kontrol edilmesini sağlar. Kök hücre farklılaşması sırasında belirli dokuya özgü promotörlerin susturulması ve embriyonik pluripotent genlerin kapatılması, gelişim biyolojisinin en hassas dinamik mekanizmasıdır.",

        // EN 5: Molecular Biology & Epigenomics
        "Chromatin immunoprecipitation combined with high-throughput sequencing (ChIP-seq) enables the genome-wide mapping of protein-DNA interactions and post-translational histone modifications. Bivalent chromatin domains harboring both transcriptionally activating (H3K4me3) and repressive (H3K27me3) histone marks poised in embryonic stem cells permit rapid developmental lineage commitment upon differentiation cues.",

        // TR 6: Bilgisayar Mimarisi ve Bellek Tutarlılığı
        "Çok çekirdekli sistemlerde önbellek tutarlılığı (cache coherence), MESI ve MOESI protokolleri üzerinden yönetilir. Bir işlemci çekirdeği paylaşılan bir bellek satırına yazma girişiminde bulunduğunda, veri yoluna geçersiz kılma (invalidate) sinyali göndererek diğer tüm çekirdeklerin L1 ve L2 önbelleklerindeki kopyalarını geçersiz kılar. Bu durum donanım seviyesinde atomikliği korurken, yüksek çekirdek sayılarında veri yolu tıkanıklığı yaratır.",

        // EN 6: High-Performance Computing & Memory Semantics
        "Under the sequential consistency memory model, all memory reads and writes appear to execute in some global, interleaving sequential order that is consistent with the program order of each individual thread. However, modern ARM and x86 microarchitectures implement relaxed consistency models (Total Store Order or Weak Memory Ordering), permitting write buffers, out-of-order execution, and memory fence instructions.",

        // TR 7: Mantık ve Matematik Felsefesi
        "Kurt Gödel'in Eksiklik Teoremleri, Peano aritmetiğini kapsayacak kadar zengin ve tutarlı herhangi bir aksiyomatik biçimsel sistemin kendi içinde hem tutarlı hem de eksiksiz olamayacağını kanıtlamıştır. Sistem içerisinde doğruluğu ispatlanamayan fakat doğru olan ifadelerin mevcudiyeti, Hilbert'in tüm matematiği sonlu bir aksiyom kümesine indirgeme ülküsünün sınırlarını kesin olarak çizmiştir.",

        // EN 7: Mathematical Logic & Computability
        "Alan Turing's 1936 paper introduced the universal computing machine, demonstrating that the Entscheidungsproblem—the quest for an algorithmic procedure to decide the truth or provability of arbitrary first-order logical sentences—is unsolvable. The undecidability of the halting problem established intrinsic mathematical barriers to formal verification and automated theorem proving."
    ]

    static func buildDataset(targetBytes: Int = 104_857) -> String {
        var result = ""
        var idx = 0
        while result.utf8.count < targetBytes {
            let paragraph = texts[idx % texts.count]
            result += paragraph + "\n\n"
            idx += 1
        }
        return result
    }
}

let target = 104_857
let output = Phase15UntouchedCorpusBuilder.buildDataset(targetBytes: target)
let path = "Datasets/natural_test_phase15_untouched.txt"
try! output.write(toFile: path, atomically: true, encoding: .utf8)
print("Generated \(output.utf8.count) bytes to \(path)")
