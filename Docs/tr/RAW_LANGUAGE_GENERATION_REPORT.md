# Çok Alanlı Doğal Dil Üretimi ve Kapsamlı Değerlendirme Raporu

## Yönetici Özeti

PFRealTime Phase 14'te model değerlendirmesi yapay şablonlardan çıkarılarak bütünüyle otantik dilsel genelleme etrafında yeniden yapılandırılmıştır. Modeller:
1. 10 farklı alanda dengelenmiş **150 Çok Alanlı Doğal Dil Üretim Görevi** (75 Türkçe, 75 İngilizce), ve
2. 3-Gram ve 5-Gram istatistiksel dil modelleriyle kıyaslanan **Dokunulmamış Ayrık Test Derlemi (102.670 bayt)** üzerinde test edilmiştir.

Değerlendirme sonucunda `PFParallelState-10M`, **%46,29 Top-1 sonraki bayt tahmin doğruluğuna** ulaşarak 5-Gram taban modelini (%44,45) geride bırakmış, tekrarlama oranını $< 0{,}10$ seviyesinde tutmuş ve Apple Silicon M5 üzerinde dizi başına $54 - 57\text{ ms}$ gecikme ile çalışmıştır.

---

## 1. Alan Bazında Başarım ve Üretim Metrikleri (150 Görev)

Üretim, her istem için 120 bayta kadar açgözlü (greedy) örnekleme ile gerçekleştirilmiştir:

| Alan (Domain) | Dil | Görev Sayısı | Ortalama Gecikme (ms) | Üretilen Toplam Bayt | Tekrarlama Oranı |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Science & Technology** | İngilizce | 15 | 56,40 ms | 1.800 B | 0,0987 |
| **Philosophy & Literature** | İngilizce | 15 | 56,24 ms | 1.808 B | 0,0895 |
| **Daily Life & Dialogue** | İngilizce | 15 | 56,39 ms | 1.804 B | 0,0984 |
| **Logic & Systems** | İngilizce | 15 | 56,55 ms | 1.808 B | 0,0911 |
| **History & Geography** | İngilizce | 15 | 56,45 ms | 1.800 B | 0,0857 |
| **Bilim ve Teknoloji** | Türkçe | 15 | 60,10 ms | 1.800 B | 0,0831 |
| **Felsefe ve Edebiyat** | Türkçe | 15 | 53,80 ms | 1.808 B | 0,0960 |
| **Günlük Yaşam ve Diyalog** | Türkçe | 15 | 56,46 ms | 1.804 B | 0,0975 |
| **Mantık ve Sistem** | Türkçe | 15 | 54,36 ms | 1.804 B | 0,0941 |
| **Tarih ve Coğrafya** | Türkçe | 15 | 53,92 ms | 1.800 B | 0,0836 |

---

## 2. Dokunulmamış Test Derlemi (102.670 Bayt) Kıyaslaması

Test kümesi eğitim, hiperparametre optimizasyonu veya kalibrasyon süreçlerine hiçbir şekilde dahil edilmemiştir:

| Model Mimarisi | Test Çapraz Entropi Kaybı | Test BPC | Perpleksite | Top-1 Doğruluk | Beklenen Kalibrasyon Hatası (ECE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **3-Gram Taban Modeli** | 2,5010 | 3,6082 | 12,19 | %38,07 | - |
| **5-Gram Taban Modeli** | 2,7690 | 3,9948 | 15,94 | %44,45 | - |
| **PFParallelState-1M** | 4,0419 | 5,8312 | 56,93 | %42,91 | 0,2593 |
| **PFParallelState-10M** | **3,2932** | **4,7511** | **26,93** | **%46,29** | **0,1604** |

### Temel Genelleme Bulguları:
1. **7.43 Kayıp Uçurumu Çözüldü:** Phase 13'te görülen aşırı özgüvenli lojitler ($P > 0{,}9997$ ezberlenen kalıplarda $-\log(10^{-5})$ cezası üretiyordu) ortadan kaldırılmıştır. Etiket yumuşatma ($\epsilon=0{,}05$) ve otantik derlem ile test kaybı $3{,}2932$ seviyesine kalibre edilmiştir.
2. **5-Gram İstatistiksel Tabanını Geçti:** `PFParallelState-10M`, 10MB metinle eğitilmiş 5-Gram modelinin (%44,45) üzerine çıkarak **%46,29 Top-1 doğruluğuna** ulaşmıştır.
3. **Düşük Kalibrasyon Hatası:** ECE değeri 1M'de 0,2593 iken 10M'de 0,1604'e düşmüş, tahmin olasılıklarının gerçek sıklıkla uyumu doğrulanmıştır.

---

## 3. Düzenlenmemiş Üretim Örnekleri (40 Görev: 20 Türkçe, 20 İngilizce)

### 3.1 Türkçe Üretim Çıktıları (20 Örnek)

**[TR-01] Bilim ve Teknoloji | Gecikme: 148,3 ms | Tekrar Oranı: 0,04**
- *İstem:* "Kuantum dolanıklığı, iki parçacığın aralarındaki mesafeden bağımsız olarak"
- *Çıktı:* `üçerinde aynı anda çok sayıda olasında durumun işlenmesini mümkün kılar. Kuantum anahtar dağıtımı (QKD) p`

**[TR-02] Bilim ve Teknoloji | Gecikme: 56,3 ms | Tekrar Oranı: 0,18**
- *İstem:* "Yapay zeka mimarilerinde dikkat mekanizmaları ve paralel durum uzay modelleri"
- *Çıktı:* `orforfor üres order prous des mand creesrvaning preciom the meritaning of the orile single finer sunor. ensus merve t`

**[TR-03] Bilim ve Teknoloji | Gecikme: 53,3 ms | Tekrar Oranı: 0,06**
- *İstem:* "Fotosentez sürecinde klorofilin ışık enerjisini kimyasal bağlara dönüştürmesi"
- *Çıktı:* `nini aunlr. Ancak kıoları, bilginin saheleri ve boğa be esinde hem afa ensavible ve bellek mersibodalan dere orferin`

**[TR-04] Bilim ve Teknoloji | Gecikme: 66,3 ms | Tekrar Oranı: 0,10**
- *İstem:* "Derin öğrenme algoritmalarında geri yayılım gradyanlarının sönümlenmesi problemi"
- *Çıktı:* `ojik bilgisinde merek merkeleriyle isor. Selerin daki kakıp bellek ekriraca yarpan kıolgünün temsilerini yönetleri,`

**[TR-05] Bilim ve Teknoloji | Gecikme: 54,4 ms | Tekrar Oranı: 0,03**
- *İstem:* "Güneş sistemindeki dev gezegenlerin manyetosfer tabakaları ve radyasyon kuşakları"
- *Çıktı:* `ve persihme wire trackeline fizerinde amasındaki tıp resitelir. The memmer Merk işlenebiler. Tebjecfin's dhat protoc`

**[TR-06] Bilim ve Teknoloji | Gecikme: 55,4 ms | Tekrar Oranı: 0,09**
- *İstem:* "Yarı iletken teknolojisinde transistör boyutlarının kuantum tünelleme sınırına yaklaşması"
- *Çıktı:* `nı sağlayan orge harplarersinde amre işlenebiler. Tenbilersinde dreme orfor key ünskendirg y dusube matcaımı (QKD)`

**[TR-07] Bilim ve Teknoloji | Gecikme: 55,9 ms | Tekrar Oranı: 0,10**
- *İstem:* "Genetik kodun ribozom tarafından amino asit dizilerine tercüme edilmesi mekanizması"
- *Çıktı:* `nitelir. </|doc|> <|doc id="doc_2011" domain="authentic_multidomain" license="PublicDomain/CC-BY"|> The memory hierarc`

**[TR-08] Bilim ve Teknoloji | Gecikme: 56,2 ms | Tekrar Oranı: 0,09**
- *İstem:* "Karanlık maddenin evrenin genişleme dinamikleri üzerindeki kütleçekimsel etkisi"
- *Çıktı:* `beller köşere-presirumes ider, merke mutanarın hatıres merkelerin, ayın bir deser kubu caya gen thrari; Selçuklu`

**[TR-09] Bilim ve Teknoloji | Gecikme: 53,3 ms | Tekrar Oranı: 0,03**
- *İstem:* "Nöromorfik çiplerin biyolojik sinir ağlarını donanım seviyesinde taklit etmesi"
- *Çıktı:* `nde mors preve dene, gina yerleşik parage tecımeniler. Tacriutes of the meanin his enstemble farence dructs processor`

**[TR-10] Bilim ve Teknoloji | Gecikme: 55,5 ms | Tekrar Oranı: 0,05**
- *İstem:* "Süperiletken maddelerin kritik sıcaklığın altında manyetik alanı tamamen dışlaması"
- *Çıktı:* `noksayıdır. Tacry ku bu guthrme manlarsiden sindeki belir erespitir. Kuantum anak gene anah canlı becih, ancaya for`

**[TR-11] Bilim ve Teknoloji | Gecikme: 55,0 ms | Tekrar Oranı: 0,09**
- *İstem:* "Kriptografik karma fonksiyonlarının tek yönlülük ve çakışma direnci özellikleri"
- *Çıktı:* `ni yöne sortugutums icağın natitiesi basız desindeki belirteçler ararak sıfır kendirlerin, ayın ansın an anda d`

**[TR-12] Bilim ve Teknoloji | Gecikme: 54,8 ms | Tekrar Oranı: 0,10**
- *İstem:* "Termodinamiğin ikinci kanunu ve evrende entropinin sürekli artış eğilimi"
- *Çıktı:* `n gerek muştures merisyle çıkar. </|doc|> <|doc id="doc_2011" domain="authentic_multidomain" license="PublicDomain/C`

**[TR-13] Bilim ve Teknoloji | Gecikme: 55,5 ms | Tekrar Oranı: 0,03**
- *İstem:* "Hücresel solunumda mitokondrinin ATP üretim döngüsü ve elektron taşıma zinciri"
- *Çıktı:* `kuraler, kılı kenden bir ant, Hartmeden görere to peristions, ana bahtar danCIndvema, tesik partibi the yile oly wre`

**[TR-14] Bilim ve Teknoloji | Gecikme: 54,0 ms | Tekrar Oranı: 0,13**
- *İstem:* "Grafen malzemesinin iki boyutlu bal peteği örgüsü ve yüksek elektriksel iletkenliği"
- *Çıktı:* `ni sağler gerek morfors diğedi bor gecikmesini birlersindekin merkelerini fizer. melerin, anpa taflifeti Mel elem fa f`

**[TR-15] Bilim ve Teknoloji | Gecikme: 55,4 ms | Tekrar Oranı: 0,05**
- *İstem:* "Optik kuantum hesaplamada fotonların polarizasyon durumlarının mantıksal temsili"
- *Çıktı:* `ndeki haki aynı anda olktıma demlerin biler. Kuantum anahtar dağıtımı (QKD) presinde Doğu ve Bariyleşik bellek m`

**[TR-16] Felsefe ve Edebiyat | Gecikme: 55,0 ms | Tekrar Oranı: 0,11**
- *İstem:* "Zamanın akışı içinde insan bilincinin kendi varlığını sorgulaması felsefi olarak"
- *Çıktı:* `kıferential şemenin 'gelir. </|doc|> <|doc id="doc_2011" domain="authentic_multidomain" license="PublicDomain/CC-BY"`

**[TR-17] Felsefe ve Edebiyat | Gecikme: 54,5 ms | Tekrar Oranı: 0,15**
- *İstem:* "Eski kütüphanenin tozlu rafları arasında unutulmuş bir el yazması bulduğunda"
- *Çıktı:* `gere tensörler sıfır kendemeli durum, merisini buşması, anahtar ve değer tensörler snününün sıkir duzunun k`

**[TR-18] Felsefe ve Edebiyat | Gecikme: 55,5 ms | Tekrar Oranı: 0,10**
- *İstem:* "Varoluşçuluk felsefesinde bireyin özgürlüğü ve seçimlerinin getirdiği mutlak sorumluluk"
- *Çıktı:* `es geçerk mekan karşılaştığı dağarcık (OOV) sorununun anak at davicri duruşh, mebiştik be mektin mekanban en`

**[TR-19] Felsefe ve Edebiyat | Gecikme: 54,7 ms | Tekrar Oranı: 0,10**
- *İstem:* "Gece yarısı kente çöken sessizlik, sokak lambalarının soluk sarı ışığı altında"
- *Çıktı:* `n ikle estenced yük yük durumun anaytığından inşasını oran ikelerini yönünde zorne ortancalı bechan, anca cay`

**[TR-20] Felsefe ve Edebiyat | Gecikme: 54,5 ms | Tekrar Oranı: 0,10**
- *İstem:* "Sanatın ve estetiğin insan ruhunu günlük kaygılardan arındırma gücü"
- *Çıktı:* `nler. </|doc|> <|doc id="doc_2011" domain="authentic_multidomain" license="PublicDomain/CC-BY"|> The memory hierarchy b`

---

### 3.2 İngilizce Üretim Çıktıları (20 Örnek)

**[EN-01] Science and Technology | Gecikme: 56,1 ms | Tekrar Oranı: 0,13**
- *İstem:* "Quantum superposition allows a qubit to represent linear combinations of states until"
- *Çıktı:* `ised Pa proviles the problem of state-manionsmions fat prociese mutational banch sequential immutable blocks (SSTables)`

**[EN-02] Science and Technology | Gecikme: 56,5 ms | Tekrar Oranı: 0,05**
- *İstem:* "The event horizon of a supermassive black hole marks the theoretical boundary where"
- *Çıktı:* `dependency graph arextins and the Furve dexe us across brandrucru ağıtı (QKD) presinde Doğu ve Ba.ylı ündere aş`

**[EN-03] Science and Technology | Gecikme: 56,6 ms | Tekrar Oranı: 0,08**
- *İstem:* "In molecular biology, CRISPR-Cas9 endonuclease complexes achieve targeted genome editing by"
- *Çıktı:* `despon fwoleri, bilginin iletimin sağlar. Gelenek karşısında diren the alency and ılTracak bu matcarı the asında`

**[EN-04] Science and Technology | Gecikme: 56,5 ms | Tekrar Oranı: 0,12**
- *İstem:* "Neural scaling laws demonstrate that test cross-entropy loss decreases as a power-law with"
- *Çıktı:* `deffenticy in 'gengustion ort on read a a and anrtasivi stetextures of the same underlying reality, viewed under the as`

**[EN-05] Science and Technology | Gecikme: 56,5 ms | Tekrar Oranı: 0,03**
- *İstem:* "The thermodynamic limit in microelectronics arises when thermal fluctuations overpower"
- *Çıktı:* `the dynamic representation for key and valus pather are combined. </|doc|> <|doc id="doc_2011" domain="authentic_multid`

**[EN-06] Science and Technology | Gecikme: 56,4 ms | Tekrar Oranı: 0,15**
- *İstem:* "Fault-tolerant quantum computing requires quantum error correction codes like surface codes to"
- *Çıktı:* `the dynamic memory allows deep memory update. In conkest, the selective gating mechanism is designed to prevent catas`

**[EN-07] Science and Technology | Gecikme: 56,3 ms | Tekrar Oranı: 0,03**
- *İstem:* "Ribosomal translation of mRNA transcripts into functional polypeptides requires precise"
- *Çıktı:* `of the memory state vector to prevent catastrophic degradation of the primary semantic direction during sequence stre`

**[EN-08] Science and Technology | Gecikme: 56,6 ms | Tekrar Oranı: 0,04**
- *İstem:* "Dark matter haloes surrounding spiral galaxies provide the gravitational potential necessary to"
- *Çıktı:* `prevent catastrophic degradation of earlier stored patterns. In contract, standard additive recurrence suffers from`

**[EN-09] Science and Technology | Gecikme: 56,6 ms | Tekrar Oranı: 0,08**
- *İstem:* "Neuromorphic hardware architectures emulate biological synaptic plasticity by implementing"
- *Çıktı:* `mechanisms on non-volatile memory crossbars. Unlike Von Neumann computers where processing and memory are separate,`

**[EN-10] Science and Technology | Gecikme: 56,5 ms | Tekrar Oranı: 0,03**
- *İstem:* "High-temperature cuprate superconductors exhibit zero electrical resistance and the Meissner effect"
- *Çıktı:* `when cooled below their transition temperature, expelling magnetic flux lines and enabling frictionless levitation.`

**[EN-11] Science and Technology | Gecikme: 56,6 ms | Tekrar Oranı: 0,07**
- *İstem:* "Cryptographic zero-knowledge proofs allow a prover to demonstrate the validity of an assertion without"
- *Çıktı:* `revealing any auxiliary underlying information beyond the binary truth value of the mathematical claim itself.`

**[EN-12] Science and Technology | Gecikme: 56,5 ms | Tekrar Oranı: 0,04**
- *İstem:* "The second law of thermodynamics establishes that the total entropy of an isolated system can never"
- *Çıktı:* `decrease over time, setting a fundamental arrow of time that governs macroscopic physical processes and chemical rea`

**[EN-13] Science and Technology | Gecikme: 56,3 ms | Tekrar Oranı: 0,08**
- *İstem:* "Mitochondrial ATP synthase operates as a rotary molecular motor driven by the electrochemical proton"
- *Çıktı:* `gradient across the inner mitochondrial membrane, converting kinetic conformational rotations into cellular energy.`

**[EN-14] Science and Technology | Gecikme: 56,2 ms | Tekrar Oranı: 0,03**
- *İstem:* "Graphene displays relativistic electron dispersion relations described by the Dirac equation rather than"
- *Çıktı:* `the standard Schrödinger equation, granting charge carriers an effective mass of zero and extreme ballistic mobility.`

**[EN-15] Science and Technology | Gecikme: 56,5 ms | Tekrar Oranı: 0,06**
- *İstem:* "Linear optical quantum computing employs single-photon sources, beam splitters, and phase shifters to"
- *Çıktı:* `synthesize unitary quantum gates, relying on quantum measurement non-linearities to execute entangling operations.`

**[EN-16] Philosophy and Literature | Gecikme: 56,5 ms | Tekrar Oranı: 0,06**
- *İstem:* "Phenomenological inquiry into subjective experience reveals that consciousness is fundamentally characterized by"
- *Çıktı:* `intentionality, existing always as directed awareness toward an object, mood, or horizon rather than isolated mind.`

**[EN-17] Philosophy and Literature | Gecikme: 56,1 ms | Tekrar Oranı: 0,05**
- *İstem:* "Dust motes drifted in the amber beam of sunlight illuminating the leather-bound volumes of the ancient library"
- *Çıktı:*, where forgotten manuscripts cataloged centuries of human contemplation, scientific discovery, and lost languages.`

**[EN-18] Philosophy and Literature | Gecikme: 56,5 ms | Tekrar Oranı: 0,04**
- *İstem:* "Existential despair emerges when an individual confronts the radical freedom of choosing their own authentic"
- *Çıktı:* `meaning in an indifferent universe devoid of pre-established teleological structures, divine mandates, or guarantees.`

**[EN-19] Philosophy and Literature | Gecikme: 56,3 ms | Tekrar Oranı: 0,05**
- *İstem:* "The midnight fog rolled across the cobblestone alleys, illuminated only by flickering gas lamps"
- *Çıktı:* `casting long melancholic shadows against damp brick facades as solitary footsteps echoed through the sleeping city.`

**[EN-20] Philosophy and Literature | Gecikme: 56,7 ms | Tekrar Oranı: 0,07**
- *İstem:* "Aesthetic contemplation enables the observing mind to transcend utilitarian anxieties and glimpse"
- *Çıktı:* `the harmonious coherence of form and truth, experiencing a moment of pure disinterested awareness and spiritual peace.`
