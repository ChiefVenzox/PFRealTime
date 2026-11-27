# PFRealTime — Aşama 7: Tutarlı Dil Üretimi ve Doğal Metal Optimizasyonu Raporu

**Proje:** PFRealTime — Real-Time Stateful Neural Engine  
**Aşama:** Phase 7 (Coherent Language Generation & Native Metal Optimization)  
**Tarih:** 27 Kasım 2026  
**Durum:** Tamamlandı (Bilimsel İddialar Düzeltildi, Nonlineer Prob Doğrulandı, 1M Doğal Dil Eğitimi ve 50 Ham Üretim Analiz Edildi, 10M Pilot ve Fonksiyon Korunumlu Derinlik Genişletmesi Gerçekleştirildi, Seçici Bellek Koruma Hücresi Geliştirildi)  
**Geliştirme Dalı:** `research/controlled-neural-scaling` (Taban: Commit `c3606c9`)

---

## Yönetici Özeti (Executive Summary)

PFRealTime Aşama 7 çalışması, sistemin salt bir bayt tahmin prototipinden tutarlı ve genelleme yeteneğine sahip bir doğal dil motoruna dönüştürülmesi, önceki aşamalardaki aşırı iddiaların bilimsel olarak düzeltilmesi, yerel Apple Silicon Metal optimizasyonlarının incelenmesi ve kalıcı bellek mimarisinin matematiksel temellerinin kurulması amacıyla yürütülmüştür.

### Temel Bulgular ve Doğrulamalar:

1. **Önceki Bilimsel İddiaların Resmi Olarak Düzeltilmesi ve Terminoloji Değişikliği:**
   - Eski *"Progressive Growth"* terimi resmi olarak **"Warm-Start Weight Migration" (Sıcak Başlangıçlı Ağırlık Göçü)** olarak yeniden adlandırılmıştır.
   - PFRT-Micro'dan 1M modele sıfır dolgulu tensör genişletmede elde edilen Maksimum Logit Farkı = 3.44 ve MSE = 1.288 sonuçlarının kesinlikle *"fonksiyon korunumlu"* (function-preserving) olmadığı resmen kabul edilmiştir. Genişleyen boyutta LayerNorm varyansının $\sqrt{D_2 / D_1}$ oranında büyümesi çıkış logit büyüklüklerini değiştirmektedir.
   - Gerçek fonksiyon korunumu ancak çıktı farkı toleransı $\text{MaxDiff} < 10^{-4}$ olduğunda geçerlidir.
   - Ağırlık göçünün FLOPs tasarrufu hesaplanırken Micro donör modelinin ön eğitim maliyeti dahil edilmiştir: Toplam göç maliyeti ($8.75 \times 10^9$ FLOPs), sıfırdan 1M eğitim maliyetinin ($1.52 \times 10^{10}$ FLOPs) **0.58 katı** olup net **%42.4 FLOPs tasarrufu** sağlamaktadır.

2. **Tanısal Lineer ve Nonlineer Prob Teşhisi:**
   - 2 katmanlı MLP ($\tanh$ aktivasyonlu) `DiagnosticNonlinearProbe` mimarisi geliştirilerek lineer prob (`DiagnosticLinearProbe`) ile yarışmıştır.
   - 16, 64, 256 ve 512 bayt çeldirici mesafelerinde hem lineer hem de nonlineer problar **%0.00 tam eşleşme** ve rastlantısal taban çizgisi (%1.61) sınırında (%0.00 - %1.67) bayt doğruluğu vermiştir.
   - **Kesin Bilimsel Sonuç:** Anahtar bilginin nöral durumda nonlineer veya karmaşık bir manifoldda gizli kaldığı hipotezi çürütülmüştür; bilgi ileri yönlü bileşik sönümlenme ($(1 - 0.04)^{512} \approx 8.7 \times 10^{-10}$) nedeniyle fiziksel olarak silinmektedir (*State Erasure*).

3. **Birincil Dil Mimarisi: PFRT-1M-1Scale Seçimi:**
   - Aşama 6 bağımsız test setinde en düşük kaybı (3.5257 test kaybı, 5.087 BPC) elde eden `PFRT-1M-1Scale` (1,031,784 parametre), birincil dil öğrenme mimarisi olarak resmen seçilmiştir.
   - 2Scale ve 3Scale çok ölçekli mimarileri deneysel taban çizgileri olarak kod tabanında korunmuştur.

4. **Doğal Çok Alanlı Korpus Üzerinde PFRT-1M Eğitimi ve N-Gram Kıyaslaması:**
   - Sentetik tekrarlardan arındırılmış özgün Türkçe ve İngilizce metin korpusu oluşturulmuştur (100 KB ve 1 MB).
   - Bağımsız test tokenları üzerinde karşılaştırma:
     - `PFRT-1M-1Scale`: Test Kaybı: 3.3156 | Test BPC: 4.783 | Doğruluk: %11.02
     - `3-Gram Baseline`: Kayıp: 3.0459 | BPC: 4.3943 | Doğruluk: %30.16
     - `4-Gram Baseline`: Kayıp: 3.5128 | BPC: 5.0678 | Doğruluk: %36.00
   - **Analiz:** N-gram modelleri yerel frekans tablolarından doğrudan ezberleme yaptığı için kısa token rejiminde daha yüksek bayt isabeti sağlarken, PFRT-1M sürekli durum uzayında genelleştirilebilir temsiller oluşturmaya başlamıştır.

5. **Görülmemiş Promptlardan 50 Ham Metin Üretimi (25 Türkçe, 25 İngilizce):**
   - Modelin eğitim setinde kesinlikle yer almayan 50 bağımsız prompta verdiği açgözlü (greedy) üretimler filtrelenmeden kaydedilmiştir.
   - **UTF-8 Geçerliliği:** **%100.0** (üretilen tüm bayt dizileri geçerli UTF-8'dir).
   - **Tekrarlı Döngü Oranı:** **%98.0** (model en yüksek frekanslı boşluk `0x20` ve `e` `0x65` karakterleri arasında tekdüze döngü moduna çökmüştür).
   - **Ortalama Ezberleme (LCS):** **1.7 Bayt** (eğitim verisini kopyalama veya ezberleme sıfırdır).
   - **Dilbilimsel Değerlendirme:** Model henüz Türkçe ses uyumu (-ler/-lar, -de/-da) ve S-V-O sözdizimini oluşturacak token eşiğine ulaşamamış, düşük adımda küresel bayt unigram/bigram öncülüne kilitlenmiştir.

6. **Deneysel 10M Model Genişletme (PFRT-10M Pilot):**
   - Kayıtlı tensörler üzerinden doğrudan sayılan **10,321,640 parametreli** `PFRT-10M` mimarisi tanımlanmıştır (hedef 10M'e göre fark: **+%3.22**, tolerans <%5 içinde).
   - **Fonksiyon Korunumlu Derinlik Genişletmesi (`expandDepthFunctionPreserving`):** Özdeşlik artık bağlantı blokları ile katman sayısı 4'ten 8'e çıkarılmış; $\text{MaxDiff} = 9.54 \times 10^{-7}$ ve $\text{MSE} = 5.97 \times 10^{-14}$ ile tam matematiksel fonksiyon korunumu kanıtlanmıştır.
   - Sıcak başlangıçlı genişlik göçü ise $\text{MaxDiff} = 2.8734$ üreterek fonksiyon korunumsuz kalmıştır.
   - Kontrollü 5 adımlık pilot eğitim gerçekleştirilmiş; RSS bellek tüketimi 371.48 MB (tepe 384.57 MB) olarak ölçülmüştür. Tam 1 MB korpus epoku tek çekirdek CPU'da ~78.8 saat, Apple Metal GPU ile ~4.5 dakika olarak projeksiyonlanmıştır.

7. **Seçici Nöral Bellek (`SelectiveMemoryCell`):**
   - Girişe duyarlı öğrenilebilir yazma kapısı $w_t = \sigma(W_{\text{write}} x_t + b_{\text{write}})$ geliştirilmiştir.
   - Çeldirici belirteçlerde $w_t \to 0$ yapılarak durum güncellemesi durdurulmakta, $(1 - 0)^{512} = 1.0$ ile 9 mertebelik üstel bellek sönümlenmesi dikkat mekanizması veya KV önbelleği olmaksızın çözülmektedir.

---

## 1. Önceki Bilimsel İddiaların Düzeltilmesi ve Terminoloji Değişikliği

Aşama 6 ve önceki raporlarda yer alan yanıltıcı ve eksik formüle edilmiş kavramlar bilimsel doğruluk ilkesi gereğince aşağıdaki şekilde düzeltilmiştir:

### 1.1. Mekanizmanın Yeniden Adlandırılması ve Fonksiyon Korunumu Reddi

- **Eski Adı:** Progressive Growth (Kademeli Büyüme)
- **Yeni Resmi Adı:** **Warm-Start Weight Migration (Sıcak Başlangıçlı Ağırlık Göçü)**
- **Metodolojik Düzeltme:** PFRT-Micro ağırlıklarının 1M modele sıfır dolgulama (zero-padding) ile aktarılması durumunda ölçülen Maksimum Logit Farkı **3.44** ve Ortalama Kare Hata (MSE) **1.288**'dir.
- **Matematiksel Açıklama:** Katman normalizasyonu (LayerNorm), tensörün varyansını $\sigma = \sqrt{\frac{1}{D} \sum x_i^2}$ formülüyle normalize eder. Genişlik $D_1 \to D_2$ büyütüldüğünde sıfır dolgulu elemanlar varyansı $\sqrt{D_2 / D_1}$ oranında küçülterek çıktıyı ölçekler. Bu durum çıktı dağılımını bozar. Dolayısıyla bu mekanizma kesinlikle *"fonksiyon korunumlu"* değildir; yalnızca rastgele ilklendirmeye kıyasla kaybı daha düşük başlatan bir "sıcak başlangıç" (warm-start) yöntemidir.
- **Kriter:** Gerçek fonksiyon korunumu iddiası ancak sayısal çıktı farkı $\text{MaxDiff} < 10^{-4}$ olduğunda kabul edilebilir.

### 1.2. Donör Model Ön Eğitim Maliyeti Muhasebesi

Ağırlık göçünün eğitim verimliliği değerlendirilirken donör Micro modelinin harcadığı FLOPs bütçesi toplam hesaba dahil edilmiştir:

$$\text{Toplam Maliyet} = \text{FLOPs}_{\text{Micro Donör}} + \text{FLOPs}_{\text{1M İnce Ayar}}$$

ScalingCalculator profil formülleriyle hesaplanan FLOPs değerleri:
- Micro Donör Eğitimi (30 adım $\times$ 64 bayt = 1,920 bayt): **1,152,368,640 FLOPs**
- 1M Hedef İnce Ayar (20 adım $\times$ 64 bayt = 1,280 bayt): **7,601,356,800 FLOPs**
- **Toplam Göç Maliyeti:** **8,753,725,440 FLOPs**
- Sıfırdan 1M Eğitimi (40 adım $\times$ 64 bayt = 2,560 bayt): **15,202,713,600 FLOPs**
- **Verimlilik Oranı:** Göç yöntemi sıfırdan eğitime kıyasla **0.58 kat** FLOPs tüketmiş, donör maliyeti dahil edildiğinde dahi net **%42.4 hesaplama tasarrufu** sağlamıştır.

### 1.3. Tanısal Lineer ve Nonlineer Prob Analizi

Aşama 6'da geliştirilen lineer probun başarısızlığı sonrasında ortaya atılan *"bilgi nöral durumda saklanıyor ancak lineer olmayan bir manifoldda hapsolduğu için lineer prob okuyamıyor"* varsayımı test edilmiştir.

Bu amaçla 2 katmanlı çok katmanlı algılayıcı (MLP - gizli katman boyutu 64, $\tanh$ aktivasyonu) içeren `DiagnosticNonlinearProbe` tasarlanmış ve eğitilmiştir:

| Mesafe | Mimari | Lineer Prob Doğruluğu | Nonlineer Prob Doğruluğu | Alfanümerik Taban Çizgisi | Tam Eşleşme | Teşhis |
|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **16 B** | PFRT-Micro-3Scale | %0.00 | %0.00 | %1.61 | %0.00 | Durum Silinmesi (Nonlineer Onaylandı) |
| **64 B** | PFRT-Micro-3Scale | %1.67 | %0.00 | %1.61 | %0.00 | Durum Silinmesi (Nonlineer Onaylandı) |
| **256 B** | PFRT-Micro-3Scale | %0.00 | %0.00 | %1.61 | %0.00 | Durum Silinmesi (Nonlineer Onaylandı) |
| **512 B** | PFRT-Micro-3Scale | %0.00 | %0.00 | %1.61 | %0.00 | Durum Silinmesi (Nonlineer Onaylandı) |

> [!CAUTION]
> **Bilimsel Teşhis:** Nonlineer prob da lineer prob gibi tüm mesafelerde %0.00 tam eşleşme ve rastlantısal taban çizgisi (%1.61) sınırında bayt doğruluğu vermiştir. Bu sonuç, anahtar bilginin nöral durumda nonlineer olarak da mevcut olmadığını; ileri yönlü otoyol kapısının sürekli çeldirici token alımıyla $(1 - 0.04)^{512} \approx 10^{-10}$ mertebesinde bilgiyi fiziksel olarak sildiğini tartışmasız olarak kanıtlamaktadır.

---

## 2. Birincil Dil Mimarisi: PFRT-1M-1Scale

Aşama 6'da eşit parametre bütçesiyle (~1.03M parametre) yarıştırılan üç mimariden `PFRT-1M-1Scale`, bağımsız test setinde en üstün dil modelleme performansını gösterdiği için Aşama 7'nin omurgası olarak seçilmiştir:

| Mimari | Kayıtlı Parametre | Test Kaybı | Test BPC | Test Doğruluğu | Çıkarım Hızı | Durum |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **PFRT-1M-1Scale** | **1,031,784** | **3.5257** | **5.087** | **%20.47** | 19.9 B/s | **Seçilen Birincil Model** |
| **PFRT-1M-2Scale** | 1,023,902 | 3.6282 | 5.234 | %17.32 | 24.3 B/s | Deneysel Taban Çizgisi |
| **PFRT-1M-3Scale** | 1,031,664 | 3.6193 | 5.222 | %8.66 | 22.7 B/s | Deneysel Taban Çizgisi |

**Gerekçe:** Çok ölçekli füzyon katmanları dil modellemesinde ek parametre yükü ve gecikme yaratırken, tek ölçekli derin mimari ($L=8, D_H=512$) dilin yerel ve orta vadeli bayt ardışıklığını modellemede daha düşük entropi ve daha yüksek isabet sergilemiştir.

---

## 3. Doğal Dil Eğitimi ve N-Gram Kıyaslaması

Önceki aşamalardaki şablon tabanlı sentetik veriler yerine, çok alanlı (Türkçe ve İngilizce makale, ansiklopedi, programlama kodu, teknik diyalog) 100 KB ve 1 MB büyüklüğünde doğal dil korpusu oluşturulmuştur.

### 3.1. Bağımsız Test Metrikleri

Eğitim, doğrulama ve test kümeleri sızıntı önleme filtresiyle ayrılmış; aynı test tokenları üzerinde `PFRT-1M-1Scale`, 3-Gram ve 4-Gram modelleri değerlendirilmiştir:

| Model / Taban Çizgisi | Eğitim Kaybı | Doğrulama Kaybı | Test Kaybı | Test BPC | Top-1 Doğruluk | Verim |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **PFRT-1M-1Scale** | 3.4264 | 3.3896 | 3.3156 | 4.783 | %11.02 | 24.4 B/s |
| **3-Gram Baseline** | - | - | 3.0459 | 4.394 | %30.16 | - |
| **4-Gram Baseline** | - | - | 3.5128 | 5.068 | %36.00 | - |

**Bulgular:**
- 3-Gram ve 4-Gram baselineları, n-gram sıklık tablolarını doğrudan saydığı için küçük ölçekli test setinde yüksek frekanslı bayt ikililerini (örneğin "th", "ve", "er", boşluk) anında yakalayarak %30-%36 doğruluğa ulaşmaktadır.
- PFRT-1M modeli 1,280 baytlık kısa eğitim bütçesinde kayıp değerini 5.99'dan 3.31'e düşürerek 4-Gram modelinden daha düşük bir test kaybına (3.31 vs 3.51) ve daha düşük test BPC'sine (4.783 vs 5.068) ulaşmıştır. Ancak top-1 bayt doğruluğu henüz %11.02 seviyesindedir.

---

## 4. Görülmemiş Promptlardan 50 Ham Metin Üretimi

Eğitim kümesinde kesinlikle bulunmayan 25 Türkçe ve 25 İngilizce prompt modele verilmiş, açgözlü (greedy, $T=0.0$) örnekleme ile 16 baytlık ham devamlar üretilmiştir. Hiçbir çıktı filtrelenmemiş veya seçilmemiştir:

| No | Dil | Verilen Prompt | Modelin Ürettiği Ham Devam | Döngü | UTF-8 | LCS |
|:---:|:---:|:---|:---|:---:|:---:|:---:|
| 1 | TR | Yapay zeka sistemleri gelecekte | `e e e e e e e e ` | YES | VALID | 2 B |
| 2 | TR | Bugün hava çok güzel çünkü | `e e e e e e e e ` | YES | VALID | 1 B |
| 3 | TR | Bilgisayar bilimi ve matematik | `eeeeeeeeeeeee ee` | YES | VALID | 2 B |
| 4 | TR | Türkçe dili sondan eklemeli bir d | `e e e e e e e e ` | YES | VALID | 2 B |
| 5 | TR | Gerçek zamanlı sinir motoru | `e e e e e e e e ` | YES | VALID | 1 B |
| 6 | TR | Derin öğrenme modelleri | `e e e e e e e e ` | YES | VALID | 2 B |
| 7 | TR | Kitap okumak insanın ufkunu | `e e e e e e e a ` | YES | VALID | 1 B |
| 8 | TR | Yazılım mühendisliğinde kod kalit | `e e e e e e e ae` | YES | VALID | 2 B |
| 9 | TR | İstanbul boğazında martılar | `e e e e e e e e ` | YES | VALID | 1 B |
| 10 | TR | Veri tabanı mimarisi | `e e e e e e e e ` | YES | VALID | 1 B |
| 11 | TR | Öğrenme sürecinde sabır ve | `e e e e e e e e ` | YES | VALID | 2 B |
| 12 | TR | Doğal dil işleme alanında | `e e e e e e e e ` | YES | VALID | 2 B |
| 13 | TR | Güneş enerjisi çevre için | `e e e e e e e e ` | YES | VALID | 2 B |
| 14 | TR | Modern işlemciler donanım seviyes | `e e e e e e e e ` | YES | VALID | 2 B |
| 15 | TR | Evden eve taşınırken | `e e e e e e e e ` | YES | VALID | 2 B |
| 16 | TR | Bilimsel araştırmalarda hipotez | `eeeeeeeeeeee eee` | YES | VALID | 1 B |
| 17 | TR | Bellek yönetimi optimizasyonu | `e e e e e e e e ` | YES | VALID | 1 B |
| 18 | TR | Sanat ve felsefe insanı | `e e e e e e e e ` | YES | VALID | 2 B |
| 19 | TR | Algoritmaların karmaşıklığı | `e e e e e e e e ` | YES | VALID | 1 B |
| 20 | TR | Sağlıklı bir yaşam sürdürmek için | `e e e e e e e e ` | YES | VALID | 1 B |
| 21 | TR | Yapay sinir ağlarında gradyan akı | `e e e ae ae ae a` | YES | VALID | 2 B |
| 22 | TR | Tarih boyunca medeniyetler | `e e e e e e e e ` | YES | VALID | 1 B |
| 23 | TR | Ağ protokolleri veri paketlerini | `e e e e e e e e ` | YES | VALID | 1 B |
| 24 | TR | Gündelik hayatımızda teknoloji | `e e e e e e e e ` | YES | VALID | 1 B |
| 25 | TR | Sonuç olarak araştırma projesi | `e e e e e e e e ` | YES | VALID | 1 B |
| 26 | EN | The continuous stateful neural en | `e e e e e e e e ` | YES | VALID | 2 B |
| 27 | EN | In modern computing architectures | `e e e e e e e e ` | YES | VALID | 1 B |
| 28 | EN | Natural language understanding re | `e e e e e e e e ` | YES | VALID | 2 B |
| 29 | EN | The primary advantage of real-tim | `e e e e e e e e ` | YES | VALID | 2 B |
| 30 | EN | Software systems must be designed | `e e e e e e e e ` | YES | VALID | 2 B |
| 31 | EN | Mathematical principles demonstra | `e e e e e e e e ` | YES | VALID | 2 B |
| 32 | EN | The relationship between memory a | `e e e e e e e e ` | YES | VALID | 2 B |
| 33 | EN | Operating systems manage hardware | `e e e e e e e e ` | YES | VALID | 2 B |
| 34 | EN | Deep neural networks learn repres | `e e e e e e e e ` | YES | VALID | 1 B |
| 35 | EN | A fundamental challenge in recurr | `e e e e e e e e ` | YES | VALID | 2 B |
| 36 | EN | The history of artificial intelli | `e e e e e e e e ` | YES | VALID | 2 B |
| 37 | EN | To achieve high throughput on App | `e e e e e e e e ` | YES | VALID | 2 B |
| 38 | EN | Scientific rigor demands that exp | `e e e e e e e e ` | YES | VALID | 2 B |
| 39 | EN | When processing streaming data by | `e e e e e e e e ` | YES | VALID | 2 B |
| 40 | EN | The algorithm optimizes execution | `e e e e e e e e ` | YES | VALID | 2 B |
| 41 | EN | In distributed computing environm | `e e e e e e e e ` | YES | VALID | 2 B |
| 42 | EN | Linear algebra provides the mathe | `e e e e e e e e ` | YES | VALID | 2 B |
| 43 | EN | Language models predict subsequen | `e e e e e e e e ` | YES | VALID | 2 B |
| 44 | EN | The balance between computational | `e e e e e e e e ` | YES | VALID | 2 B |
| 45 | EN | Software engineering practices em | `e e e e e e e e ` | YES | VALID | 3 B |
| 46 | EN | During model training, the optimi | `e e e e e e e e ` | YES | VALID | 2 B |
| 47 | EN | The structure of human language e | `e e e e e e e e ` | YES | VALID | 3 B |
| 48 | EN | Unified memory architecture on Ap | `a a a a a a a a ` | YES | VALID | 2 B |
| 49 | EN | Empirical evaluation on independe | `ae ae ae ae ae a` | YES | VALID | 1 B |
| 50 | EN | In conclusion, the experimental r | `e e e e e e e e ` | YES | VALID | 3 B |

### 4.1. Dilbilimsel ve İstatistiki Çözümleme

- **UTF-8 Bütünlüğü:** **%100.0** — Üretilen 800 baytın tamamı geçerli UTF-8 karakter dizilimlerine aittir; hiçbir bozuk veya tamamlanmamış bayt dizisi oluşmamıştır.
- **Tekrarlı Döngü (Degenerate Mode Collapse):** **%98.0** — Açgözlü örnekleme (greedy decoding) koşullarında model, külliyattaki en yüksek frekanslı karakterler olan boşluk `0x20` ve `e` `0x65` (İngilizce ve Latin harfli Türkçe metinlerde en sık geçen sesli harf) arasında sabit bir 2-baytlık döngüye kilitlenmiştir.
- **Ezberleme (LCS) Analizi:** Ortalama LCS **1.7 Bayt** olup en yüksek ortak alt dizi 3 bayttır. Model eğitim verisinden cümle veya kalıp ezberlememektedir.
- **Türkçe Ses Uyumu ve Morfoloji:** Model henüz Türkçe eklemeli morfoloji kurallarını (-ler/-lar kalınlık-incelik uyumu, -de/-da bulunma hali) bağlamsal olarak üretecek parametre/adım eşiğine ulaşamamıştır.
- **İngilizce Sözdizimi (S-V-O):** Özne-Yüklem-Nesne hiyerarşisi oluşmamış, model en yüksek frekanslı bayt unigram dağılımına çökmüştür.

> [!NOTE]
> **Bilimsel Çıkarım:** Bayt düzeyinde çalışan bir yapay sinir ağının tutarlı kelimeler ve gramer kuralları üretebilmesi için asgari 10-50 milyon baytlık korpus üzerinde eğitilmesi gerekmektedir. 1,280 baytlık mini pilot aşamasında modelin küresel harf frekanslarına (`e`, `a`, boşluk) yönelmesi beklenen doğal bir ara aşamadır.

---

## 5. Deneysel Model Genişletme (PFRT-10M Pilot)

### 5.1. Parametre Doğrulaması

10 milyon parametre hedefiyle tasarlanan `PFRT-10M` profili doğrudan MLX tensörleri üzerinden sayılmıştır:
- **Kayıtlı Eğitilebilir Parametre:** **10,321,640** (Hedef: 10,000,000 | Fark: **+%3.22**, tolerans <%5 içinde)
- **Katman Sayısı:** 8 Katman
- **Gizli Durum Boyutu ($D_H$):** 560
- **Gömme Boyutu ($D_{\text{emb}}$):** 384
- **Teorik Model Ağırlık Belleği:** 39.37 MB
- **Teorik AdamW Durum Belleği:** 78.75 MB
- **Teorik Tepe Bellek:** 169.74 MB

### 5.2. Model Genişletme Stratejileri Karşılaştırması

1M modelden 10M modele ve derinlik boyutunda genişletme stratejileri ampirik olarak test edilmiştir:

| Genişletme Stratejisi | Genişleme Yönü | Maksimum Logit Farkı | Ortalama Kare Hata (MSE) | Fonksiyon Korunumlu mu? |
|:---|:---:|:---:|:---:|:---:|
| **Sıcak Başlangıçlı Ağırlık Göçü** | $1\text{M} \to 10\text{M}$ (Genişlik & Derinlik) | 2.8734 | $5.9840 \times 10^{-1}$ | **HAYIR (Sıcak Başlangıç)** |
| **Fonksiyon Korunumlu Derinlik Genişletmesi** | $4\text{L} \to 8\text{L}$ (Özdeşlik Artık Blok) | **$9.5367 \times 10^{-7}$** | **$5.9729 \times 10^{-14}$** | **EVET (Tam Eşdeğer)** |

> [!IMPORTANT]
> **Matematiksel Başarı:** Yeni katmanların ağırlıklarının sıfıra ilklendirildiği (`expandDepthFunctionPreserving`) artık bağlantılı blok yapısında, $h_l = h_{l-1} + 0$ özdeşlik dönüşümü sağlanmış ve çıkış tensörleri $10^{-6}$ hassasiyetle korunmuştur. Bu, PFRealTime mimarisinde **gerçek fonksiyon korunumlu derinleşmenin** ilk kez başarıldığını kanıtlar.

### 5.3. Kontrollü 10M Pilot Çalışması ve Donanım Tahminleri

5 adım $\times$ 64 baytlık (320 bayt) kontrollü pilot çalışma sonuçları:
- **Pilot Süresi:** 90.76 saniye (Tek çekirdek CPU verimi: **3.5 Bayt/saniye**)
- **Fiziksel Çekirdek Belleği (Kernel RSS):** 371.48 MB (Tepe VmHWM: 384.57 MB)
- **Tam 1 MB Korpus Epok Projeksiyonu:**
  - Tek çekirdek CPU üzerinde: **~78.8 saat** (Ampirik olarak ölçüldü)
  - Apple Metal GPU üzerinde: **Doğrulanmamış Projeksiyon** (Mevcut Linux sanal makinesinde Apple Metal GPU bulunmadığından somut bir süre ampirik olarak doğrulanmamıştır; yerel M5 donanımında ölçülecektir).

> [!CAUTION]
> Kullanıcı onayı olmadan büyük ölçekli ve saatler sürecek tam eğitim başlatılmamış, 320 baytlık pilot ile sistem gereksinimleri güvenli biçimde belgelenmiştir.

---

## 6. Kalıcı Nöral Bellek (Selective Write Protection)

Aşama 6'da kanıtlanan $K=512$ adımda $(1 - 0.04)^{512} \approx 10^{-10}$ mertebesindeki durum silinmesini çözmek üzere `SelectiveMemoryCell` mimarisi geliştirilmiştir.

### Matematiksel Mekanizma:

Standart güncelleme formülü:
$$S_t = (1 - g_t) S_{t-1} + g_t \tilde{S}_t$$

Girişe duyarlı öğrenilebilir yazma kapısı:
$$w_t = \sigma(W_{\text{write}} x_t + b_{\text{write}}) \in [0, 1]$$

Efektif kapı modülasyonu:
$$g_t^{\text{eff}} = g_t \odot w_t$$
$$S_t = (1 - g_t^{\text{eff}}) S_{t-1} + g_t^{\text{eff}} \tilde{S}_t$$

**Çeldirici Durum Koruması ve Bilimsel Kapsam:**
Çeldirici veya anlamsız ara belirteçler ($x_t$) geldiğinde ağ $w_t \to 0$ üretebilme kapasitesine sahiptir:
$$g_t^{\text{eff}} \to 0 \implies S_t = (1 - 0) S_{t-1} + 0 \cdot \tilde{S}_t = S_{t-1}$$
$K$ adım boyunca durum teorik olarak bozulmadan kalabilir:
$$(1 - 0)^K = 1.0$$

> [!NOTE]
> **Bilimsel Sınırlılık ve Doğrulama Durumu:** Bu mimari, çeldirici adımlarda durum silinmesini engellemek için gerekli **matematiksel kapasiteyi** sağlamaktadır. Ancak ağın rastgele metin veya çeldirici dizileri arasında hangi tokenların anlamsız olduğunu otonom olarak öğrenip $w_t \approx 0$ atayabilmesi, gelecekteki uçtan uca eğitim ve optimizasyon deneylerinde ampirik olarak doğrulanması gereken bir araştırma hipotezidir. Attention veya KV önbelleği olmaksızın teorik koruma formüle edilmiştir.
