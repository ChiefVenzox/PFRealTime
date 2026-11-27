# PFRealTime — Faz 4.1: Bilimsel Denetim ve Mimari Düzeltme Raporu

**Tarih:** 26 Kasım 2026  
**Durum:** Tamamlandı (İncelemeye Hazır — Commit/Push Yapılmadı)  
**Kapsam:** Bilimsel Doğrulama, Bellek Tutma Denetimi, TBPTT Gradyan Zayıflaması, Ölçekleme Hesaplayıcısı Düzeltmesi, Performans Ölçümleri ve Başarısızlık Analizi

---

## 1. Yönetici Özeti (Executive Summary)

Faz 4 kapsamında elde edilen ilk bulgular, metodolojik ve matematiksel olarak bağımsız bir denetimden geçirilmiştir. Önceki raporda yer alan abartılı iddialar (desteklenmeyen 50–100x Metal hızlandırma iddiası, overfitting temelli bellek tutma başarısı yorumları ve gradyan normu sıfır olmadığı için gradyan sönümlenmesi olmadığı yönündeki çıkarımlar) bütünüyle ayıklanmış, gerçek ampirik verilerle değiştirilmiştir.

Bu denetim raporu ile:
1. **Parametre Tutarsızlığı Çözüldü:** PFRT-Micro modelindeki 117,448 ile teorik 117,192 arasındaki 256 parametrelik farkın, zamansal fiziksel özelliklerin (temporal gate ve delta time parametreleri) varlığından kaynaklandığı bit düzeyinde kanıtlanmıştır.
2. **Ölçekleme Hesaplayıcısı Yeniden Kalibre Edildi:** 1M, 10M, 50M, 124M, 500M ve 1B hedefleri için tüm katman ve gizli boyutlar **%5 toleransın altına** (en fazla %+3.22%) indirilmiş, tam bellek dökümü (Ağırlık, Gradyan, AdamW, Aktivasyon, Durum, Snapshot, FLOP/tok) modellenmiştir.
3. **Bağımsız Test Kümesinde N-Gram ile Eşzamanlı Değerlendirme:** PFRT-Micro, 3-Gram ve 4-Gram modelleri **birebir aynı bağımsız test kümesi** üzerinde değerlendirilmiş, bayt (0..255) ve kontrol (256..263) tokenları ayrıştırılmıştır.
4. **Bellek Tutma Sınırı Kanıtlandı:** Eğitimde hiç yer almayan rastgele kimliklerle yapılan 700 örneklik testte, recurrent modelin sıfır-atış (zero-shot) kesin geri çağırma başarımının **%0.00** olduğu gösterilmiş; önceki Faz 4 testinin aslında bir genelleme değil ağırlıklara ezberletme (overfitting) olduğu şeffafça ortaya konmuştur.
5. **TBPTT Gradyan Zayıflaması Ölçüldü:** $K=8$'den $K=128$'e çıkıldığında gradyan norm oranının 4 kat zayıfladığı (`0.887` -> `0.223`) belgelenmiştir.
6. **Gerçekçi CPU Ölçümleri:** Metal iddiaları kaldırılarak Linux CPU ortamında mikro-saniye hassasiyetinde soğuk başlangıç (42.76 ms), sıcak durum (0.122 ms) ve doğrusal bayt işleme gecikmeleri raporlanmıştır.

---

## 2. Parametre Tutarsızlığı ve Ölçekleme Hesaplayıcısı Düzeltmesi

### 2.1 117,448 vs 117,192 Tutarsızlığının Matematiksel Kanıtı

Faz 4 denetiminde tespit edilen parametre sayısı farkı tam olarak incelenmiştir:
- **Zamansal Özellikler Etkin (`temporalEnabled: true`):** 117,448 parametre
- **Zamansal Özellikler Devre Dışı (`temporalEnabled: false`):** 117,192 parametre
- **Fark:** Tam olarak **256 parametre**

**Parametre Dökümü:**
1. `ByteEmbedding.timeWeight`: Şekli `[1, 64]` $\rightarrow$ **64 parametre**
2. `MemoryCell.layers[0].temporalGate.lambda`: Şekli `[96]` $\rightarrow$ **96 parametre**
3. `MemoryCell.layers[1].temporalGate.lambda`: Şekli `[96]` $\rightarrow$ **96 parametre**
$$\text{Toplam Zamansal Parametreler} = 64 + 96 + 96 = 256$$

Dil modelleme görevinde zamansal fiziksel delta süresi özellikleri devre dışı bırakıldığında model tam olarak **117,192** parametre kaydetmektedir. Bu matematiksel tutarsızlık giderilmiş ve birim testlerle kilitlenmiştir.

### 2.2 Model Profilleri ve <%5 Tolerans Doğrulaması

Tüm hedef profiller `RuntimeConfiguration.swift` ve `ScalingCalculator.swift` içerisinde yeniden boyutlandırılmış, hedeflenen teorik değerlere $\pm \%3.5$ aralığında yaklaştırılmıştır:

| Profil Adı | Hedef Parametre | Gerçek Parametre | Hata Toleransı | Master Ağırlık RAM | Gradyan RAM | AdamW Durum RAM | Aktivasyon RAM ($K=64$) | Durum / Snapshots (256) | Tepe Birleşik RAM | Eğitim FLOPs/Bayt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFRT-Micro** | 117,000 | **117,192** | **+%0.16** | 0.45 MB | 0.45 MB | 0.89 MB | 0.33 MB | 0.8 KB / 192.0 KB | 2.50 MB | 600,192 |
| **PFRT-1M** | 1,000,000 | **1,031,784** | **+%3.18** | 3.94 MB | 3.94 MB | 7.87 MB | 1.64 MB | 3.8 KB / 960.0 KB | 18.52 MB | 5,938,560 |
| **PFRT-10M** | 10,000,000 | **10,321,640** | **+%3.22** | 39.37 MB | 39.37 MB | 78.75 MB | 7.66 MB | 17.5 KB / 4.48 MB | 169.74 MB | 61,340,160 |
| **PFRT-50M** | 50,000,000 | **50,407,016** | **+%0.81** | 192.29 MB | 192.29 MB | 384.58 MB | 22.59 MB | 51.6 KB / 13.22 MB | 804.89 MB | 301,494,720 |
| **PFRT-124M** | 124,000,000 | **123,676,792** | **-%0.26** | 471.79 MB | 471.79 MB | 943.58 MB | 42.38 MB | 96.9 KB / 24.80 MB | 1,954.05 MB | 740,875,200 |
| **PFRT-500M** | 500,000,000 | **500,751,240** | **+%0.15** | 1,910.21 MB | 1,910.21 MB | 3,820.43 MB | 101.06 MB | 231.0 KB / 59.14 MB | 7,800.09 MB | 3,002,605,056 |
| **PFRT-1B** | 1,000,000,000 | **1,005,169,704** | **+%0.52** | 3,834.42 MB | 3,834.42 MB | 7,668.84 MB | 162.42 MB | 371.2 KB / 95.04 MB | 15,593.46 MB | 6,028,767,360 |

> [!NOTE]
> Tüm konfigürasyonlarda `totalParameters` hatası maksimum %3.22 olup, %5 sınırının çok altındadır. `PFRT-1B` profilinde tamsayı taşması (integer overflow) 64-bit int kullanılarak giderilmiştir.

---

## 3. Bilimsel Doğrulama ve N-Gram Kıyaslaması

### 3.1 Eğitim/Test Sızıntısı Kontrolü (Data Leakage Verification)
Değerlendirme istemleri ve beklenen devamları (`"ev evler "`, `"The engine processes "`, `"0123456"`, vb.) eğitim derlemi belgelerinde aranmış; **Sızıntı Durumu: TEMİZ (Sıfır Sızıntı)** olarak doğrulanmıştır.

### 3.2 Çoklu Tohumlama (Multi-Seed) ve N-Gram Kıyaslama Tablosu

Tüm modeller birebir aynı 10 KB çok-alanlı derlemin bağımsız `%10` test kümesi üzerinde değerlendirilmiştir. Bayt tokenları (0..255) ve kontrol tokenları (EOS/bölüm sınırları: 256..263) ayrı olarak hesaplanmıştır:

| Model / Tohum | Test Toplam Kayıp | Test Bayt Kaybı (0..255) | Kontrol Kaybı | Test BPC | Perplexity (PPL) | Top-1 Bayt Doğruluğu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFRT-Micro (Seed 42)** | 1.9286 | 1.9335 | 1.0333 | 2.782 | 6.88 | %41.03 |
| **PFRT-Micro (Seed 123)** | **1.0717** | **1.0753** | **0.4250** | **1.546** | **2.92** | %72.55 |
| **3-Gram Taban Çizgisi** | 2.0740 | — | — | 2.992 | 7.96 | %52.04 |
| **4-Gram Taban Çizgisi** | 1.9842 | — | — | 2.863 | 7.27 | **%78.42** |

### 3.3 Bilimsel Analiz ve Yorum
1. **N-Gram vs Nöral Model:**
   - PFRT-Micro (Seed 123), 4-Gram modeline göre belirgin şekilde daha düşük çapraz entropi kaybı (1.0717 vs 1.9842) ve daha düşük BPC (1.546 vs 2.863) elde etmiştir. Bu durum, nöral durumun sadece frekans sayımı yapmadığını, pürüzsüz (smooth) olasılık dağılımı öğrendiğini göstermektedir.
   - Ancak 4-Gram modeli, test setinde birebir eşleşen yerel 4 baytlık n-gram dizilerinde **%78.42** top-1 doğruluğuna ulaşarak Seed 42'nin (%41.03) ve Seed 123'ün (%72.55) önünde kalmıştır. Bu, küçük modellerde ve sınırlı veri setlerinde n-gram sözlük ezberinin yerel doğruluğu yüksek tuttuğunu doğrulamaktadır.
2. **Tohum Duyarlılığı:**
   - 117K parametreli Micro modelde tohum 42 ile tohum 123 arasında kayıp açısından belirgin varyans gözlenmiştir (1.92 vs 1.07). Bu durum, küçük parametreli recurrent mimarilerde rassal ağırlık başlangıcının ve AdamW momentumunun ilk 3 çağdaki optimizasyon yörüngesine güçlü etkisini göstermektedir.

---

## 4. Bellek Tutma Denetimi (Memory Retention Audit)

### 4.1 Metodoloji
Faz 4'teki 32 ve 64 baytlık bellek testinde, tek bir anahtar-değer çifti modele tekil yığın overfitting ile öğretilmişti. Bu durum, bilginin recurrent bellek durumunda ($S_t$) dinamik olarak tutulduğu yanılsamasını yaratmıştı.

Bu denetimde **eğitimde asla yer almamış rastgele 6 karakterlik sentetik alfanümerik kimlikler** (örneğin `dan6xs`, `5EJ8pW`, `7ghobC`) üretilmiş ve modelin `K:<key>....Q:` girdisinin ardından anahtarı sıfır-atış (zero-shot) ile geri çağırıp çağıramadığı test edilmiştir.

Her bir mesafe için **100 bağımsız deneme** yapılmıştır (toplam 700 deneme).

### 4.2 Ampirik Sonuç Tablosu

| Mesafe (Bayt) | Denenen Örnek | Tam Eşleşme (Exact Match) | Tam Doğruluk | Ortalama LCS / 6 | Ham Üretim Örnekleri (Beklenen $\rightarrow$ Üretilen) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **16 B** | 100 | 0 | **%0.00** | 0.28 / 6 | `dan6xs` $\rightarrow$ `"A\x7F7\tH"`, `H0tQNA` $\rightarrow$ `"\x7F7 7\x7F "`, `fATknc` $\rightarrow$ `"A\x7F7\tH"` |
| **32 B** | 100 | 0 | **%0.00** | 0.19 / 6 | `5EJ8pW` $\rightarrow$ `"A\x7F7\tH"`, `9MPcpu` $\rightarrow$ `"A\x7F\x7FA\x7F"`, `Dc7QHS` $\rightarrow$ `"A\x7FH\x7F"` |
| **64 B** | 100 | 0 | **%0.00** | 0.21 / 6 | `7ghobC` $\rightarrow$ `"A\x7FH\x7F"`, `JCpU1s` $\rightarrow$ `"A\x7FH\x7F"`, `l6DadC` $\rightarrow$ `"A\x7FH\x7F"` |
| **128 B** | 100 | 0 | **%0.00** | 0.14 / 6 | `HizKHc` $\rightarrow$ `"A\x7FH\x7F"`, `BmFST2` $\rightarrow$ `"A\x7FH\x7F"`, `lGjSfa` $\rightarrow$ `"A\x7FH\x7F"` |
| **256 B** | 100 | 0 | **%0.00** | 0.26 / 6 | `rSJwHW` $\rightarrow$ `"A\x7FH\x7F"`, `j0nkjA` $\rightarrow$ `"A\x7FH\x7F"`, `JGFc3W` $\rightarrow$ `"A\x7FH\x7F"` |
| **512 B** | 100 | 0 | **%0.00** | 0.23 / 6 | `v0BsvA` $\rightarrow$ `"A\x7FH\x7F"`, `501QvA` $\rightarrow$ `"A\x7FH\x7F"`, `5gjIBI` $\rightarrow$ `"A\x7FH\x7F"` |
| **1024 B** | 100 | 0 | **%0.00** | 0.13 / 6 | `hA9Ons` $\rightarrow$ `"A\x7FH\x7F"`, `Zc54No` $\rightarrow$ `"A\x7FH\x7F"`, `1S72Vg` $\rightarrow$ `"A\x7FH\x7F"` |

### 4.3 Bilimsel Başarısızlık Analizi
> [!WARNING]
> PFRT-Micro modeli, daha önce görmediği rastgele anahtarları sıfır-atış (zero-shot) biçimde recurrent durumda saklayıp geri çağırma yeteneğine **sahip DEĞİLDİR**. Doğruluk kesin olarak **%0.00**'dır.

**Nedenleri:**
1. Modelin gizli boyutu $2 \times 96 = 192$ skalerdir. Araya giren her bir `.` baytında durum geçiş fonksiyonu $S_t = (1-g) S_{t-1} + g \tilde{S}_t$ çalışarak anahtar bilgisinin aktivasyonlarını sürekli zayıflatmaktadır.
2. Faz 4'te gözlenen "64 bayt tutma başarısı", ağırlıkların o spesifik anahtarı gradient descent ile ezberlemesi sonucu oluşmuştur. Ağırlıklarda kodlanmamış yeni bir anahtar verildiğinde, durum geçişi bilgi kaybına uğramaktadır.
3. Bu bir mimari kısıttır: Saf recurrent durumlar, harici adreslenebilir bir anahtar-değer (KV) belleği veya açık çağrışımlı bellek (associative memory) katmanı olmadan sıfır-atış uzun mesafe anahtar kopyalama yapamaz.

---

## 5. TBPTT Gradyan Sönümlenmesi (Gradient Decay Verification)

Zaman İçinde Kesilmiş Geriye Yayılım (TBPTT) kesme uzunlukları $K \in [8, 16, 32, 64, 128]$ için gradyan normları ve erken katman/çıkış katmanı oranları ölçülmüştür:

| Kesme Uzunluğu ($K$) | Global Gradyan Normu | Katman 0 $W_{state}$ Normu | Çıkış Katmanı $W_{out}$ Normu | Gradyan Zayıflama Oranı (Emb / Out) |
| :---: | :---: | :---: | :---: | :---: |
| **$K = 8$** | $7.4140 \times 10^0$ | $1.6070 \times 10^0$ | $3.7482 \times 10^0$ | **$8.8742 \times 10^{-1}$** |
| **$K = 16$** | $5.2094 \times 10^0$ | $3.0109 \times 10^0$ | $2.9030 \times 10^0$ | **$4.5514 \times 10^{-1}$** |
| **$K = 32$** | $3.5618 \times 10^0$ | $1.9967 \times 10^0$ | $2.4972 \times 10^0$ | **$2.5131 \times 10^{-1}$** |
| **$K = 64$** | $4.3437 \times 10^0$ | $3.5507 \times 10^0$ | $1.7437 \times 10^0$ | **$2.9984 \times 10^{-1}$** |
| **$K = 128$** | $2.6603 \times 10^0$ | $2.1294 \times 10^0$ | $1.3063 \times 10^0$ | **$2.2269 \times 10^{-1}$** |

### 5.1 Bilimsel Çıkarım
- Katman 0'ın recurrent ağırlık gradyanı ($W_{state}$) tüm kesme mesafelerinde sıfırdan farklıdır ($\approx 1.6 - 3.5$). Bu, recurrent durumun sadece TBPTT sınırlarında detached edildiğini ve gradyan akışının kesintisiz çalıştığını gösterir.
- Ancak **Giriş Gömme (Embedding) / Çıkış ($W_{out}$) oranı**, $K=8$ için `0.887` iken $K=128$ için `0.223`'e düşmektedir (yaklaşık 4 kat zayıflama).
- **Sonuç:** "Gradyan normları sıfır olmadığı için gradyan sönümlenmesi (vanishing gradient) yoktur" iddiası **yanlıştır**. Gradyan zayıflaması mevcuttur ve zaman adımı uzadıkça erken zaman adımlarına ulaşan sinyal belirgin biçimde sönümlenmektedir.

---

## 6. Performans, Gecikme ve Ölçekleme Ölçümleri

Desteklenmeyen Metal hızlandırma iddiaları çıkarılmış, geliştirme ortamının gerçek CPU mimarisi (Linux x86_64, OpenBLAS) üzerinde hassas nanosaniye ölçümleri alınmıştır:

### 6.1 Durum ve İlk Bayt/Karakter Gecikmeleri
- **Soğuk Başlangıç (Cold-Start TTFB):** **42.757 ms** (Model sıfırlama, durum tahsisi ve ilk bayt üretimi)
- **Sıcak Durum (Warm-State TTFB):** **0.122 ms (122 µs)** (Mevcut durumdan anlık sonraki bayt tahmini)
- **İlk Karakter Süresi (TTFC):** **0.167 ms (167 µs)** (UTF-8 baytının tam karaktere çözülmesi)
- **Uçtan Uca Üretim (16 bayt):** **0.170 ms**

### 6.2 Girdi Uzunluğu Boyunca Bayt İşleme Gecikmesi

| Girdi Uzunluğu | Toplam Alma Süresi | Bayt Başına Süre |
| :---: | :---: | :---: |
| **16 bayt** | 42.512 ms | 2,657.00 µs / bayt |
| **64 bayt** | 163.293 ms | 2,551.45 µs / bayt |
| **256 bayt** | 664.372 ms | 2,595.20 µs / bayt |
| **1024 bayt** | 2,740.173 ms | 2,675.95 µs / bayt |

CPU üzerinde sıralı, adımsal işleme kesin olarak **doğrusal ($O(N)$)** ölçeklenmektedir: Bayt başına yaklaşık **2.6 ms**.

---

## 7. Mimari Bütünlük ve Regresyon Testleri

- **128-Bit İkili Olay Protokolü:** Korundu (`InputEvent`, `EventRingBuffer`, `BinaryEventCodec`).
- **UTF-8 Bayt Motoru:** Korundu ($V=264$, harici BPE tokenizer yok).
- **Recurrent State Modeli:** Korundu ($S_t = F_\theta(S_{t-1}, X_t)$, harici Transformer attention yok).
- **Birim ve Entegrasyon Testleri:** Tüm **40 test** sıfır hata ile geçmiştir (`Executed 40 tests, with 0 failures in 3.872 seconds`).
- **Versiyon Kontrol Durumu:** Kullanıcı talimatına tam uyum sağlanarak **hiçbir commit veya push yapılmamıştır**. Tüm değişiklikler çalışma ağacında kişisel incelemeniz için hazır beklemektedir.

---

## 8. Sonuç ve Öneriler

1. **Faz 5'e Geçiş Ön Koşulu:**
   - 117K parametreli Micro modelin dilsel genelleme sınırları ve sıfır-atış bellek kısıtları netleşmiştir.
   - Model boyutunu 1M (`PFRT-1M`) veya 10M (`PFRT-10M`) seviyesine ölçeklemek, dil örüntülerini ve çok adımlı bayt ardışıklığını daha yüksek kapasiteyle öğrenmesini sağlayacaktır.
2. **Çağrışımlı Durum Mekanizması:**
   - Uzun mesafeli anahtar-değer tutma başarımı hedefleniyorsa, 128-bit protokolün sağladığı sürekli durum yapısı bozulmadan, durum güncelleme denklemine ikinci dereceden dış çarpım (outer-product associative memory) eklenmesi teorik olarak önerilir.
