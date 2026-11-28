# PFRealTime

### Swift ile Sıfırdan Geliştirilen Bağımsız Sinirsel Zekâ Mimarisi

**Diller**: [English](README.md) | Türkçe

![Swift 6.0](https://img.shields.io/badge/Swift-6.0-F05138?logo=swift&logoColor=white)
![MLX-Swift 0.31.6](https://img.shields.io/badge/MLX--Swift-0.31.6-000000?logo=apple&logoColor=white)
![Platform Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20macOS%2014%2B-334155)
![Compute Metal GPU](https://img.shields.io/badge/Hesaplama-Apple%20Metal%20GPU-0284C7)
![Status Experimental Research](https://img.shields.io/badge/Durum-Deneysel%20Ara%C5%9Ft%C4%B1rma-D97706)
![Release v0.1.0-alpha](https://img.shields.io/badge/S%C3%BCr%C3%BCm-v0.1.0--alpha-7C3AED)
![Local Tests 172/172](https://img.shields.io/badge/Yerel%20Testler-172%2F172%20Do%C4%9Fruland%C4%B1-16A34A)
![License Apache 2.0](https://img.shields.io/badge/Lisans-Apache%202.0-2563EB)

PFRealTime, Swift 6 ve yerel Apple Metal hızlandırması kullanılarak sıfırdan inşa edilmiş deneysel, Transformer-dışı bir sinirsel zekâ araştırma çerçevesidir. Adaptif sinirsel bellek, hiyerarşik hesaplama, bayt düzeyinde öğrenme, sürekli bilgi edinimi ve bilgi koruyucu mimari ölçeklendirme mekanizmalarını inceler.

> **Bilimsel Konumlandırma**: PFRealTime bağımsız ve erken aşama bir sinirsel mimari araştırma projesidir (`v0.1.0-alpha`). Genel Yapay Zekâ (AGI), bir ChatGPT alternatifi veya üretime hazır bir sohbet asistanı **değildir**. Ham UTF-8 akışlarından ölçülebilir istatistiksel sıkıştırma (`3,010` bayt başına bit) ve morfolojik örüntüler öğrenebilse de, şu anda tutarlı olgusal yanıtlar üretemez, karmaşık yönergeleri izleyemez veya sembolik akıl yürütme görevlerini çözemez (`0/32` tam eşleşme).

---

## 1. Araştırma Felsefesi

Modern dil modelleri çoğunlukla sabit alt-kelime sözlüklerine ve dizi uzunluğuyla karesel büyüyen öz-dikkat mekanizmalarına ($O(N^2)$ hesaplama, $O(N)$ Anahtar-Değer önbelleği) dayanır. PFRealTime farklı bir temel ilkeyi araştırır:

**Parametre başına düşen faydalı zekâyı, öğrenme kapasitesini, bilgi tutumunu ve hesaplama verimliliğini en üst düzeye çıkarmak.**

- **Faz 25 İtibarıyla Uygulanan ve Doğrulanan Yetenekler**:
  - Saf Swift 6 ile sıfırdan geliştirilen Transformer-dışı durumsal mimariler (`Sources/PFNeural/`).
  - Belirteçsiz (tokenizer-free) `264` sembollü UTF-8 bayt düzeyinde öğrenme (`0..255` bayt + `8` kontrol sembolü).
  - Çoklu zaman ölçekli sigmoid kapılı özyinelemeli bellek bantları (`0,41 B` ile `2.980 B` arası yarı ömür).
  - Sabit boyutlu 2B hata düzeltmeli ilişkisel matris bellek (`V1`'de `64 x 64`, `V2-10M`'de `128 x 256`).
  - Bağlam modülasyonlu hiyerarşik hesaplama (`768 -> 1152 -> 1536`) ve entropi kılavuzlu erken çıkış.
  - Alt-uzay izometrik bilgi koruyucu mimari genişletme (`874.425 -> 10.130.329` parametre).
  - Yerel Metal GPU birleşik giriş GEMM çekirdekleri, GPU yerleşik gradyan kırpma ve 8-bit kuantize optimizasyon (`PFMetalOptimizerV2`).
  - Açık ağırlıklı dengeli İngilizce/Türkçe derlem zamanlayıcısı ve `<DOC_RESET>` (`258`) durum yalıtımı.
  - Atomik 4 katmanlı eğitim durumu kalıcılığı ve kilitlenmeyen `SIGINT`/`SIGTERM` güvenli kapatma.
- **Uzun Vadeli Araştırma Hedefleri (Planlanan — Henüz Gerçekleşmeyen)**:
  - Tutarlı çok cümleli iki dilli metin üretimi ve güvenilir diyalog yetkinliği.
  - Bileşimsel ve sembolik bağlamsal akıl yürütme (`mevcut sonuç: 0/32 tam eşleşme`).
  - `PFAdaptiveMemoryV6` için özel Metal paralel önek tarama (prefix-scan) çekirdekleri.
  - `50M`, `124M`, `250M`, `500M` ve `1,02B` ölçeklerinde birleşik mimari ön eğitimi.

---

## 2. Mimari Genel Bakış ve Matematiksel Temeller

![Tam PFRealTime Mimarisi](Docs/diagrams/01_complete_architecture.svg)

Doğrudan Swift kaynak kodundan türetilen tüm denklemler [`ARCHITECTURE.md`](ARCHITECTURE.md) dosyasında, 10 vektör mimari şeması ise [`Docs/diagrams/`](Docs/diagrams/README.md) dizininde sunulmuştur:

1. **Belirteçsiz 264 Sembollü Bayt Motoru** (`PFByteEngine`): Her türlü Unicode metni kayıpsız biçimde ham UTF-8 baytlarına (`0..255`) ve kontrol belirteçlerine (`256 <PAD>`, `257 <EOS>`, `258 <DOC_RESET>`, `259 <REVISION>`, `260 <GENERATE>`, `261 <USER_TURN>`, `262 <ASSISTANT_TURN>`, `263 <SYSTEM_CONTEXT>`) dönüştürür; üretilen baytları 4 durumlu `StreamingByteDecoder` ile Türkçe çok baytlı karakterleri (`ğ, ü, ş, ı, ö, ç, İ`) yutmadan çözer.
2. **Çoklu Zaman Ölçekli Sigmoid Tutma (`PFAdaptiveMemoryV5` / `V6`)**: Taşmasız $\alpha(z) = \exp(-\text{softplus}(z)) \equiv \sigma(-z)$ özdeşliğini ve $t_{1/2}(b_R) = \ln(2)/\ln(1 + e^{b_R})$ yarı ömrünü `V2-10M`'de 5 bantta uygular: Fast (`0,41 B`), Mid (`1,46 B`), Sözdizimsel İfade (`24,0 B`), Slow (`8,79 B+`) ve Ultra-Slow (`2.980 B`).
3. **İlişkisel Matris Bellek**: Seçici silme $M_t = M_{t-1} \odot (1 - w_t e_t \mathbf{1}^\top) + w_t (k_t v_t^\top)$ ve içerik okuma $r_t = q_t^\top M_t$ adımlarını sabit bellek zarfında yürütür.
4. **Bağlam Modülasyonlu Hiyerarşi**: 1–3. aşamaların tamamını özyinelemeli bellek çıktısı $h_{\text{mem},t}$ ile koşullandırır; varyans sınırlı çıkış katmanı ($\sigma^2 \le 0,15$) başlangıç kaybını $\ln 264 \approx 5,576$ nat düzeyinde dengeler.
5. **Alt-Uzay İzometrik Genişletme** (`PFGrowth`): `874.425` parametreli `V1` modelini $4\times$ blok çoğaltma ve sıfır toplamlı $\pm\Delta$ simetri kırma ($\epsilon = 5\times 10^{-4}$) ile `10.130.329` parametreli `V2-10M` mimarisine $t=0$ anında kayıpsız aktarır.

![Bilgi Koruyucu Genişletme](Docs/diagrams/07_knowledge_preserving_expansion.svg)

---

## 3. Swift Modül Yapısı

```text
PFRealTime/
├── Sources/
│   ├── PFCore/         # 128-bit ikili olay protokolü, kilitsiz halka tampon, bellek izleyici
│   ├── PFByteEngine/   # 264 sembollü kayıpsız bayt kodlayıcı ve akışlı UTF-8 çözücü
│   ├── PFNeural/       # PFAdaptiveMemoryV5/V6, PFUnifiedNeuralArchitectureV1 & V2-10M, 1B Paralel
│   ├── PFTraining/     # Birleşik TBPTT eğitici, PFMetalOptimizerV2, derlem temizleyici & zamanlayıcı
│   ├── PFRuntime/      # Durumsal çıkarım motoru, top-k/top-p örnekleyici, durum geri alma
│   ├── PFGrowth/       # Alt-uzay izometrik bilgi koruyucu genişletme (874K -> 10,13M)
│   ├── PFBenchmark/    # Gecikme, bellek ve istatistiksel taban çizgisi ölçüm araçları
│   └── PFCLI/          # pfcli çalıştırılabilir aracı: train-sustained, chat, phase25
├── Tests/              # 5 XCTest paketinde toplam 172 otomatik birim ve entegrasyon testi
├── Docs/               # İki dilli faz raporları (en/, tr/), vektör şemalar (diagrams/), research/ PDF
├── Evidence/public/    # Kişisel yollardan arındırılmış yapılandırılmış JSON kanıt kayıtları
├── Datasets/           # Köken belgeleri, LICENSES.md, manifestolar, oluşturucular, sample/
├── Examples/           # Yeniden üretilebilir CLI ve Swift paket kullanım örnekleri
└── Scripts/            # Çevrimdışı doğrulama betiği
```

---

## 4. Faz 25 Teknik Kilometre Taşları ve Doğrulanmış Sonuçlar

Tüm kıyaslama koşulları, taban çizgileri ve başarısız deneyler [`BENCHMARKS.md`](BENCHMARKS.md) ve [`Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json`](Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json) içinde belgelenmiştir.

### 4.1 Doğrulanmış Model Yapılandırmaları

| Model | Eğitilebilir Parametre | Durum |
|---|---:|---|
| `PFUnifiedNeuralArchitectureV1` | `874,425` | Eğitilmiş araştırma modeli (`Adım 46.600`, `5,36 MB` kümülatif maruziyet) |
| `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | Eğitilmiş araştırma modeli (`Adım 46.900`, V1'den genişletilmiş + `300` adım) |
| `PFRT-1B-Parallel-Dense-27L` | `1,020,836,616` | Kayıtlı paralel-tarama mimarisi ve çalışma zamanı bellek doğrulaması *(sürdürülebilir ön eğitimi tamamlanmamıştır; planlanan `PFUnified-1B` hedefinden ayrıdır)* |

### 4.2 Ayrılmış İki Dilli Dil Modelleme Sonuçları

Temizlenmiş Faz 25 derleminin (`269` belgede `3.114.547` özgün bayt: `%49,52` İngilizce / `%50,48` Türkçe) ayrık test bölümü (`70.124` bayt; doğrulama `287.498` bayt; eğitim `2.756.925` bayt) üzerinde ölçülmüştür.

| Ölçüt | İyileştirilmiş 874K (`V1`) | Genişletilmiş 10M (`V2-10M`) |
|---|---:|---:|
| Ayrılmış test NLL (nat) | `2.1363` | `2.0864` |
| Bayt başına bit (BPB) | `3.082` | `3.010` |
| Bayt düzeyinde karmaşıklık (PPL) | `8.47` | `8.06` |
| İlk-1 bayt doğruluğu | `28.91%` | `31.64%` |
| İlk-5 bayt doğruluğu | `76.17%` | `77.34%` |
| Efektif duvar saati eğitim hızı | `10,045.8 B/s` | `1,934.6 B/s` |

*Veri Kümesi Farkı Notu*: Faz 24'te raporlanan `2,3370` Test NLL değeri `%99,89` İngilizce `roff` ağırlıklı eski test bölümüne aittir; aynı Faz 24 modeli dengeli 50/50 İngilizce-Türkçe Faz 25 test kümesinde Türkçe eğitimi bulunmadığı için `10,2582` Test NLL verir. Genişletilmiş `10,13M` model otomatik deney bütçesi içinde yalnızca `300` genişletme sonrası adım (`152.400` bayt) eğitilmiştir.

### 4.3 Yerel Metal Hesaplama Optimizasyonu

![Yerel Metal Eğitim Boru Hattı](Docs/diagrams/06_metal_training_pipeline.svg)

- **`16,07x` Eğitim Hızlanması (`874K`)**: Efektif eğitim hızı `~625 B/s`'den **`10.045,8 B/s`** seviyesine (`11.193,6 B/s` aktif Metal GPU; `84,74 ms` İleri+Geri, `6,03 ms` optimizatör) çıkarılmıştır.
- **8-Bit Optimizatör Bellek Tasarrufu**: `PFMetalOptimizerV2`, kalıcı optimizatör durumu belleğini **`%71,88`** azaltırken FP32 AdamW ile $\cos(\Delta W) \approx 0,98$ yön uyumunu korur.
- **Süreç RSS Profili**: `24 GiB` Apple Silicon M5 üzerinde zirve süreç RSS değeri `874K` için `425,78 MB`, `10,13M` için `1,72–1,85 GB` olarak ölçülmüştür *(süreç RSS değeri konak bellek sayfalarını ölçer; sürücü yönetimindeki toplam Metal/birleşik bellek havuzlarından ayrıdır)*.

### 4.4 Bilgi Koruyucu Genişletme ve Eğitim Sürekliliği

- **$t=0$ Eşdeğerliği**: `874.425 -> 10.130.329` parametre genişletmesinde (`11,59x`), **`Ortalama JSD = 3,12e-7` nat** ve **`%0,0119` bağıl lojit hatası** (`Kaynak Doğrulama NLL = 2,219913`, `Genişletilmiş = 2,219920`) doğrulanmıştır.
- **Tam Durum Kalıcılığı ve Güvenli Kapatma**: `6 + 6` adımlık soğuk yeniden başlatma kesintisiz `12` adımlı eğitimi `MaxWeightDiff = 2,55e-5` hassasiyetle yakalamış; canlı `SIGINT` ve `SIGTERM` sinyalleri `graceful_shutdown/` kaydını tamamlayarak `0` çıkış koduyla sonlanmıştır.

---

## 5. Sistem Gereksinimleri ve Kurulum

- **Donanım ve İşletim Sistemi**: Apple Silicon Mac (`M1`–`M5`, `arm64`), macOS 14.0+, Swift 6.0+, Metal GPU (`mlx-swift` `0.31.6`). Linux, Windows, Intel Mac ve NVIDIA ortamları doğrulanmamıştır.

```bash
git clone https://github.com/ChiefVenzox/PFRealTime.git
cd PFRealTime
swift build -c release
swift test
```
*Apple Silicon M5 üzerinde yerel olarak doğrulanan test sonucu*: **`172 / 172` başarılı birim testi**.

---

## 6. Yeniden Üretilebilir Kullanım

### 6.1 Harici Veri veya Hazır Kontrol Noktası Gerektirmeyen Çevrimdışı Hızlı Başlangıç

```bash
# 1. Sıfırdan 874K birleşik modeli çevrimdışı olarak 30 adım eğitin (~5 saniye)
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --max-steps 30 \
  --duration-seconds 30 \
  --corpus-dir Datasets/local_quickstart_corpus \
  --checkpoint-dir Checkpoints/local_quickstart \
  --offline

# 2. Yeni oluşturulan kontrol noktasıyla etkileşimli akışlı çıkarımı başlatın
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/local_quickstart/latest \
  --mode user_input_only \
  --temperature 0.75 \
  --max-bytes 128
```

### 6.2 Yerel Olarak Korunan Faz 25 Kontrol Noktalarını Gerektiren Komutlar
Eğitilmiş ağırlıklar (`Checkpoints/phase25_unified_10m`, `Checkpoints/phase25_improved_874k`) `v0.1.0-alpha` sürümünde **Git geçmişine eklenmemiştir** (bkz. [`MODEL_CARD.md`](MODEL_CARD.md)). Yerel kontrol noktalarının bulunduğu sistemde:

```bash
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase25_unified_10m/best_validation \
  --mode user_input_only \
  --temperature 0.75 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 256
```

---

## 7. Bilinen Bilimsel Sınırlar

1. **Tutarlı Diyalog ve Olgusal Doğruluk Yoktur**: Üretimler `roff` bozulmalarından tamamen arınmış olsa da (`84 -> 0`), anlamlı ve olgusal olarak doğru cümleler henüz üretilememektedir.
2. **Bağlamsal Akıl Yürütme (`0 / 32`)**: 5 sentetik akıl yürütme ve ilişkisel hatırlama görevinin tamamında tam eşleşme başarısı `%0,0` düzeyindedir.
3. **Sınırlı Özgün Derlem (`2,97 MB`)**: Fiziksel özgün diyalog verisi yalnızca `8.177` bayttır; `10,13M` modelin çok saatlik eğitimi için `50 MB–250 MB+` özgün derlem genişletmesi gereklidir.
4. **İki Dilli Kod Geçişleri**: `V2-10M` henüz `300` adım uyarlandığı için Türkçe istemlerin yarısında cümle içi İngilizce/Türkçe geçişleri sürmektedir.

---

## 8. Dokümantasyon Dizini ve Lisans

- **Temel Belgeler**: [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`BENCHMARKS.md`](BENCHMARKS.md) | [`MODEL_CARD.md`](MODEL_CARD.md) | [`RESEARCH.md`](RESEARCH.md) | [`ROADMAP.md`](ROADMAP.md)
- **Teknik Araştırma Raporları**: [İngilizce Markdown](Docs/research/PFRealTime_Technical_Research_Report_EN.md) ([PDF](Docs/research/PFRealTime_Technical_Research_Report_EN.pdf)) | [Türkçe Markdown](Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.md) ([PDF](Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.pdf))
- **Şemalar ve Kanıtlar**: [`Docs/diagrams/README.md`](Docs/diagrams/README.md) | [`Evidence/public/README.md`](Evidence/public/README.md) | [`Datasets/README.md`](Datasets/README.md) | [`Datasets/LICENSES.md`](Datasets/LICENSES.md)

PFRealTime kaynak kodu ve özgün dokümantasyonu **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)) altında lisanslanmıştır. Atıf bilgileri için [`CITATION.cff`](CITATION.cff) dosyasına bakınız.
