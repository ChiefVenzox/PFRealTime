# PFRealTime

### Swift ile Sıfırdan Geliştirilen Bağımsız Sinirsel Zekâ Mimarisi

**Diller**: [English](README.md) | Türkçe

![Swift 6.0](https://img.shields.io/badge/Swift-6.0-F05138?logo=swift&logoColor=white)
![MLX-Swift 0.31.6](https://img.shields.io/badge/MLX--Swift-0.31.6-000000?logo=apple&logoColor=white)
![Platform Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20macOS%2014%2B-334155)
![Compute Metal GPU](https://img.shields.io/badge/Hesaplama-Apple%20Metal%20GPU-0284C7)
![Status Experimental Research](https://img.shields.io/badge/Durum-Deneysel%20Ara%C5%9Ft%C4%B1rma-D97706)
![Release v0.1.0-alpha + Faz 28](https://img.shields.io/badge/S%C3%BCr%C3%BCm-v0.1.0--alpha%20%2B%20Faz%2028-7C3AED)
![Local Tests 192/192](https://img.shields.io/badge/Yerel%20Testler-192%2F192%20Do%C4%9Fruland%C4%B1-16A34A)
![License Apache 2.0](https://img.shields.io/badge/Lisans-Apache%202.0-2563EB)

PFRealTime, Swift 6 ve yerel Apple Metal hızlandırması kullanılarak sıfırdan inşa edilmiş deneysel, Transformer-dışı bir sinirsel zekâ araştırma çerçevesidir. Adaptif sinirsel bellek, hata düzeltmeli Delta Kuralı ilişkisel bellek, hiyerarşik hesaplama, bayt düzeyinde öğrenme, sürekli bilgi edinimi ve bilgi koruyucu mimari ölçeklendirme mekanizmalarını inceler.

> **Bilimsel Konumlandırma**: PFRealTime bağımsız ve erken aşama bir sinirsel mimari araştırma projesidir (`v0.1.0-alpha` + yerel Faz 28 araştırma kilometre taşı). Genel Yapay Zekâ (AGI), bir ChatGPT alternatifi veya üretime hazır bir açık uçlu sohbet asistanı **değildir**. Uzun süreli `10,13M` ön eğitimi (`Adım 176.382`, bağımsız testte genel `2,115` BPB ve Türkçede `2,090` BPB), Faz 27 anlamsal koşullandırma (`%96,88` kontrollü tam eşleşme) ve Faz 28 Delta Kuralı birleştirmesi (`PFUnifiedNeuralArchitectureV3-10M-Delta`, `10.130.713` parametre, `11,13 MiB` lisanslı iki dilli olgusal soru-cevap derlemi, `32` çiftte `%100` operatör geri çağırma ve `3.000` bağlamsal değerlendirmede `+%1,57` eşleştirilmiş artış; bkz. [`Docs/tr/PHASE_28_DELTA_UNIFIED_INTELLIGENCE_REPORT.md`](Docs/tr/PHASE_28_DELTA_UNIFIED_INTELLIGENCE_REPORT.md)) sonrasında açık alan olgusal soru-cevap doğruluğu aktif bir araştırma sınırı olmaya devam etmektedir.

---

## 1. Araştırma Felsefesi

Modern dil modelleri çoğunlukla sabit alt-kelime sözlüklerine ve dizi uzunluğuyla karesel büyüyen öz-dikkat mekanizmalarına ($O(N^2)$ hesaplama, $O(N)$ Anahtar-Değer önbelleği) dayanır. PFRealTime farklı bir temel ilkeyi araştırır:

**Parametre başına düşen faydalı zekâyı, öğrenme kapasitesini, bilgi tutumunu ve hesaplama verimliliğini en üst düzeye çıkarmak.**

- **Faz 26 İtibarıyla Uygulanan ve Doğrulanan Yetenekler**:
  - Saf Swift 6 ile sıfırdan geliştirilen Transformer-dışı durumsal mimariler (`Sources/PFNeural/`).
  - Belirteçsiz (tokenizer-free) `264` sembollü UTF-8 bayt düzeyinde öğrenme (`0..255` bayt + `<DOC_RESET> = 258`, `<USER_TURN> = 261`, `<ASSISTANT_TURN> = 262`, `<SYSTEM_CONTEXT> = 263` dahil `8` kontrol sembolü).
  - Çoklu zaman ölçekli sigmoid kapılı özyinelemeli bellek bantları (`0,41 B`..`2.980 B`) ve `[128 x 256]` seçici silmeli ilişkisel matris bellek.
  - Özel Metal ilişkisel paralel önek tarama çekirdekleri (`pf_affine_single_block_scan_fwd`/`bwd`, `pf_matrix_memory_v6_fwd`/`bwd_bk`/`bwd_bv`) ve iş parçacığı grubu yerleşik `simd_sum` `RMSNorm` bant çekirdekleri (`PFMetalAssociativeScan.metal`, VJP $\cos = 0,99999976$, `5,52x` adım hızlanması).
  - Kaldığı yerden devam edebilen büyük ölçekli yerel iki dilli derlem motoru (`10.280` belgede `56.479.594` özgün temizlenmiş bayt = `53,86 MB`: `%53,17` EN / `%46,83` TR ve `9,07 MB` gerçek çok turlu insan diyaloğu; `4 MB` $O(1)$-RAM indeksli parçalar).
  - Bağlam modülasyonlu hiyerarşik hesaplama (`768 -> 1152 -> 1536`) ve alt-uzay izometrik bilgi koruyucu genişletme (`874.425 -> 10.130.329` parametre).
  - Aşırı örnekleme üst sınırlı (`<= 6,0x`) dengeli alan/dil zamanlayıcısı (`BWT = -0,0316` pozitif aktarım), veri kümesi sürümlü kontrol noktası göçü ve kilitlenmeyen `SIGINT`/`SIGTERM` güvenli kapatma.
- **Uzun Vadeli Araştırma Hedefleri (Planlanan — Henüz Gerçekleşmeyen)**:
  - Tutarlı çok cümleli iki dilli metin üretimi ve güvenilir diyalog yetkinliği.
  - Bileşimsel ve sembolik bağlamsal akıl yürütme (`mevcut sonuç: 0/40 tam eşleşme`).
  - Çok saatlik (`8s+`) ön eğitimle `<= 2,10` bayt başına bit (BPB) sıkıştırma hedefine ulaşılması.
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
│   └── PFCLI/          # pfcli çalıştırılabilir aracı: train-sustained, chat, phase26, phase25
├── Tests/              # 5 XCTest paketinde toplam 192 otomatik birim ve entegrasyon testi
├── Docs/               # İki dilli faz raporları (en/, tr/), vektör şemalar (diagrams/), research/ PDF
├── Evidence/public/    # Kişisel yollardan arındırılmış yapılandırılmış JSON kanıt kayıtları
├── Datasets/           # Köken belgeleri, LICENSES.md, manifestolar, oluşturucular, sample/
├── Examples/           # Yeniden üretilebilir CLI ve Swift paket kullanım örnekleri
└── Scripts/            # Çevrimdışı doğrulama betiği
```

---

## 4. Faz 25 ve Faz 26 Teknik Kilometre Taşları ve Doğrulanmış Sonuçlar

Tüm kıyaslama koşulları, taban çizgileri ve başarısız deneyler [`BENCHMARKS.md`](BENCHMARKS.md), [`Docs/tr/PHASE_26_LARGE_SCALE_KNOWLEDGE_ACQUISITION_REPORT.md`](Docs/tr/PHASE_26_LARGE_SCALE_KNOWLEDGE_ACQUISITION_REPORT.md), [`Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json`](Evidence/phase26/PHASE_26_MASTER_EVIDENCE.json) ve [`Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json`](Evidence/public/PHASE_25_PUBLIC_EVIDENCE.json) içinde belgelenmiştir.

### 4.1 Doğrulanmış Model Yapılandırmaları

| Model | Eğitilebilir Parametre | Durum |
|---|---:|---|
| `PFUnifiedNeuralArchitectureV1` | `874,425` | Eğitilmiş araştırma modeli (`Adım 46.600`, `5,36 MB` kümülatif maruziyet) |
| `PFUnifiedNeuralArchitectureV2-10M` | `10,130,329` | Aktif üretim temel araştırma modeli (`Adım 176.382`, `264,05 MB` kümülatif denetimli maruziyet, `2,115` bağımsız test BPB) |
| `PFUnifiedNeuralArchitectureV3-10M-Delta` | `10,130,713` | Faz 28 Delta Kuralı üretim adayı (`[256x128]` yönlü daralma belleği, `13,67x–31,28x` Metal V3 çekirdek hızlanması, `8/9` hazırlık kapısı; bkz. [`Docs/tr/PHASE_28_DELTA_UNIFIED_INTELLIGENCE_REPORT.md`](Docs/tr/PHASE_28_DELTA_UNIFIED_INTELLIGENCE_REPORT.md)) |
| `PFRT-1B-Parallel-Dense-27L` | `1,020,836,616` | Kayıtlı paralel-tarama mimarisi ve çalışma zamanı bellek doğrulaması *(sürdürülebilir ön eğitimi tamamlanmamıştır; planlanan `PFUnified-1B` hedefinden ayrıdır)* |

### 4.2 Ayrılmış İki Dilli Dil Modelleme Sonuçları (`53,86 MB` Faz 26 Derlemi)

Faz 26, temizlenmiş derlemi `2,97 MB` (`269` belge) ölçeğinden **`10.280` belgede `56.479.594` özgün bayt (`53,86 MB`)** ölçeğine genişletmiştir (`%53,17` İngilizce / `%46,83` Türkçe; Apache-2.0 `OpenAssistant/oasst1` kaynaklı `9,07 MB` gerçek çok turlu insan diyaloğu). Sıfır örtüşmeli bölümler: Eğitim (`47.768.880 B`), Doğrulama (`4.538.750 B`) ve Test (`4.171.964 B`).

| Ölçüt (`corpus_phase26/test`, Ayrık) | Faz 25 `874K` (`V1`) | Faz 25 `10M` (Faz 26 Öncesi) | **Faz 26 `10M` (`Adım 49.579`)** |
|---|---:|---:|---:|
| Ayrılmış test NLL (nat) | `2.4021` | `2.3709` | **`2.0792`** |
| Bayt başına bit (BPB) | `3.465` | `3.421` | **`3.000`** |
| Bayt düzeyinde karmaşıklık (PPL) | `11.05` | `10.71` | **`8.00`** |
| İlk-1 bayt doğruluğu | `35.55%` | `35.16%` | **`40.23%`** |
| İlk-5 bayt doğruluğu | `75.78%` | `75.78%` | **`77.34%`** |
| `corpus_phase25/test` NLL / BPB | `2.1422` / `3.091` | `2.0915` / `3.017` | **`1.7114` / `2.469`** |
| Sürdürülebilir duvar saati eğitim hızı | `10,045.8 B/s` (`874K`) | `1,934.6 B/s` | **`9,844.7 B/s`** *(`B=16`'da `18,421 B/s`'ye kadar)* |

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
*Apple Silicon M5 üzerinde yerel olarak doğrulanan test sonucu*: **`192 / 192` başarılı birim testi** (`PFTrainingTests: 97`, `PFNeuralTests: 76`, `PFCoreTests: 7`, `PFByteEngineTests: 9`, `PFRuntimeTests: 3`).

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

### Yerel çalıştırma sorunları

- Veri dosyası bulunamazsa depo kökünde `pfcli compare-baseline --dataset Datasets/controlled_10kb.txt` komutunu deneyin. Kendi dosyanızı kullanıyorsanız metnin UTF-8 kodlu olduğundan emin olun.
- `pfcli chat`, araştırma modellerinden sonra hızlı başlangıç klasörünü de kontrol eder. Belirli bir modeli seçmek için `--checkpoint-dir` kullanın. Her iki etkileşimli modda da `:help` komutları listeler. Geçersiz değerler önceki ayarları değiştirmez.
- `pfcli eval-post-training` için Faz 24 üretim ve ön eğitim kontrol noktaları ile `Datasets/corpus_store` gerekir. Hızlı başlangıç ayrı bir deneme modeli oluşturur.
- V2 diyalog eğitimi için `--initial-checkpoint` ile eğitilmiş bir model, `--checkpoint-dir` ile ayrı bir çıktı klasörü seçin. Model yüklenemezse eğitim durur. Kaydedilmiş eğitime devam etmek için çıktı klasörüyle birlikte `--resume` kullanın.

### 6.2 Depo Kaynaklı Öğrenme Deneyi

[`Datasets/repository_qa/`](Datasets/repository_qa/) içinde [SwiftCryptEngine](https://github.com/ChiefVenzox/SwiftCryptEngine) ve [SwiftState](https://github.com/ChiefVenzox/SwiftState) depolarının belgelenmiş Swift tür ve metotlarından türetilmiş 97 kısa programlama soru-cevap kaydı bulunur. Her kayıt belirli bir commit ve kaynak dosyasına bağlıdır, MIT atfını içerir ve sembol düzeyinde eğitim, doğrulama veya test bölümüne ayrılır (64/25/8). [Oluşturucu](Scripts/build_repository_qa.py), temiz yerel klonlardan kayıtları yeniden üretebilir. Bu küçük bir kontrollü öğrenme deneyidir; genel Swift programlama yetkinliği kanıtı değildir.

Yerel Faz 26 derlemi, Faz 28 soru-cevap derlemi ve uyumlu bir V3 kontrol noktası varsa genel dil tekrarını koruyarak ayrı bir kontrol noktasında eğitimi sürdürebilirsiniz:

```bash
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV3-10M-Delta \
  --offline \
  --repo-qa-index Datasets/repository_qa/qa_records_phase28.json \
  --repo-qa-share 0.75 \
  --replay-ratio 0.50 \
  --factual-qa-ratio 0.40 \
  --dialogue-ratio 0.05 \
  --context-task-ratio 0.05 \
  --learning-rate 0.00002 \
  --min-lr 0.000004 \
  --warmup-steps 10 \
  --initial-checkpoint Checkpoints/phase28_production_delta_10m/best_combined_validation \
  --checkpoint-dir Checkpoints/repository_qa_experiment \
  --max-steps 200 \
  --duration-seconds 600
```

CLI, eğitim öncesi ve sonrasında depo soru-cevaplarının eğitim ve ayrılmış doğrulama NLL değerlerini raporlar. Depo örnekleri iki kaynak arasında dengelenerek olgusal soru-cevap satırlarının belirtilen payını kullanır; genel dil tekrarı, diyalog ve bağlamsal satırlar Faz 28 karışımında kalır. Araştırma kontrol noktaları ve tam derlemler yereldir; Git indirmesine dahil değildir.

[Yerel denemede](Evidence/public/REPOSITORY_QA_LEARNING_PILOT.json) dengeli eğitim `2.200` adımda depo doğrulama NLL değerini `1,8980`'dan `1,5205`'e indirdi; buna rağmen açılmış yanıtların tam eşleşmesi eğitimde `0/64`, doğrulamada `0/25` kaldı. Daha yoğun depo eğitimi depo NLL değerini düşürdü, ancak genel doğrulama NLL değerini kötüleştirdi. Model henüz depo sorularını güvenilir biçimde yanıtlayamıyor.

### 6.3 Çalışma Zamanı Entegrasyonu: SwiftState + SwiftCryptEngine

Ayrı derlenen [PFControlPlane](Integrations/PFControlPlane/README.md) paketi,
SwiftState ile eğitim sürecinin durumunu tutar; SwiftCryptEngine ile kaydedilen
kontrol noktasının SHA-256 özetini doğrular. `pfcontrol`, `pfcli` sürecini başlatır,
durdurma sinyallerini iletir ve başarılı çalışmadan sonra
`<checkpoint-dir>/latest` dizinini kontrol eder. V3 yükleyici de ağırlıkları
yüklemeden önce kayıtlı özeti doğrular. Bu kontrol katmanı Swift 6.4 ister;
ana paket Swift 6.0 ve macOS 14 gereksinimini korur.

Ölçümler, sınırlar ve geliştirme sırası [Faz 28 sonrası gelişim raporunda](Docs/tr/PHASE_28_REPOSITORY_LEARNING_AND_RUNTIME_INTEGRATION_REPORT.md) açıklanır.

### 6.4 Yerel Faz 25 / Faz 26 Kontrol Noktalarını ve `53,86 MB` Derlemi Gerektiren Komutlar
Eğitilmiş ağırlıklar (`Checkpoints/phase26_production_10m`, `Checkpoints/phase25_unified_10m`) ve tam `Datasets/corpus_phase26` ikili parçaları **Git geçmişine eklenmemiştir** (bkz. [`MODEL_CARD.md`](MODEL_CARD.md)). Yerel Faz 26 çıktılarını içeren iş istasyonunda:

```bash
# <SYSTEM_CONTEXT> dil koşullandırmalı ve diyalog biçimli etkileşimli çıkarım
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase26_production_10m/best_validation \
  --mode dialogue \
  --lang auto \
  --temperature 0.72 \
  --top-k 40 \
  --top-p 0.90 \
  --max-bytes 256

# Metal paralel tarama (B=2, T=1024) ile 8 saatlik kesintisiz 10,13M ön eğitim
caffeinate -dimsu .build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --duration-hours 8.0 \
  --optimizer metal-8bit \
  --learning-rate 2.5e-4 \
  --batch-size 2 \
  --chunk-size 1024 \
  --checkpoint-interval-mins 15 \
  --corpus-dir Datasets/corpus_phase26 \
  --checkpoint-dir Checkpoints/phase26_production_10m \
  --initial-checkpoint Checkpoints/phase26_production_10m/best_validation \
  --resume
```

---

## 7. Bilinen Bilimsel Sınırlar

1. **Tutarlı Diyalog ve Olgusal Doğruluk Yoktur**: Üretimler `roff` bozulmalarından tamamen arınmış (`0`) ve geçerli UTF-8 Türkçe/İngilizce ek çekimleri içerse de (`11/12` EN, `9/12` TR dil tutarlılığı), henüz olgusal olarak doğru açıklamalar ve tutarlı soru-cevap yanıtları üretilememektedir.
2. **Bağlamsal Akıl Yürütme (`0 / 40`)**: Sıfır örtüşmeli 10 sembolik akıl yürütme ve gecikmeli hatırlama görevinin tamamında açgözlü tam eşleşme `%0,0` düzeyindedir (buna karşın öğretmen zorlamalı NLL `9 / 10` görevde iyileşmiştir).
3. **Kısmi Tek Dönem Derlem Maruziyeti (`%10,1`)**: `12,65` dakikalık otomatik Faz 26 ön eğitim bütçesinde `53,86 MB` derlemin `5,72 MB`'lık özgün bölümü görülmüştür; `<= 2,10` BPB araştırma hedefine yaklaşmak için çok saatlik (`8s+`) eğitim gereklidir.
4. **Kısa İstemlerde Kalan Dil Kayması**: Çok kısa Türkçe istemlerde (ör. `"Osmanlı İmparatorluğu nedir?"`) `<SYSTEM_CONTEXT>LANG=TR\n` önekine rağmen İngilizce ansiklopedik devam kaymaları gözlenebilmektedir.

---

## 8. Dokümantasyon Dizini ve Lisans

- **Temel Belgeler**: [`ARCHITECTURE.md`](ARCHITECTURE.md) | [`BENCHMARKS.md`](BENCHMARKS.md) | [`MODEL_CARD.md`](MODEL_CARD.md) | [`RESEARCH.md`](RESEARCH.md) | [`ROADMAP.md`](ROADMAP.md)
- **Teknik Araştırma Raporları**: [İngilizce Markdown](Docs/research/PFRealTime_Technical_Research_Report_EN.md) ([PDF](Docs/research/PFRealTime_Technical_Research_Report_EN.pdf)) | [Türkçe Markdown](Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.md) ([PDF](Docs/research/PFRealTime_Teknik_Arastirma_Raporu_TR.pdf))
- **Şemalar ve Kanıtlar**: [`Docs/diagrams/README.md`](Docs/diagrams/README.md) | [`Evidence/public/README.md`](Evidence/public/README.md) | [`Datasets/README.md`](Datasets/README.md) | [`Datasets/LICENSES.md`](Datasets/LICENSES.md)

PFRealTime kaynak kodu ve özgün dokümantasyonu **Apache License, Version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)) altında lisanslanmıştır. Atıf bilgileri için [`CITATION.cff`](CITATION.cff) dosyasına bakınız.
