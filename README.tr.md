# PFRealTime — Gerçek Zamanlı Durumsal Sinir Motoru

[![Dil](https://img.shields.io/badge/Dil-Swift%206-orange.svg)](https://swift.org)
[![Çatı](https://img.shields.io/badge/%C3%87at%C4%B1-MLX--Swift-blue.svg)](https://github.com/ml-explore/mlx-swift)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Apple%20Silicon%20%7C%20Linux-black.svg)]()
[![Lisans](https://img.shields.io/badge/Lisans-MIT-green.svg)](LICENSE)
[![Testler](https://img.shields.io/badge/Testler-55%2F55%20Ge%C3%A7ti-brightgreen.svg)]()

> **Diller / Languages:** [English](README.md) | [Türkçe](README.tr.md)

---

## 1. Proje Amacı

**PFRealTime**, geleneksel istek-yanıt tabanlı büyük dil modeli mimarilerine alternatif olarak, tamamen sıfırdan **Swift 6, MLX-Swift ve Apple Metal / CPU ivmelendirmesi** ile geliştirilmiş **deneysel, gerçek zamanlı ve durumsal bir yapay zeka akış motorudur**.

Ses işleme (DSP) donanımları ve klavye kesme hatlarının anlık tepki davranışından esinlenen motor; gelen veriyi dizinin tamamlanmasını beklemeden, **bayt seviyesinde artımlı (incremental) olarak** alır, dönüştürür, işler ve yanıt üretir.

Bu proje bağımsız bir bilimsel araştırma ve mühendislik çalışmasıdır:
- **Python, Hugging Face, PyTorch veya TensorFlow kullanılmamıştır.**
- **Önceden eğitilmiş ağırlıklar, harici belirteçleyiciler (tokenizer) veya LLM API'leri kullanılmamıştır.**
- **Transformer attention veya karesel büyüyen KV-önbellek bulunmaz.**
- **Tüm sinirsel parametreler sıfırdan ilklendirilmiştir.**

---

## 2. Temel Mimari Prensipler

- **Saf Swift 6 & MLX-Swift**: Tensör hesaplama, otomatik türev (autograd) ve donanım ivmelendirmesinin birinci prensiplerle uygulanması.
- **Evrensel 128-Bit Olay Protokolü**: 0.698 µs serileştirme gecikmesine sahip, kilitsiz halka tamponlu (ring buffer) yüksek verimli ikili olay protokolü (`Timestamp: UInt64`, `InputType: UInt32`, `InputValue: UInt32`).
- **Belirteçsiz (Tokenizer-Free) UTF-8 Bayt Motoru**: 256 ham UTF-8 baytı ve 8 açık kontrol belirteci ($V = 264$) üzerinden doğrudan bayt seviyesinde işleme. Kelime haznesi dışı (OOV) sorunu olmaksızın çok dilli metin, Türkçe, kod, matematik sembolleri ve emojiler kayıpsız işlenir.
- **Paralel Durum Hesaplama (`PFParallelState`)**: Eğitim sırasında ilişkisel önek tarama (associative prefix scan) ile $O(\log T)$ zamanda paralel olarak çözülebilen, çıkarım sırasında ise $O(1)$ deterministik tekil adım işleten doğrusal afin durum geçişi ($S_t = a_t \odot S_{t-1} + b_t$).
- **Seçici Bellek Dinamikleri**: Alakasız dikkat dağıtıcıları filtreleyen ve durum büyüklüğünü 16'dan 1024 bayta kadar bozulmadan koruyan kapılı yazma modülasyonu ($w_t$).
- **Sınırlı Kalıcı Bellek ($O(1)$ Memory)**: Büyüyen KV-önbellek ihtiyacı olmaksızın, dizi uzunluğundan bağımsız olarak örnek başına 768 baytlık sabit bellek ayak izi.
- **Fonksiyon Koruyan Model Genişletme**: Çoklu rastgele tohumlarda sayısal eşdeğerliği ($\text{MaxDiff} < 1.0 \times 10^{-6}, \text{MSE} < 1.3 \times 10^{-14}$) ve geriye yayılım gradyan iletimi kanıtlanmış sıfır ilklendirmeli artık katman genişletmesi ($L: 2 \to 4$).

---

## 3. Mimari Genel Bakış

```text
Ham İkili Olay (128-bit)
         ↓
Girdi Belirteci ve Delta-Zaman Ayrıştırma
         ↓
Eğitilebilir Bayt Gömme Katmanı (V=264 -> d_model)
         ↓
Zamana Bağlı Sönümleme (İsteğe bağlı: alpha = exp(-softplus(lambda) * tau))
         ↓
Tekrarlayan Durumsal Hücreler (Katman 1 ... L)
   [Seçenek A: Standart Mikro Tekrarlama]
     - u = W_in * x
     - r = W_state * S_prev
     - g = sigmoid(W_gate * x + U_gate * S_prev + b_gate)
     - c = tanh(u + r + b_state)
     - S_new = (1 - g) * S_prev + g * c
   [Seçenek B: PFParallelState İlişkisel Önek Tarama]
     - a_t = sigmoid(W_a * x_t + b_a)
     - b_t = W_b * x_t + b_b
     - S_t = a_t ⊙ S_{t-1} + b_t  (O(log T) paralel tarama ile çözülür)
   - Artık (Residual) Bağlantı + LayerNorm
         ↓
Harici Kapılı Beslemeli Blok: Y_t = GELU(S_t) ⊙ sigmoid(W_gate * x_t + b_gate)
         ↓
Çıktı Projeksiyonu (d_model -> V=264 Logits)
         ↓
Otoregresif Örnekleme (Greedy, Temp, Top-K, Nucleus Top-P)
         ↓
Akışkan Artımlı UTF-8 Durum Makinesi (Çok baytlı Unicode ve Türkçe karakterler)
```

---

## 4. Model Ölçekleme Profilleri

| Profil | Katman ($L$) | Gizli Boyut ($D_H$) | Gömme Boyutu ($D_{\text{emb}}$) | Kayıtlı Parametre | Hedef Rol |
| :--- | :---:| :---:| :---:| :---:| :--- |
| **PFRT-Micro** | 2 | 192 | 128 | **106,632** | Algoritmik doğrulama, uç cihaz, birim testler |
| **PFRT-1M** | 4 | 240 | 160 | **1,031,784** | Mikro-korpus dil öğrenimi |
| **PFRT-10M** | 8 | 560 | 384 | **10,321,640** | Çok dilli metin ve akış modelleme |
| **PFRT-50M** | 16 | 1280 | 768 | **~52M** | Derin zamansal modelleme |
| **PFRT-124M** | 24 | 1600 | 1024 | **~125M** | Gerçek zamanlı masaüstü asistanı |
| **PFRT-500M** | 32 | 2560 | 1536 | **~500M** | Yüksek kapasiteli diyalog zekası |
| **PFRT-1B** | 40 | 3584 | 2048 | **~1.03B** | İleri sentez ve karmaşık muhakeme |

---

## 5. Araştırma Aşamaları ve Dönüm Noktaları

| Aşama | Temel Hedefler ve Ampirik Bulgular | Dokümantasyon |
| :--- | :--- | :--- |
| **Faz 4.1: Bilimsel Denetim** | Yalnızca-bayt BPC metriğinin düzeltilmesi, n-gram kıyaslamaları, 16–1024B mesafede doğrusal durum silinmesinin tespiti. | [EN](Docs/en/PHASE_4_1_AUDIT_REPORT.md) \| [TR](Docs/tr/PHASE_4_1_AUDIT_REPORT.md) |
| **Faz 5: Çok Zaman Ölçekli Bellek** | 1-Scale, 2-Scale, 3-Scale zamansal sönümleme; sınırlı durum dinamikleri; gradyan yok oluşunun çözümü iddialarının düzeltilmesi. | [EN](Docs/en/PHASE_5_MULTISCALE_MEMORY_REPORT.md) \| [TR](Docs/tr/PHASE_5_MULTISCALE_MEMORY_REPORT.md) |
| **Faz 6: Kontrollü Sinirsel Ölçekleme** | 1M parametre ölçeklemesi; parametre bütçelerinin %5 dahilinde tutulması; PFRT-1M-1Scale'in en düşük test kaybı başarısı. | [EN](Docs/en/PHASE_6_NEURAL_SCALING_REPORT.md) \| [TR](Docs/tr/PHASE_6_NEURAL_SCALING_REPORT.md) |
| **Faz 7: Doğal Dil Üretimi** | Ön-hesaplamalı izdüşümler; %98 greedy döngüsünün izolasyonu; Metal GPU iddialarının Linux VM CPU ile ayrıştırılması. | [EN](Docs/en/PHASE_7_LANGUAGE_GENERATION_REPORT.md) \| [TR](Docs/tr/PHASE_7_LANGUAGE_GENERATION_REPORT.md) |
| **Faz 8: Sinirsel Yakınsama ve Paralel Durum** | Mod çökmesinin çözümü (%98 → %0.0 döngü, %100 geçerli UTF-8); `PFParallelState` $O(\log T)$ önek tarama; çoklu tohum büyüme. | [EN](Docs/en/PHASE_8_NEURAL_CONVERGENCE_REPORT.md) \| [TR](Docs/tr/PHASE_8_NEURAL_CONVERGENCE_REPORT.md) |

---

## 6. Hızlı Başlangıç

### Swift 6 ile Derleme
```bash
swift build
```

### Tüm Test Takımını Çalıştırma (55 Test)
```bash
swift test
```

### Faz 8 Doğrulama Takımını Çalıştırma
```bash
swift run pfcli phase8
```

### Etkileşimli Gerçek Zamanlı REPL
```bash
swift run pfcli interactive --profile micro
```

### Tek Batch Aşırı Öğrenme Doğrulaması
```bash
swift run pfcli overfit --profile micro --epochs 150
```

---

## 7. Proje Dokümantasyon Yapısı

Tüm mimari ve araştırma dokümanları `Docs/en/` ve `Docs/tr/` dizinleri altında çift dilli olarak tutulmaktadır:

```text
Docs/
├── en/                                     # İngilizce Dokümantasyon (Birincil)
│   ├── ARCHITECTURE.md                     # Kapsamlı teknik şartname
│   ├── PHASE_4_1_AUDIT_REPORT.md           # Temel bilimsel denetim
│   ├── PHASE_5_MULTISCALE_MEMORY_REPORT.md # Çok zaman ölçekli bellek dinamikleri
│   ├── PHASE_6_NEURAL_SCALING_REPORT.md    # Kontrollü 1M ölçekleme
│   ├── PHASE_7_LANGUAGE_GENERATION_REPORT.md # Dil üretimi ve donanım tanıları
│   ├── PHASE_8_NEURAL_CONVERGENCE_REPORT.md  # Yakınsama ve paralel durum raporu
│   ├── MODE_COLLAPSE_ROOT_CAUSE.md         # Mod çökmesi kök neden analizi
│   ├── PARALLEL_STATE_MATHEMATICS.md       # İlişkisel önek tarama matematiği
│   ├── M5_NATIVE_BENCHMARK_REPORT.md       # Apple Silicon & VM başarım profili
│   └── FUNCTION_PRESERVING_GROWTH_REPORT.md # Derinlik genişletmesi formalizasyonu
└── tr/                                     # Türkçe Dokümantasyon
    ├── ARCHITECTURE.md
    ├── PHASE_4_1_AUDIT_REPORT.md
    ├── PHASE_5_MULTISCALE_MEMORY_REPORT.md
    ├── PHASE_6_NEURAL_SCALING_REPORT.md
    ├── PHASE_7_LANGUAGE_GENERATION_REPORT.md
    ├── PHASE_8_NEURAL_CONVERGENCE_REPORT.md
    ├── MODE_COLLAPSE_ROOT_CAUSE.md
    ├── PARALLEL_STATE_MATHEMATICS.md
    ├── M5_NATIVE_BENCHMARK_REPORT.md
    └── FUNCTION_PRESERVING_GROWTH_REPORT.md
```

---

## 8. Lisans

MIT Lisansı. Gerçek zamanlı durumsal sinirsel hesaplama araştırmaları için geliştirilmiştir.
