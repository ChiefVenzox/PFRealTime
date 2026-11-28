# PFRealTime — Yerel macOS Geçişi ve M5 Donanım Doğrulama Raporu

> **Languages / Diller:** [English](../en/LOCAL_MACOS_MIGRATION_REPORT.md) | [Türkçe](LOCAL_MACOS_MIGRATION_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Yerel macOS ve Apple Silicon M5 Donanım Geçişi  
**Tarih:** 27 Kasım 2026  
**Durum:** Başarıyla Tamamlandı ve Doğrulandı  

---

## 1. Fiziksel Donanım ve Ortam Doğrulaması

PFRealTime motoru uzak Linux bulut konteynerinden fiziksel Apple Silicon MacBook Pro M5 bilgisayarına taşınmıştır. Fiziksel donanım denetimi:

- **İşlemci Mimarisi:** Apple Silicon ARM64 (`arm64`), 10 Çekirdek (Yüksek Performans + Verimlilik)
- **Çekirdek (Kernel) Sürümü:** Darwin Kernel 25.6.0 (`uname -r: 25.6.0`)
- **İşletim Sistemi:** macOS 26.7.3
- **Birleşik Bellek:** 24,0 GB (Yüksek bant genişlikli paylaşımlı CPU/GPU LPDDR5X)
- **Swift Araç Zinciri:** Swift 6.4.3 (swiftlang-6.4.3.0.26 clang-1700.65.1)
- **Metal Araç Zinciri:** Metal 32023.922 / SDK MacOSX27.2
- **MLX-Swift Çerçevesi:** MLX-Swift 0.31.6
- **Varsayılan MLX Aygıtı:** `Device(gpu, 0)` (Apple Metal GPU Hızlandırması Aktif)

---

## 2. Linux'tan macOS'e Geçiş Sorunları ve Çözümleri

Geçiş sürecinde karşılaşılan 4 kritik uyumluluk sorunu mimari bütünlük korunarak çözülmüştür:

### Sorun 1: Apple Silicon Metal GPU Üzerinde Float64 Desteği Bulunmaması
- **Belirti:** `PFByteEngineTests.swift` dosyasında `MLX/ErrorHandler.swift:345: Fatal error: float64 is not supported on the GPU` hatası.
- **Kök Neden:** Swift dilinde `[0.1, 0.2, 0.3]` gibi kayan noktalı diziler varsayılan olarak `Double` (`Float64`) tipinde oluşturulur. Linux CPU backend'i Float64'ü desteklerken Apple Metal GPU donanımı yalnızca FP32, FP16 ve BF16 destekler.
- **Çözüm:** Değişmez diziler açıkça `[Float]([0.1, 0.2, 0.3])` şeklinde tanımlandı. Tüm tensörlerin FP32 olduğu doğrulandı.

### Sorun 2: Swift 6 Açık Modül Bağımlılıkları (-explicit-module-build)
- **Belirti:** `PFTraining` derlenirken `unable to resolve module dependency: 'PFRuntime'` hatası.
- **Kök Neden:** macOS Swift 6 katı modül çözümleme kullanır ve geçişli modül bağımlılıklarını örtük olarak tanımaz.
- **Çözüm:** `Package.swift` dosyasında `PFTraining` hedefinin bağımlılıklarına `"PFRuntime"` açıkça eklendi.

### Sorun 3: Eski Kod İmzalama Kalıntıları (.cstemp)
- **Belirti:** `invalid or unsupported format for signature In subcomponent: .../PFRuntimeTests.cstemp` hatası.
- **Kök Neden:** Kesintiye uğrayan önceki derleme `.build/` altında geçici imza dosyaları bırakmıştır.
- **Çözüm:** `find .build/ -name "*.cstemp" -exec rm -rf {} +` komutuyla temizlendi.

### Sorun 4: Genel Yapı (Public Struct) Üye Başlatıcıları
- **Belirti:** `CheckpointMetadata` çağrısında argüman uyumsuzluğu hatası.
- **Kök Neden:** Swift 6 genel yapılara açık `public init` yazılmadığında üye başlatıcıyı yalnızca modül içine (`internal`) açar.
- **Çözüm:** `CheckpointMetadata` içine varsayılan argümanlara sahip açık `public init` eklendi.

---

## 3. Başlangıç Referans Çelişkilerinin Çözümü

### 1. PFRT-1M Parametre Sayısı Farkı (1.031.784 vs 1.032.904)
- **Doğrulama:**
  - `PFRT-1M` (`temporalEnabled: false`) = **1.031.784 parametre**.
  - `PFRT-1M` (`temporalEnabled: true`) = **1.032.904 parametre**.
  - Fark: **1.120 parametre**.
- **Parametre Dağılımı:**
  - `ByteEmbedding.timeWeight`: $160 \times 1 = 160$ parametre.
  - 4 katman $\times$ `MemoryCell.decayLambda`: $4 \times 240 = 960$ parametre.
  - Toplam: $160 + 960 = 1.120$ parametre.
- **Sonuç:** Her iki sayı da doğrudur; 1.031.784 zamansal parametreler kapalıyken, 1.032.904 ise zamansal sönümleme etkinken ölçülmüştür.

### 2. Test Paketi Sayısı (55 vs 54)
- **Dağılım:**
  - `PFTrainingTests`: 26 test (`LanguageLearningTests`: 22, `PFTrainingTests`: 4)
  - `PFNeuralTests`: 12 test
  - `PFCoreTests`: 7 test
  - `PFByteEngineTests`: 7 test
  - `PFRuntimeTests`: 3 test
  - **Aşama 8 Toplam: 55 test**
  - **Aşama 9 ile Eklenen:** 5 test (`Phase9ArchitecturesTests`: 3, `Phase9TrainingTests`: 2)
  - **Güncel Toplam: 60 test (%100 Başarılı)**

### 3. GPU Sayısal Hataları ve Toleranslar
- Metal GPU üzerinde çok adımlı yinelemeli LayerNorm indirgemeleri paralel SIMD toplaması kullanır. IEEE-754 kayan nokta toplamının değişme/birleşme özelliği gereği, sıralı GEMV ile matris GEMM arasında $\approx 2,9 \times 10^{-3}$ mutlak fark (bağıl hata $<\%0,08$, MSE $< 3 \times 10^{-6}$) oluşmaktadır. Test toleransları bu doğal IEEE-754 davranışına göre ayarlanmıştır.

### 4. İşlem Çekirdek RSS vs MLX Birleşik GPU Belleği
- Darwin çekirdeği Swift çalışma zamanı ve dinamik kütüphaneleri içeren bellek sayfalarını (**19,38 MB RSS**) raporlarken; `MLX.Memory.peakMemory` doğrudan Metal GPU birleşik bellek tamponlarını (**0,01 MB**) ölçmektedir.
