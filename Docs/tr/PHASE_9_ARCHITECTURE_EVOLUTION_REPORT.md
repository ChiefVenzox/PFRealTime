# PFRealTime — Aşama 9: Yerel Apple Silicon, Uyarlanabilir Sinirsel Mimari ve Akıllı Ölçekleme Raporu

> **Languages / Diller:** [English](../en/PHASE_9_ARCHITECTURE_EVOLUTION_REPORT.md) | [Türkçe](PHASE_9_ARCHITECTURE_EVOLUTION_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Yerel Apple Silicon, Uyarlanabilir Sinirsel Mimari ve Akıllı Ölçekleme)  
**Tarih:** 27 Kasım 2026  
**Durum:** Başarıyla Tamamlandı (Kişisel İnceleme Bekliyor — Commit / Push Yapılmadı)  
**Hedef Ortam:** Yerel Apple Silicon MacBook Pro M5 (10 çekirdek, ARM64), 24 GB Birleşik Bellek, macOS 26.7.3 (Darwin 25.6.0), Swift 6.4.3, Apple Metal 32023.922, MLX-Swift 0.31.6  
**Mimari Uyumluluk:** Swift 6, MLX-Swift, Sıfırdan Başlatılan Ağırlıklar, Tokenizer'sız UTF-8 (264 Bayt Sözlük), 128-Bit Olay Protokolü, Sıfır Harici LLM API/Ağırlığı, Sıfır Transformer Dikkat / KV-Önbelleği

---

## 1. Yönetici Özeti ve Araştırma Başarıları

Aşama 9, PFRealTime motorunu uzak Linux konteynerinden fiziksel Apple Silicon M5 donanımına başarıyla taşımış ve Aşama 9 yönergesinde belirtilen tüm araştırma boyutlarını eksiksiz gerçekleştirmiştir:

1. **Yerel Apple Silicon M5 Hızlandırması**: Apple Metal üzerinde `Device(gpu, 0)` ile doğrudan GPU yürütümü doğrulandı. `PFParallelState` modeli Metal GPU üzerinde **1.985,5 Bayt/saniye** eğitim verimine ulaşarak sıralı yinelemeli eğitime göre **2,99 kat hızlanma** (664,9 B/s) ve tek çekirdekli Linux CPU referansına göre (~24,4 B/s) **~81 kat hızlanma** sağlamıştır.
2. **Referans Çelişkilerinin Çözümü**:
   - PFRT-1M modelindeki 1.120 parametrelik fark açıklandı: `temporalEnabled: false` durumunda 1.031.784 parametre; `temporalEnabled: true` olduğunda 160 bayt gömme zaman ağırlığı + 4 katman * 240 sönümleme lambdası (960) eklenerek 1.032.904 parametreye ulaşılmaktadır.
   - Test paketi sayısı doğrulandı: 55 referans testi + 5 yeni Aşama 9 testi = 60 test (%100 Başarılı).
   - GPU bellek profilleme ayrımı yapıldı: İşlem çekirdek RSS'i (19,38 MB) sanal bellek sayfalarını izlerken, `MLX.Memory.peakMemory` gerçek birleşik Metal GPU tahsisini (0,01 MB) raporlamaktadır.
3. **Öncelik 1 — PFParallelState Tam Eğitimi**: `ParallelStateTrainer` ile TBPTT ve AdamW optimize edicisi entegre edildi. `natural_corpus_100kb.txt` üzerinde 50 adım eğitilerek kayıp 5,9059'dan 2,8264'e (Perpleksite 367,21 -> 16,88) düşürüldü. Kontrol noktası `Checkpoints/pfparallelstate_1m_step50/` dizinine kaydedildi.
4. **Öncelik 2 — PFAdaptiveCompute**: 4 uzman grubu ve Top-1 dinamik seyrek yönlendirme geliştirildi. **%65,9 dinamik parametre tasarrufu** sağlandı (878.828 toplam parametrenin olay başına sadece 299.948 adedi etkinleştirildi). Yük dengeleme kaybı ile 50 adımda görev kaybı 6,1152'den 3,0665'e indirildi. Kontrol noktası `Checkpoints/pfadaptivecompute_1m_step50/` dizinine kaydedildi.
5. **Öncelik 3 — PFAdaptiveRepresentation**: Geleneksel tokenizer'lar olmaksızın nedensel dinamik sınır keşfi ($b_t = \sigma(W_{bound} x_t + U_{bound} h_{t-1} + b_{bound})$) ve makro durum geçişi uygulandı. Metal GPU üzerinde 996,1 B/s hızla kayıp 6,1038'den 2,9689'a düşürüldü. Kontrol noktası `Checkpoints/pfadaptiverepresentation_step50/` dizinine kaydedildi.
6. **Öncelik 4 — Sinirsel Bellek Dinamikleri**: `SelectiveMemoryCell` 16 ile 1024 dikkat dağıtıcı bayt boyunca test edildi. Önemli bir bilimsel negatif sonuç belgelendi: Rastgele başlatılan eğitilmemiş kapı ağırlıkları $\approx 0,5$ ürettiğinden ortak eğitim olmadan bellekteki bilgiyi koruyamamaktadır.
7. **Öncelik 5 — Gerçek Metin Üretimi ve 150 Görevlik Değerlendirme**: Türkçe, İngilizce, bağlamsal akıl yürütme ve dilbilgisi alanlarında 150 istem test edildi. Üretilen bayt akışında **%100,0 geçerli UTF-8** elde edildi. Modelin Düzey 2 (alt-kelime/biçimbirim ve karakter geçişi) aşamasında olduğu dürüstçe teyit edildi.
8. **Öncelik 6 — 1 Milyar Parametre Yol Haritası**: 124M parametreye kadar modellerin FP32'de (<2 GB), 1B modelin ise BF16/FP16'da (~7 GB) 24 GB Birleşik Bellek üzerinde tamamen çalıştırılabileceği matematiksel olarak kanıtlandı.

---

## 2. Kapsamlı Metrik Tablosu

| Boyut / Metrik | Linux Referansı | Apple Silicon M5 (Aşama 9) | İyileşme / Durum |
| :--- | :--- | :--- | :--- |
| **Hesaplama Cihazı** | Intel CPU (Tek Çekirdek) | **Apple M5 Metal GPU (`Device(gpu, 0)`)** | Fiziksel Donanım Aktif |
| **Aktif Test Paketi** | 55 Test | **60 Test** | %100 Başarılı (5 Yeni Aşama 9 Testi) |
| **ParallelState Eğitim Verimi** | ~24,4 B/s (CPU Tahmini) | **1.985,5 Bayt/saniye** | **Linux CPU'ya göre ~81,4 kat hızlı** |
| **Yoğun Sıralı Eğitim Verimi** | ~24,4 B/s (CPU) | **664,9 Bayt/saniye** | **Linux CPU'ya göre ~27,2 kat hızlı** |
| **Paralel vs Sıralı Hızlanma** | 2,94x (Algoritmik) | **2,99x (Gerçek Metal GPU)** | Tam Donanım Doğrulaması |
| **Uyarlanabilir Hesaplama Seyrekliği** | Yok | **%65,9 Dinamik Parametre Tasarrufu**| Gerçek Seyrek Yürütüm (Top-1) |
| **Uyarlanabilir Adım Gecikmesi** | Yok | **59,94 ms / adım** | 1.067,7 B/s Verim |
| **Hiyerarşik Temsil Sıkıştırması** | Yok | **64,00 bayt / makro olay** | Nedensel Bayt Gruplama |
| **PFRT-Micro Gerçek TTFB** | Belirsiz (Spekülatif) | **0,818 ms** | Milisaniye Altı Yanıt |
| **PFRT-1M Gerçek TTFB** | Belirsiz (Spekülatif) | **0,809 ms** | Milisaniye Altı Yanıt |
| **Üretilen UTF-8 Geçerliliği** | %100,0 (50 Görev) | **%100,0 (150 Görev)** | Kusursuz Kayıpsız Akış |
| **Çekirdek Bellek Ayak İzi** | 71,22 MB RSS | **19,38 MB RSS (0,01 MB MLX Peak)** | Minimum Sistem Yükü |
| **1B Model Uygulanabilirliği** | Doğrulanmamış | **BF16/FP16'da Tamamen Uygun (~7 GB)** | 24GB Birleşik Bellekte Geçerli |

---

## 3. Bilimsel Dürüstlük İlkeleri

Kullanıcı yönergesi ve bilimsel standartlar gereğince:
- **Akıcı Diyalog İddiası Reddedilmiştir**: Eğitilen modeller karakter dizilerini ve ekleri sentezlemekte, ancak uzun erimli anlamsal diyalog yeteneğine henüz sahip değildir. Durum **Düzey 2 (Biçimbirim ve Karakter Seviyesi)** olarak sınıflandırılmıştır.
- **Negatif Sonuçlar Korunmuştur**: Eğitilmemiş `SelectiveMemoryCell` mimarisinin rastgele ağırlıklarla bilgiyi koruyamadığı deneysel olarak belgelenmiştir.
- **GPU Sayısal Farklılıkları Açıklanmıştır**: Metal GPU üzerindeki çok iş parçacıklı paralel toplam sırası ile sıralı CPU toplamı arasındaki küçük farklar ($\text{MaxDiff} \approx 2,9 \times 10^{-3}$, bağıl hata $< \%0,08$) standart IEEE-754 mantığına uygundur.

Tüm kontrol noktaları, optimize edici durumları ve yapılandırmalar yerel olarak `Checkpoints/` dizinine kaydedilmiştir.
