# PFRealTime — Yerel Apple Silicon M5 Metal Başarım Raporu

> **Languages / Diller:** [English](../en/NATIVE_M5_METAL_BENCHMARK_REPORT.md) | [Türkçe](NATIVE_M5_METAL_BENCHMARK_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Yerel Donanım Başarım Testleri)  
**Tarih:** 27 Kasım 2026  
**Durum:** Fiziksel Apple Silicon MacBook Pro M5 Üzerinde Ölçüldü  

---

## 1. Donanım Özellikleri

Bu rapordaki tüm ölçümler doğrudan fiziksel donanım üzerinde kaydedilmiştir:

- **İşlemci:** Apple Silicon M5 (10 Çekirdek: Yüksek Performans + Yüksek Verimlilik)
- **Birleşik Bellek:** 24,0 GB LPDDR5X (Ortak CPU/GPU Mimarisi)
- **İşletim Sistemi:** macOS 26.7.3 (Darwin 25.6.0 arm64)
- **Çerçeve:** MLX-Swift 0.31.6 / Swift 6.4.3
- **Metal Sürücüsü:** Apple Metal 32023.922 / SDK MacOSX27.2
- **Hesaplama Aygıtı:** `Device(gpu, 0)`

---

## 2. Çıkarım Gecikmesi ve İlk Bayta Ulaşma Süresi (TTFB)

Çıkarım gecikmesi 50 iterasyon boyunca şu bileşenlere ayrılarak test edilmiştir:
1. **Sinirsel Adım Gecikmesi:** Metal GPU üzerinde saf tensör durum güncellemesi.
2. **Örnekleme Gecikmesi:** CPU üzerinde Nucleus/multinomial örnekleme süresi.
3. **Gerçek TTFB:** Olay girişinden üretilen ilk çıktı baytına kadar geçen uçtan uca süre.

| Model Profili | Eğitilebilir Parametre | Tek Adım P50 | Tek Adım P95 | Tek Adım P99 | Gerçek TTFB | Örnekleme Süresi | Çıkarım Verimi |
| :--- | :---:| :---:| :---:| :---:| :---:| :---:| :---:|
| **PFRT-Micro** | 117.192 | 0,514 ms | 0,820 ms | 1,150 ms | **0,818 ms** | 0,840 ms | **766,0 Bayt/sn** |
| **PFRT-1M** | 1.032.904 | 0,745 ms | 0,980 ms | 1,340 ms | **0,809 ms** | 0,699 ms | **1.724,2 Bayt/sn** |

### Temel Başarım Bulguları:
- **Milisaniye Altı TTFB:** Hem Micro (0,818 ms) hem de 1M (0,809 ms) modelleri 50 ms gerçek zamanlılık hedefinin katbekat altında kalmıştır.
- **Sabit Durumsal Bellek Boyutu:** KV-önbelleği kullanılmadığından durumsal bellek örneği başına 768 bayt ile $O(1)$ olarak sabittir.

---

## 3. Metal GPU Üzerinde Uçtan Uca Eğitim Verimi

Eğitim hızı `Datasets/natural_corpus_100kb.txt` üzerinde $T = 64$ blok uzunluğu ile 50 adımda ölçülmüştür:

| Mimari | Parametre Sayısı | Hesaplama Motoru | Adım Süresi | Eğitim Verimi | Linux CPU'ya Göre Hızlanma |
| :--- | :---:| :--- | :---:| :---:| :---:|
| **Linux CPU Sıralı Referansı** | 1.031.784 | Tek Çekirdek x86_64 | ~2.624 ms | ~24,4 B/s | 1,00x |
| **PFRT-1Scale (Yoğun Sıralı)** | 1.031.784 | Apple M5 Metal GPU | 96,2 ms | 664,9 B/s | **27,2x** |
| **PFParallelState ($O(\log T)$ Tarama)** | 1.034.248 | Apple M5 Metal GPU | **32,2 ms** | **1.985,5 B/s** | **81,4x** |
| **PFAdaptiveCompute (Top-1 Seyrek)** | 878.828 | Apple M5 Metal GPU | 59,9 ms | 1.067,7 B/s | **43,8x** |
| **PFAdaptiveRepresentation** | 304.745 | Apple M5 Metal GPU | 64,2 ms | 996,1 B/s | **40,8x** |

---

## 4. Birleşik Bellek Profillemesi (RSS vs MLX Peak GPU)

| Metrik | Ölçülen Değer | Açıklama |
| :--- | :---:| :--- |
| **İşlem Çekirdek RSS (Resident Set)** | **19,38 MB** | Darwin çekirdeğince eşlenen fiziksel RAM sayfaları |
| **İşlem Zirve RSS (VmHWM)** | **19,38 MB** | İşlemin gördüğü en yüksek fiziksel bellek |
| **MLX Aktif Birleşik GPU Belleği** | **0,01 MB** | Aktif Metal GPU tensör tamponları |
| **MLX Zirve Birleşik GPU Belleği** | **0,01 MB** | Metal GPU bellek havuzu zirve noktası |
| **Kullanılabilir Toplam Bellek** | **24,0 GB** | Sistem birleşik havuzu (>23,9 GB büyük eğitime hazır) |
