# Yerel Apple Silicon M5 ve Metal GPU Performans Raporu (Aşama 10)

> **Languages / Diller:** [English](../en/NATIVE_METAL_PERFORMANCE_REPORT.md) | [Türkçe](NATIVE_METAL_PERFORMANCE_REPORT.md)

**Donanım:** Apple Silicon MacBook Pro M5 (10 Çekirdekli CPU, 10 Çekirdekli GPU, 16 Çekirdekli Neural Engine)  
**Bellek:** 24 GB Birleşik Bellek (CPU ve GPU Tarafından Paylaşılan Adres Alanı)  
**İşletim Sistemi ve Metal:** macOS 26.7.3 (Darwin 25.6.0), Apple Metal 32023.922  
**Aşama:** Aşama 10  
**Tarih:** 27 Kasım 2026  

---

## 1. Yönetici Özeti

Aşama 10, fiziksel Apple Silicon M5 donanımı üzerinde ampirik olarak doğrulanmış kesin performans metriklerini ortaya koyar. Önceki GPU bellek profilleme belirsizlikleri giderilmiş, ilk bayta ulaşma süresi (TTFB) hassas biçimde ayrıştırılmış ve tek adımlı çıkarım ile paralel eğitim hızları ölçülmüştür.

---

## 2. MLX Tepe Bellek İncelemesi ve Kök Neden Çözümü

Aşama 9'da raporlanan `MLX.Memory.peakMemory = 0,01 MB` değeri, Aşama 10'da yapılan özel çalışma zamanı denetimi ile aydınlatılmıştır:

### Ampirik Denetim:
1. **Program Başlangıcında (Tensör İşlemlerinden Önce)**:
   - `MLX.Memory.activeMemory`: **0,04 MB**
   - `MLX.Memory.peakMemory`: **0,04 MB**
   - `MLX.Memory.cacheMemory`: **0,00 MB**
2. **10,5 MB Normal Tensör Tahsisinin Hemen Ardından (`[2048, 1280]`)**:
   - `MLX.Memory.activeMemory`: **10,04 MB**
   - `MLX.Memory.peakMemory`: **10,04 MB**
   - `MLX.Memory.cacheMemory`: **0,00 MB**

### Kök Neden Analizi:
- **Örnekleme Zamanlaması**: Aşama 9'daki sorgu, eğitim tensörleri tahsis edilmeden önce soğuk başlangıçta çalıştırılmıştı. Tensörler belleğe yazıldığında tepe bellek Metal tahsislerini derhal ve doğru şekilde yansıtmaktadır ($10,04\text{ MB} = 0,04\text{ taban} + 10,00\text{ tensör}$).
- **Metal Bellek Havuzu Yeniden Kullanımı (`cacheMemory`)**: MLX, cihaz bellek havuzunu yönetir. Ara tensörler serbest bırakıldığında bellek işletim sistemi yerine havuzda tutulur ve sonraki adımlar sıfır tahsis ek yüküyle çalışır.
- **Fiziksel RSS ve GPU Birleşik Bellek Farkı**: PFRT-10M eğitimi sırasındaki 130,64 MB RSS değeri Swift çalışma zamanını ve kütüphaneleri içerirken, MLX sayacı doğrudan GPU tensör tahsislerini izler.

---

## 3. Uçtan Uca Gecikme ve Gerçek TTFB Ayrımı

Örnekleme ek yükünü sinirsel hesaplamadan ayırmak için Gerçek İlk Bayta Ulaşma Süresi (TTFB) iki bileşen halinde ölçülmüştür:

| Profil | Gerçek TTFB (Uçtan Uca) | Sinirsel Durum Adımı Gecikmesi | Logit Örnekleme Gecikmesi | Örnekleme Oranı | İşlem Hızı (Bayt/sn) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PFRT-Micro** | **0,818 ms** | 0,609 ms | 0,209 ms | %25,5 | 1.222,5 B/sn |
| **PFRT-1M** | **0,809 ms** | 0,618 ms | 0,191 ms | %23,6 | 1.236,1 B/sn |

Her iki mimari de **milisaniye altı gecikmeye** ($<1\text{ ms}$ TTFB) ulaşarak PFRealTime'ın Apple Silicon üzerinde gerçek zamanlı etkileşim yeteneğini kanıtlamıştır.

---

## 4. Ablasyon Modları Boyunca Tek Adım Çıkarım Gecikmesi

Aynı donanım üzerinde 5 farklı `PFUnifiedState` konfigürasyonu test edilmiştir:

| Konfigürasyon | Toplam Parametre | Aktif Parametre | Tek Adım Gecikmesi (ms) | Notlar |
| :--- | :--- | :--- | :--- | :--- |
| **Tam Birleşik Mimari** | 1.150.581 | 696.981 | **1,914 ms** | Tüm 4 alt sistem aktif |
| **Ablasyon: Yönlendirmesiz** | 1.150.065 | 696.465 | **0,908 ms** | Yoğun uzman değerlendirmesi |
| **Ablasyon: Gösterimsiz** | 951.532 | 497.932 | **0,691 ms** | Doğrudan bayt gömmesi |
| **Ablation: Belleksiz** | 944.821 | 491.221 | **0,992 ms** | Yalnızca hızlı durum |
| **Ablasyon: Saf Paralel Taban** | 745.256 | 291.656 | **0,305 ms** | Maksimum ham hız |

---

## 5. Sürdürülebilir Metal GPU Eğitim Hızları

- **`PFParallelState` Sürdürülebilir (200 Adım)**: Metal GPU üzerinde **6.373,8 Bayt/saniye** (Blelloch taraması).
- **`PFUnifiedState` (50 Adım)**: Metal GPU üzerinde **542,3 Bayt/saniye**.
- **`PFRT-10M` Pilot (50 Adım)**: Metal GPU üzerinde **301,6 Bayt/saniye** ($212,23\text{ ms / adım}$).
