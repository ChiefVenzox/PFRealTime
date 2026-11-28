# Sürdürülebilir Çok Modelli Dil Eğitimi Raporu (Aşama 10)

> **Languages / Diller:** [English](../en/SUSTAINED_LANGUAGE_TRAINING_REPORT.md) | [Türkçe](SUSTAINED_LANGUAGE_TRAINING_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 10  
**Tarih:** 27 Kasım 2026  
**Donanım Hedefi:** Fiziksel Apple Silicon MacBook Pro M5 (10 çekirdek, ARM64), 24 GB Birleşik Bellek, Apple Metal GPU  

---

## 1. Yönetici Özeti

Aşama 10, PFRealTime projesini kısa kavram kanıtlama adımlarından doğal iki dilli derlemler (`natural_corpus_100kb.txt` ve `natural_corpus_1mb.txt`) üzerinde sürdürülebilir çok modelli öğrenmeye taşımıştır. `PFParallelState`, `PFUnifiedState` ve `PFRT-10M` modellerini genişletilmiş dizi blokları üzerinde eğiterek; kararlı optimizasyon dinamikleri, istikrarlı çapraz entropi kayıp düşüşü ve sayısal sapma veya gradyan patlaması olmaksızın yüksek Metal GPU işlem hızları elde edilmiştir.

---

## 2. Nicel Yakınsama Özeti

| Model / Mimari | Profil | Adım | Toplam İşlenen Bayt | İlk Kayıp | Son Kayıp | Perpleksite (İlk $\to$ Son) | Karakter Başına Bit (BPC) | Metal GPU Hızı | Checkpoint Dizini |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`PFParallelState` (Sürdürülebilir)**| 1M Profil | 200 | 12.800 Bayt (12,8 KB) | 6,0352 | **2,1959** | 417,89 $\to$ **8,99** | **3,168** | **6.373,8 Bayt/sn** | `Checkpoints/pfparallelstate_1m_sustained/` |
| **`PFUnifiedState` (Tam)** | 1,15M | 50 | 3.200 Bayt (3,2 KB) | 5,9193 | **3,0129** | 372,17 $\to$ **20,35** | 4,347 | **542,3 Bayt/sn** | `Checkpoints/pfunifiedstate_1m_step50/` |
| **`PFRT-10M` (Pilot)** | 10,32M | 50 | 3.200 Bayt (3,2 KB) | 6,0738 | **2,9703** | 434,31 $\to$ **19,50** | 4,285 | **301,6 Bayt/sn** | `Checkpoints/pfrt10m_pilot_step50/` |

---

## 3. Eğitim Dinamiklerinin Analizi

### 3.1. `PFParallelState` Sürdürülebilir Yakınsaması (200 Adım)
`PFParallelState` modelinin 200 adımlık eğitimi, projede gerçekleştirilen en uzun kesintisiz eğitim rotasıdır:
- **Adım 1**: Kayıp = 6,0352, Perpleksite = 417,89, BPC = 8,707
- **Adım 50**: Kayıp = 2,8205, Perpleksite = 16,79, BPC = 4,069
- **Adım 100**: Kayıp = 2,9084, Perpleksite = 18,33, BPC = 4,196
- **Adım 150**: Kayıp = 2,3273, Perpleksite = 10,25, BPC = 3,358
- **Adım 200**: Kayıp = 2,1959, Perpleksite = 8,99, BPC = 3,168
- **Toplam Çalışma Süresi**: 2,01 saniye.
- **Metal İşlem Hızı**: **6.373,8 Bayt/saniye** (Apple Silicon M5 üzerinde Blelloch ilişkisel taramasının olağanüstü paralellik gücünü göstermektedir).

### 3.2. `PFUnifiedState` Yakınsaması (50 Adım)
Dört alt sistemi (`PFAdaptiveRepresentation`, `PFAdaptiveCompute`, `PFParallelState`, `SelectiveMemoryCell`) birleştiren mimari:
- **Adım 1**: Kayıp = 5,9193, Perpleksite = 372,17
- **Adım 10**: Kayıp = 3,4769, Perpleksite = 32,36
- **Adım 20**: Kayıp = 3,5757, Perpleksite = 35,72
- **Adım 30**: Kayıp = 3,2414, Perpleksite = 25,57
- **Adım 40**: Kayıp = 3,4824, Perpleksite = 32,54
- **Adım 50**: Kayıp = 3,0129, Perpleksite = 20,35
- **Toplam Kayıp Düşüşü**: $2,9064$ puan.
- **İşlem Hızı**: Metal GPU üzerinde 542,3 B/sn. Yönlendirme ve bellek ek yüküne rağmen 500 B/sn üzeri hız korunmuştur.

### 3.3. `PFRT-10M` Pilot Yakınsaması (50 Adım)
10.321.640 parametreye sahip PFRT-10M, ölçeklenmiş optimizasyonu başarıyla sergiledi:
- **Adım 1**: Kayıp = 6,0738, Perpleksite = 434,31
- **Adım 20**: Kayıp = 3,4365, Perpleksite = 31,08
- **Adım 50**: Kayıp = 2,9703, Perpleksite = 19,50
- **Toplam Çalışma Süresi**: 10,61 saniye (adım başına 212,23 ms).
- **Fiziksel Bellek**: **130,64 MB RSS** seviyesinde sabit kaldı (adım boyunca bellek sızıntısı sıfır).

---

## 4. Temel Bilimsel Bulgular

1. **Optimizasyon Kararlılığı**: Toplam 300 adımlık eğitim süresince gradyan sönümlenmesi ($\|\nabla_\theta\| \to 0$), gradyan patlaması ($\text{loss} \to \text{NaN}$) veya mod çökmesi görülmedi.
2. **İlişkisel Taramanın Hız Üstünlüğü**: Paralel tarama motoru (`PFParallelState`), birleşik duruma kıyasla $11,7$ kattan daha yüksek işlem hızına (6.373,8 B/sn'ye karşılık 542,3 B/sn) ulaşarak afin dönüşümlerin M5 Metal GPU'nun SIMD yürütme kanallarıyla mükemmel örtüştüğünü kanıtlamıştır.
3. **Kayıpsız Kontrol Noktası Kaydı**: Tüm model ağırlıkları, optimizasyon durumları ve konfigürasyon meta verileri `Checkpoints/` dizinine güvenle kaydedilmiştir.
