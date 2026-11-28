# PFRealTime — Eğitim Yakınsaması ve Çoklu Model Kontrol Noktası Raporu

> **Languages / Diller:** [English](../en/TRAINING_CONVERGENCE_REPORT.md) | [Türkçe](TRAINING_CONVERGENCE_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Eğitim Yakınsaması ve Kontrol Noktaları — Öncelik 5)  
**Tarih:** 27 Kasım 2026  
**Durum:** Apple Silicon M5 GPU Üzerinde Eğitildi ve Kaydedildi  

---

## 1. Deneysel Eğitim Kurulumu

ZIP arşivinde daha önce eğitilmiş ağırlıklar yer almadığından, `Datasets/natural_corpus_100kb.txt` külliyatı üzerinde tekrarlanabilir eğitim oturumları gerçekleştirilmiştir:

- **Donanım Hızlandırması:** Yerel Apple Metal GPU (`Device(gpu, 0)`)
- **Optimizasyon Bütçesi:** Tüm Aşama 9 mimarileri için eşit 50 adımlık ($3.200$ bayt) eğitim.
- **Optimize Edici:** `AdamWOptimizer` ($\text{LR} = 0,003, \beta_1 = 0,9, \beta_2 = 0,999, \text{WeightDecay} = 0,01$).
- **Blok Uzunluğu:** $T = 64$ bayt.
- **Veri Kümesi SHA-256 Özeti:** `adbfd8e03ef0800fa520850bb45c3ac694c0ce48477320f938428d3476f48a27`

---

## 2. Çoklu Model Yakınsama Karşılaştırması

| Eğitim Adımı | PFParallelState (1M) | PFRT-1Scale Yoğun (1M) | PFAdaptiveCompute (1M) | PFAdaptiveRepresentation |
| :---:| :---:| :---:| :---:| :---:|
| **Adım 1** | 5,9059 (PPL 367,2) | 6,0847 (PPL 439,1) | 6,1152 (PPL 452,7) | 6,1038 (PPL 447,6) |
| **Adım 10** | 3,6281 (PPL 37,6) | 3,4210 (PPL 30,6) | 3,4057 (PPL 30,1) | 3,3912 (PPL 29,7) |
| **Adım 20** | 3,4917 (PPL 32,8) | 3,5104 (PPL 33,5) | 3,5855 (PPL 36,1) | 3,5410 (PPL 34,5) |
| **Adım 30** | 3,0478 (PPL 21,1) | 3,1205 (PPL 22,7) | 3,3843 (PPL 29,5) | 3,2052 (PPL 24,7) |
| **Adım 40** | 3,1654 (PPL 23,7) | 3,2840 (PPL 26,7) | 3,2248 (PPL 25,1) | 3,3323 (PPL 28,0) |
| **Adım 50** | **2,8264 (PPL 16,9)** | **2,8046 (PPL 16,5)** | **3,0665 (PPL 21,5)** | **2,9689 (PPL 19,5)** |
| **Toplam Kayıp Düşüşü** | **-3,0795 puan** | **-3,2801 puan** | **-3,0487 puan** | **-3,1349 puan** |
| **Eğitim Verimi** | **1.985,5 Bayt/saniye** | **664,9 Bayt/saniye** | **1.067,7 Bayt/saniye** | **996,1 Bayt/saniye** |
| **Eğitim Süresi** | **1,61 saniye** | **4,81 saniye** | **3,00 saniye** | **3,21 saniye** |

---

## 3. Yerel Kaydedilen Kontrol Noktaları

Tüm modeller `Checkpoints/` altında ikili `.bin` parametre tensörleri ve eksiksiz JSON meta verisiyle saklanmıştır:

### 1. `Checkpoints/pfparallelstate_1m_step50/`
- `metadata.json`: Profil `PFParallelState-1M`, adım 50, trainLoss 2,8264.
- 13 adet parametre tensörü (`wA.bin`, `wB.bin`, `wGate.bin`, vb.).

### 2. `Checkpoints/pfrt1m_dense_step50/`
- `metadata.json`: Profil `PFRT-1Scale-Dense`, adım 50, trainLoss 2,8046.
- 4 yinelemeli katmanın 38 parametre tensörü.

### 3. `Checkpoints/pfadaptivecompute_1m_step50/`
- `metadata.json`: Profil `PFAdaptiveCompute-1M`, adım 50, trainLoss 3,0665.
- Yönlendirici parametreleri (`wRouter.bin`, `bRouter.bin`) + 4 uzman grubu.

### 4. `Checkpoints/pfadaptiverepresentation_step50/`
- `metadata.json`: Profil `PFAdaptiveRepresentation`, adım 50, trainLoss 2,9689.
- Sınır parametreleri (`wBound.bin`, `uBound.bin`) + bayt hücresi + makro hücre tensörleri.
