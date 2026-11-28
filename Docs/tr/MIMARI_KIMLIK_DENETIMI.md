# PFRealTime — Mimari Kimlik Denetimi ve Uyumsuzluk Uzlaştırması

## 1. Bağlam ve Gerekçe

Faz 18 bilimsel dürüstlük denetimi sırasında, geçmiş kontrol noktaları ve mimari tanımları arasında nominal model isimleri ile fiziksel parametre tahsisleri arasında bir tutarsızlık tespit edilmiştir:

Faz 17 araştırma raporlarında `PFRT-10M` olarak adlandırılan model şu yapılandırmayı başlatmaktaydı:
```swift
PFParallelState(vocabSize: 264, embeddingDim: 512, stateDim: 1024)
```
Bu konfigürasyonun fiziksel parametre hesabı:
- **Girdi Gömme Katmanı**: $264 \times 512 = 135.168$ parametre
- **Tekrarlayan Durum Ağırlığı $W_A$**: $1024 \times 1024 = 1.048.576$ parametre
- **Girdi İzdüşüm Ağırlığı $W_B$**: $1024 \times 512 = 524.288$ parametre
- **Durum İzdüşüm Ağırlığı $W_{\text{proj}}$**: $512 \times 1024 = 524.288$ parametre
- **Çıktı Başlığı $W_{\text{out}}$**: $264 \times 512 = 135.168$ parametre
- **Sapmalar (Biases)**: $1024 + 1024 + 512 + 264 = 2.824$ parametre
- **Normalizasyon**: $512 + 512 = 1.024$ parametre
- **Çok Ölçekli Kapılar**: $662.016$ parametre
- **Toplam Fiziksel Parametre**: **3.033.352 parametre** (~3,03M).

Dolayısıyla, Faz 17 kontrol noktası 10 milyon değil, tam olarak 3.033.352 parametre içermekteydi.

---

## 2. Mimari Sicilinde Resmi Yeniden Tescil

Geçmiş kontrol noktalarının bütünlüğünü bozmadan tam şeffaflık sağlamak için [ArchitectureRegistry.swift](../../Sources/PFCore/ArchitectureRegistry.swift) güncellenmiştir:

### A. Tarihsel 3M Profili
- **Tanımlayıcı**: `pfrt3M_parallel_dense`
- **İsim**: `PFRT-3M-Parallel-Dense-1L`
- **Özellikler**: Tek katman, $E = 512, S = 1024, V = 264$
- **Toplam Parametre**: **3.033.352**
- **İşlev**: Faz 17 kontrol noktasının tam mimarisini korur.

### B. Gerçek Temel 10M Profili
- **Tanımlayıcı**: `pfrt10M_parallel_single`
- **İsim**: `PFRT-10M-Parallel-Single-1L`
- **Özellikler**: Tek katman, $E = 1024, S = 1792, V = 264$
- **Toplam Parametre**: **9.470.728** (10M hedefine %5,3 yakınlık)
- **İşlev**: Faz 18'de 18 dakika boyunca eğitilen birincil temel model.

### C. Faz 18 Çok Zaman Ölçekli Adaptif V2
- **Tanımlayıcı**: `pfrt1M_adaptive_v2`
- **İsim**: `PFRT-1M-Adaptive-State-V2`
- **Özellikler**: $E = 352, S_{\text{fast}} = 170, S_{\text{mid}} = 170, S_{\text{slow}} = 172$
- **Toplam Parametre**: **1.093.447**

### D. Faz 18 Hiyerarşik Hesaplama V2
- **Tanımlayıcı**: `pfrt1M_hierarchical_v2`
- **İsim**: `PFRT-1M-Hierarchical-Compute-V2`
- **Özellikler**: Seviye 1 (128d) + Seviye 2 (256d + sınır) + Seviye 3 (512d)
- **Toplam Parametre**: **1.188.489**

---

## 3. Parametre Doğrulama Matrisi

| Sicil Kimliği | Profil | Gömme ($E$) | Durum ($S$) | Kesin Ağırlık | Boyut (FP32) | Durum |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `pfrt3M_parallel_dense` | Tarihsel Faz 17 | 512 | 1024 | 3.033.352 | 12,13 MB | Denetlendi |
| `pfrt10M_parallel_single` | Faz 18 Temel Model | 1024 | 1792 | 9.470.728 | 37,88 MB | 18 dk Eğitildi |
| `pfrt1M_adaptive_v2` | Faz 18 Çok Ölçekli | 352 | 512 (bölünmüş) | 1.093.447 | 4,37 MB | Doğrulandı |
| `pfrt1M_hierarchical_v2`| Faz 18 Hiyerarşik | 128/256/512 | 128/256/512 | 1.188.489 | 4,75 MB | Doğrulandı |
| `pfrt1B_parallel_dense` | Bir Milyar Parametre | 8192 | 16384 | 1.020.836.616 | 4,08 GB | Denetlendi |

Bu denetim tüm isimlendirme çelişkilerini çözerek kod, kontrol noktası ikilileri ve bilimsel belgeler arasında kusursuz bir uyum sağlamıştır.
