# PFParallelState500M Yapay Sinir Mimarisi ve Apple Silicon Sınırlandırılmış Pilot Raporu

## Yönetici Özeti

Phase 14, PFRealTime projesinde tarihi bir dönüm noktasını temsil etmektedir: Swift 6, MLX-Swift ve Apple Metal GPU kullanılarak doğrudan fiziksel Apple Silicon M5 donanımı üzerinde **yarım milyar parametreli (500M) durumlu sinirsel dil mimarisi** hayata geçirilmiş, başlatılmış ve eğitilmiştir.

Model tam olarak **510.778.632 parametre** kaydetmiştir; bu değer hedeflenen 500M ölçeğinden yalnızca **+%2,16** oranında bir sapma göstermektedir (şartnamede istenen $\pm \%5{,}0$ tolerans aralığı $[475\text{M}, 525\text{M}]$ ile tam uyumludur).

---

## 1. Mimari Yapılandırma ve Hiperparametreler

`PFParallelState500M`, paralel durum uzayı formülasyonunu 24 derin yinelemeli katman boyunca ölçeklemektedir:

| Hiperparametre | Sembol | Değer | Mimari Rol |
| :--- | :--- | :--- | :--- |
| **Katman Sayısı** | $L$ | **24** | Derin paralel durum derinliği |
| **Model Boyutu** | $D_{in}$ | **1.536** | Giriş ve artık bağlantı kanal genişliği |
| **Durum Boyutu** | $D_{state}$ | **3.456** | Paralel durum uzayı yineleme kapasitesi |
| **Kelime Dağarcığı** | $V$ | **264** | 256 ham bayt + 8 kontrol belirteci |
| **İleri Besleme Genişlemesi** | - | $2{,}25\times$ | Asimetrik projeksiyon oranı |
| **Toplam Kayıtlı Parametre** | $\Theta$ | **510.778.632** | Doğrulanmış parametre sayısı |
| **Nominal Hedef** | - | 500.000.000 | $\pm \%5$ tolerans aralığı: $[475\text{M}, 525\text{M}]$ |
| **Hedef Sapması** | $\Delta$ | **+%2,16** | **TAM UYUMLU** |
| **Ağırlık Bellek Ayak İzi** | $M_{\text{ağırlık}}$ | **1,90 GB (FP32)** | Birleşik Bellek sınırları içinde |

---

## 2. Matematiksel Durum Formülasyonu

Katman $l \in [1, 24]$ ve zaman adımı $t$ için:
1. **Giriş Projeksiyonu:** $u_t = W_u x_t + b_u \in \mathbb{R}^{D_{state}}$
2. **Seçici Durum Sönümlenmesi:** $\lambda_t = \sigma(W_\lambda x_t + b_\lambda) \in (0, 1)^{D_{state}}$
3. **Paralel Durum Yinelemesi:** $s_t = \lambda_t \odot s_{t-1} + (1 - \lambda_t) \odot u_t$
4. **Çıkış Projeksiyonu:** $y_t = W_o (s_t \odot \text{SiLU}(u_t)) + b_o \in \mathbb{R}^{D_{in}}$
5. **Katman Normalizasyonu ve Artık Ekleme:** $x_{t}^{(l+1)} = \text{LayerNorm}(x_t^{(l)} + y_t)$

---

## 3. Metal GPU Sınırlandırılmış Eğitim Pilotu (10 Adım)

Sınırlandırılmış eğitim pilotu, gradyan kırpma (norm 1.0) ve etiket yumuşatma $\epsilon = 0{,}05$ parametreleriyle 32 baytlık diziler üzerinde `ParallelState500MTrainer` motoruyla yürütülmüştür:

| Adım | Eğitim Kaybı | Güncelleme Normu $\|\Delta \theta)\|$ | Adım Gecikmesi (ms) | Birleşik Bellek Kullanımı |
| :--- | :--- | :--- | :--- | :--- |
| **Adım 1** | 6,0286 | 4,3524 | 2.937,6 ms | ~4,8 GB (Shader derleme) |
| **Adım 2** | 6,9545 | 2,9530 | 1.195,7 ms | ~5,1 GB |
| **Adım 3** | 7,0466 | 2,2986 | 1.098,0 ms | ~5,1 GB |
| **Adım 4** | 5,7082 | 1,8981 | 1.039,7 ms | ~5,1 GB |
| **Adım 5** | 5,5032 | 1,6087 | 1.108,5 ms | ~5,1 GB |
| **Adım 6** | 5,2891 | 1,4032 | 1.046,0 ms | ~5,1 GB |
| **Adım 7** | 6,5952 | 1,2404 | 1.083,0 ms | ~5,1 GB |
| **Adım 8** | 4,3312 | 1,0987 | 1.053,3 ms | ~5,1 GB |
| **Adım 9** | 3,7938 | 0,9957 | 1.055,6 ms | ~5,1 GB |
| **Adım 10** | **3,9639** | **0,9035** | **1.085,0 ms** | **~5,1 GB** |

### Yürütme Analizi:
- **Yakınsama:** Kayıp değeri 6,0286'dan 3,9639'a inmiştir (10 adımda %34,2 düşüş).
- **Kararlı Durum Gecikmesi:** Metal çekirdek ısınmasının ardından gecikme ortalama **1.070 ms/adım** (~0,93 adım/saniye) seviyesine oturmuştur.
- **Toplam Süre:** 12,70 saniye.
- **Bellek Ayak İzi:** Zirve Birleşik Bellek ~5,1 GB seviyesinde sınırlandırılmış olup, makinedeki 24 GiB RAM sınırının çok altında güvenli bir şekilde çalışmıştır.
- **Kontrol Noktası:** `Checkpoints/pfparallelstate_500m_phase14_pilot/` dizinine kaydedilmiştir.
