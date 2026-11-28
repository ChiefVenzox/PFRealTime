# Hesaplamasal Ölçeklenme Analizi: Micro Ölçeğinden Bir Milyar Parametreye

## 1. Tam Mimari Ölçeklenme Matrisi

Faz 1'den Faz 15'e kadar PFRealTime, 100 bin parametrelik bir kavram kanıtından 1 Milyar parametrelik tam temel modele genişlemiştir:

| Ölçek | Profil / Mimari | Katman $L$ | Boyut $D_{in}$ | Durum $D_{state}$ | Doğrulanmış Parametre | Ağırlık RAM (FP32) | Donanım Modu |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Micro** | Tek Katmanlı Özyineleme | 1 | 64 | 64 | **46.472** | 0,18 MB | CPU / Metal |
| **1M** | Çok Katmanlı Sıralı RNN | 4 | 160 | 240 | **1.031.784** | 3,94 MB | Metal GPU |
| **1M (Tarama)**| Geniş Paralel Tarama | 1 | 352 | 512 | **1.034.248** | 3,95 MB | Metal GPU |
| **1M (V3)** | Seyrek MoE + Matris V2 | 4 | 240 | 240 | **1.004.520** | 3,83 MB | Metal GPU |
| **10M** | Yığın Paralel Durum | 4 | 1024 | 1792 | **10.299.656** | 39,29 MB | Metal GPU |
| **50M** | Yığın Paralel Durum | 6 | 1024 | 2048 | **50.927.880** | 194,27 MB | Metal GPU |
| **124M** | Yığın Paralel Durum | 12 | 1024 | 2560 | **126.499.080** | 482,56 MB | Metal GPU |
| **500M** | Yığın Paralel Durum | 24 | 1536 | 3456 | **510.778.632** | 1,90 GB | Metal GPU |
| **1B** | Yığın Paralel Durum | 27 | 2048 | 4608 | **1.020.836.616** | **3,80 GB** | Metal GPU |

---

## 2. Ölçeklenme Kanunları: Parametre ve Eğitim İşlem Hacmi

| Ölçek | Parametre | Blok Uzunluğu | Yığın Boyutu | Adım Gecikmesi (Metal) | Bayt İşlem Hacmi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1M** | 1,03M | 64 | 1 | ~14,5 ms | **4.413,8 Bayt/sn** |
| **10M** | 10,30M | 64 | 1 | ~22,8 ms | **2.807,0 Bayt/sn** |
| **50M** | 50,93M | 64 | 1 | ~78,4 ms | **816,3 Bayt/sn** |
| **124M** | 126,50M | 64 | 1 | ~240,5 ms | **266,1 Bayt/sn** |
| **500M** | 510,78M | 32 | 1 | ~1.007,0 ms | **31,8 Bayt/sn** |
| **1B** | 1.020,84M | 32 | 1 | ~39.480,0 ms | **0,81 Bayt/sn** |

### Temel Çıkarımlar:
- Doğrusal durum özyinelemesi, tüm ölçeklerde $\mathcal{O}(1)$ sabit çıkarım belleğini korumaktadır.
- 1B ölçeğinde Apple Metal GPU üzerinde paralel tarama, bellek sınırlarını aşmadan tamamen kararlı çalışmaktadır.
