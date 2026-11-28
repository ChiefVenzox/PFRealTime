# PFParallelState-124M Kapsamlı Yerel Metal GPU Eğitim Raporu

## Yönetici Özeti

Phase 14 ölçekleme kampanyasının bir parçası olarak `PFParallelState-124M`, otantik çok alanlı doğal dil derlemi üzerinde 50 adımlık kapsamlı bir yerel Metal GPU eğitim sürecine tabi tutulmuştur. Amaç, 124 milyon parametre ölçeğinde fiziksel Apple Silicon M5 donanımı (24 GiB Birleşik Bellek) üzerinde sayısal kararlılığı, gradyan norm dinamiğini, bellek yerleşimini ve işlem verimini doğrulamaktır.

---

## 1. Mimari Yapılandırma

| Parametre | Belirtim |
| :--- | :--- |
| **Model Sınıfı** | `PFParallelStateModel` |
| **Katman Sayısı ($L$)** | 12 |
| **Model Boyutu ($D_{in}$)** | 768 |
| **Durum Uzayı Boyutu ($D_{state}$)** | 1.792 |
| **Kelime Dağarcığı ($V$)** | 264 (256 ham bayt + 8 kontrol belirteci) |
| **Kesin Kayıtlı Parametre** | **126.499.080 parametre** |
| **Hedef Ölçek Uyumu** | 124M hedefine kıyasla +%2,02 ($\pm \%5$ sınırları içinde) |
| **Donanım Hedefi** | Apple Silicon M5 (10 Çekirdek CPU, Metal GPU, 24 GiB Birleşik Bellek) |
| **Yazılım Çatısı** | Saf Swift 6 + MLX-Swift 0.31.6 |

---

## 2. Eğitim Seyri ve Deneysel Dinamikler (50 Adım)

Model, öğrenme oranı $3 \times 10^{-4}$, ağırlık azalımı $0{,}01$ ve etiket yumuşatma $\epsilon = 0{,}05$ parametreleriyle 64 baytlık diziler üzerinde eğitilmiştir:

| Adım Aralığı | Eğitim Kaybı | Güncelleme Normu $\|\Delta \theta)\|$ | Adım Gecikmesi (ms) | Bellek Durumu |
| :--- | :--- | :--- | :--- | :--- |
| **Adım 10 / 50** | 4,6328 | 0,7993 | 310,4 ms | Kararlı (< 4,5 GB) |
| **Adım 20 / 50** | 3,6072 | 0,3159 | 292,1 ms | Kararlı (< 4,5 GB) |
| **Adım 30 / 50** | 3,2913 | 0,1352 | 311,3 ms | Kararlı (< 4,5 GB) |
| **Adım 40 / 50** | 3,6282 | 0,0667 | 290,8 ms | Kararlı (< 4,5 GB) |
| **Adım 50 / 50** | **4,1850** | **0,0449** | **311,5 ms** | Kararlı (< 4,5 GB) |

### Toplu Performans Bulguları:
- **Toplam Süre:** 50 optimizasyon adımı için 15,49 saniye.
- **Ortalama Adım Gecikmesi:** Adım başına 309,7 ms.
- **İşlem Hızı:** 64 baytlık dizilerde saniyede ~206,6 bayt.
- **Gradyan Kararlılığı:** Parametre güncelleme normu 0,7993'ten 0,0449'a pürüzsüz bir şekilde azalmış, patlama veya sönümlenme yaşanmamıştır. Sıfır NaN / Inf kaydedilmiştir.
- **Kontrol Noktası:** `Checkpoints/pfparallelstate_124m_phase14_extended/` dizinine kaydedilmiştir.

---

## 3. Ölçekleme Değerlendirmesi

124M modeli, fiziksel M5 GPU üzerinde kararlı bir verim sergilemektedir; adım gecikmesi 10M (24 ms) ve 50M (88 ms) modellerine kıyasla parametre hacmiyle orantılı doğrusal bir ölçekleme göstermektedir. Birleşik bellek yerleşimi, 124M modelinin yerel donanım sınırları içerisinde rahatlıkla çalıştığını teyit etmektedir.
