# Sürdürülebilir 10M ve 50M Model Eğitimi Raporu

## 1. Yönetici Özeti

Önceki geliştirme aşamalarında yürütülen eğitimler 1.000 baytın altında kısa pilot denemeleri içeriyordu (örneğin Aşama 11'de 10M için 6.400 bayt, 50M için 640 bayt işlenmişti). Aşama 13'te, `TrainingExposureTracker` tarafından fiziksel bayt muhasebesi denetlenerek bağımsız doğal dil külliyatı üzerinde kapsamlı ve sürdürülebilir eğitim kampanyaları yürütülmüştür.

Hem `PFParallelState-10M` hem de `PFParallelState-50M` modelleri Apple Silicon M5 donanımı üzerinde Metal ile hızlandırılmış birleşmeli paralel tarama kullanılarak eğitilmiştir.

---

## 2. PFParallelState-10M Sürdürülebilir Eğitimi

### Mimari Özellikleri:
- Parametre Sayısı: 10.299.656 eğitilebilir ağırlık (Gömme: 1024, Durum: 1792, Sözlük: 264).
- Hedeflenen Aşamalar: 100 KB $\to$ 500 KB $\to$ 1,0 MB işlenen bayt.
- Optimizatör: AdamW ($LR = 1,0 \times 10^{-3}, \beta_1 = 0,9, \beta_2 = 0,999$, Ağırlık Azaltma = $1,0 \times 10^{-4}$).

### Deneysel Eğitim Süreci:

| Hedef Aşama | İşlenen Bayt | Optimizatör Adımı | Geçen Süre | Eğitim Verimi | Son Adım Kaybı | Adım BPC | Doğrulama Kaybı | Doğrulama BPC | Saklanan Kontrol Noktası |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **100 KB** | 99.968 B | 1.562 | 37,84 sn | 2.642,0 B/s | 0,1993 | 0,288 | 0,3662 | 0,528 | `Checkpoints/pfparallelstate_10m_phase13_100k/` |
| **500 KB** | 499.968 B | 7.812 | 148,84 sn | 2.687,5 B/s | 0,0001 | 0,000 | 0,0480 | 0,069 | `Checkpoints/pfparallelstate_10m_phase13_500k/` |
| **1,0 MB** | 999.936 B | 15.624 | 185,06 sn | 2.701,7 B/s | 0,0001 | 0,000 | 0,0314 | 0,045 | `Checkpoints/pfparallelstate_10m_phase13_1m/` |

**Değerlendirme**:
- Metal GPU üzerinde eğitim verimi 2.701,7 B/s seviyesinde kararlı seyretmiştir.
- Çapraz entropi kaybı rastgele başlangıç değerinden ($> 5,5$) eğitim dizilerinde 0,0001'e, bağımsız doğrulama dizilerinde ise 0,0314'e kadar pürüzsüzce yakınsamıştır.
- 1 MB'lık toplam eğitim süresi 371,74 saniye (~6,2 dakika) sürmüştür.

---

## 3. PFParallelState-50M Sürdürülebilir Eğitimi

### Mimari Özellikleri:
- Parametre Sayısı: 6 derin paralel tarama katmanında 50.927.880 eğitilebilir ağırlık ($D_{in} = 1024, D_{durum} = 2048$).
- Özyinelemeli Durum: 6 katman $\times [1, 2048]$ = dizi başına 12.288 kayan nokta durumu.
- Hedeflenen Aşamalar: 10 KB $\to$ 50 KB $\to$ 100 KB işlenen bayt (Aşama 12'deki 960 baytlık pilotun katbekat ötesine geçilmiştir).
- Optimizatör: AdamW ($LR = 8,0 \times 10^{-4}$, Gradyan Kırpma Normu = 1,0).

### Deneysel Eğitim Süreci:

| Hedef Aşama | İşlenen Bayt | Optimizatör Adımı | Geçen Süre | Eğitim Verimi | Son Adım Kaybı | Güncelleme Normu | Ortalama Adım Gecikmesi | Saklanan Kontrol Noktası |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **10 KB** | 9.984 B | 156 | 21,28 sn | 469,1 B/s | 3,3260 | 0,0591 | 138,1 ms | `Checkpoints/pfparallelstate_50m_phase13_10k/` |
| **50 KB** | 49.984 B | 781 | 84,74 sn | 472,0 B/s | 3,4423 | 0,0471 | 130,7 ms | `Checkpoints/pfparallelstate_50m_phase13_50k/` |
| **100 KB** | 99.968 B | 1.562 | 107,52 sn | 464,9 B/s | 3,4140 | 0,0395 | 141,1 ms | `Checkpoints/pfparallelstate_50m_phase13_100k/` |

**Değerlendirme**:
- `PFParallelState-50M`, Metal GPU üzerinde hiçbir bellek sızıntısı, çökme veya komut kuyruğu zaman aşımı yaşamaksızın 1.562 optimizasyon adımını başarıyla tamamlamıştır.
- Ortalama adım gecikmesi 130,7–141,1 ms (464,9–472,0 B/s) bandında sabit kalmıştır.
- Kayıp değeri başlangıçtaki $\approx 6,0$ seviyesinden 3,4140'a gerilemiş, gradyan güncelleme normunun 0,04 altına inmesi 6 katman boyunca stabil bir optimizasyon dinamiğini belgelemiştir.
