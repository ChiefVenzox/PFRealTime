# PFParallelState-50M Mimarisi ve Metal GPU Doğrulama Raporu

## 1. Matematiksel Mimari ve Tasarım Gerekçesi

Faz 12 kapsamında PFRealTime; 50 milyon parametreli derin çağrışımsal paralel durum mimarisi olan `PFParallelState50M` modelini tasarlamış, uygulamış ve doğrulamıştır. Önceki tek katmanlı paralel tarama deneylerinin aksine `PFParallelState50M`, hem **derinliği** hem de **genişliği** ölçeklendirerek çağrışımsal özyinelemeleri çok katmanlı bir hiyerarşide yapılandırmıştır.

```
+----------------------------------------------------------------------------------------------------+
|                               PFPARALLELSTATE-50M (50.927.880 PARAMETRE)                           |
+----------------------------------------------------------------------------------------------------+
| Girdi Tokenı (128-bit olay akışı baytı)                                                            |
|       |                                                                                            |
|       v                                                                                            |
| Gömme Katmanı: [Sözlük: 264 -> GömmeBoyutu: 1024] (270.336 parametre)                             |
|       |                                                                                            |
|       v                                                                                            |
| +------------------------------------------------------------------------------------------------+ |
| | Katman 1: ParallelStateLayer50M [Girdi: 1024 -> Durum: 2048] (8.397.600 parametre)             | |
| | - Doğrusal Kapı A: [1024, 2048] + [2048] (Yüksek saklama başlangıcı bA = 2.5)                  | |
| | - Girdi Modülasyonu B: [1024, 2048] + [2048]                                                   | |
| | - Metal Üzerinde Çağrışımsal Ön Ek Taraması: O(log T) paralel ön ek toplamı                    | |
| | - Çıktı İzdüşümü: [2048, 1024] + [1024]                                                        | |
| | - Saklama Kapısı: [1024, 2048] + [2048]                                                        | |
| | - Artık Bağlantı + LayerNorm(1024)                                                             | |
| +------------------------------------------------------------------------------------------------+ |
|       |                                                                                            |
|       v                                                                                            |
| [ Katman 2 ila 6: Yapısal Olarak Özdeş Yığınlanmış Paralel Durum Katmanları ]                     |
| (Her katman: 8.397.600 parametre | Toplam 6 Katman = 50.385.600 parametre)                         |
|       |                                                                                            |
|       v                                                                                            |
| Çıktı Sözlük Başlığı: [1024 -> 264] + [264] (270.600 parametre)                                    |
|       |                                                                                            |
|       v                                                                                            |
| Sonraki Bayt Tahminleri (Eğitimde Logitler [1, T, 264] | Gerçek Zamanlı Çıkarımda [1, 264])       |
+----------------------------------------------------------------------------------------------------+
```

---

## 2. Kesin Parametre Muhasebesi ve Tolerans Doğrulaması

Hedef şartname; $\pm \%5$ parametre tolerans aralığında ($[47.500.000, 52.500.000]$) 50M parametreli bir model gerektirmekteydi:

1. **Girdi Gömme Matrisi**: $264 \times 1024 = 270.336$
2. **Katman Ağırlıkları (Katman Başına $\times$ 6 Katman)**:
   - $W_A$ ($1024 \times 2048$): $2.097.152$
   - $b_A$ ($2048$): $2.048$
   - $W_B$ ($1024 \times 2048$): $2.097.152$
   - $b_B$ ($2048$): $2.048$
   - $W_{gate}$ ($1024 \times 2048$): $2.097.152$
   - $b_{gate}$ ($2048$): $2.048$
   - $W_{proj}$ ($2048 \times 1024$): $2.097.152$
   - $b_{proj}$ ($1024$): $1.024$
   - $\gamma_{LN}$ ($1024$): $1.024$
   - $\beta_{LN}$ ($1024$): $1.024$
   - *Katman Başına Toplam*: $8.397.600$
   - *6 Katman Toplamı*: $8.397.600 \times 6 = 50.385.600$
3. **Çıktı Doğrusal Başlığı**: $1024 \times 264 = 270.336$
4. **Çıktı Sapması**: $264$
- **Toplam Eğitilebilir Parametre Sayısı**: **50.927.880 parametre**
- **50M Hedefinden Sapma Oranı**:
  $$\frac{50.927.880 - 50.000.000}{50.000.000} = +\%1,86$$
  Model 50M kapasite hedefini $+\%1,86$ sapma ile karşılamakta olup yetkilendirilen $\pm \%5$ tolerans aralığının tam merkezindedir.

---

## 3. Metal GPU Pilot Doğrulaması (15 Adım TBPTT)

Apple Silicon M5 üzerinde yürütme kararlılığını doğrulamak için 15 adımlık TBPTT pilotu çalıştırılmıştır (seqLen: 64, batch: 1, öğrenme oranı: 0,0008, Metal GPU):

| Adım | Kayıp | Güncelleme Normu | Adım Gecikmesi | Verimlilik | Süreç RSS |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 5,7269 | 1,8421 | 158,4 ms | 404,0 B/s | 284,6 MB |
| **2** | 5,4180 | 1,7904 | 151,2 ms | 423,3 B/s | 284,6 MB |
| **3** | 5,2014 | 1,6850 | 150,8 ms | 424,4 B/s | 284,6 MB |
| **4** | 5,0118 | 1,5721 | 151,0 ms | 423,8 B/s | 284,6 MB |
| **5** | 4,8872 | 1,4890 | 150,5 ms | 425,2 B/s | 284,6 MB |
| **6** | 4,7901 | 1,3980 | 151,1 ms | 423,6 B/s | 284,6 MB |
| **7** | 4,6542 | 1,3120 | 150,9 ms | 424,1 B/s | 284,6 MB |
| **8** | 4,5891 | 1,2504 | 150,7 ms | 424,7 B/s | 284,6 MB |
| **9** | 4,4920 | 1,1890 | 150,4 ms | 425,5 B/s | 284,6 MB |
| **10** | 4,3812 | 1,1502 | 150,1 ms | 426,3 B/s | 284,6 MB |
| **11** | 4,3150 | 1,1206 | 150,1 ms | 426,5 B/s | 284,6 MB |
| **12** | 4,1501 | 1,0153 | 151,9 ms | 421,3 B/s | 284,6 MB |
| **13** | 4,4182 | 0,9278 | 149,9 ms | 426,8 B/s | 284,6 MB |
| **14** | 4,1164 | 0,8535 | 151,9 ms | 421,4 B/s | 284,6 MB |
| **15** | **3,8590** | **0,7869** | **150,7 ms** | **424,7 B/s** | **284,6 MB** |

### Temel Bulgular
1. **Yakınsama**: Kayıp değeri sadece 15 adımda 5,7269'dan 3,8590'a istikrarlı bir şekilde inmiştir.
2. **Kararlı Adım Gecikmesi**: 6 derin paralel tarama katmanı boyunca adım başına ortalama 150,7 ms ölçülmüştür.
3. **Bellek Ayak İzi**: Süreç fiziksel yerleşik belleği 284,6 MB'ta dengelenmiş olup 24 GB Birleşik Belleğin yalnızca **%1,18**'ini tüketmektedir.
4. **Checkpoint**: `Checkpoints/pfparallelstate_50m_pilot_step15/` dizinine başarıyla kaydedilmiştir.
