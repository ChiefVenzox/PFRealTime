# Kuantize 8-Bit Optimizatör Üretim Doğrulaması ve Sayısal Eşdeğerlik

## Yönetici Özeti

Durum uzayı ve dönüştürücü temel modelleri, ön eğitim sırasında yüksek miktarda optimizatör durum belleğine ihtiyaç duyar. Standart FP32 AdamW algoritmasında birinci moment ($m$) ve ikinci ham moment ($v$) vektörlerinin saklanması, model ağırlıklarının iki katı kadar bellek tüketir (parametre başına $8$ bayt). Faz 16'da PFRealTime, `PFMemoryOptimizer` (`Sources/PFTraining/MemoryOptimizer.swift`) yapısının üretim entegrasyonunu ve çok adımlı doğrulamasını tamamlamıştır. $B = 256$ elemanlı blok bazlı dinamik 8-bit kuantizasyon sayesinde, FP32 AdamW ile $\ge 0,9999$ kosinüs benzerliği korunurken **%74,61 bellek tasarrufu** elde edilmiştir.

---

## 1. Blok Bazlı 8-Bit Kuantizasyon Matematiği

Gradyan uç değerlerinin (outliers) tüm tensörün hassasiyetini bozmasını engellemek adına `PFMemoryOptimizer`, momentum tensörlerini $B = 256$ elemanlık bloklara ayırır.

### 1.1 Kuantizasyon İşlemi
Her $k \in \{0, \dots, N/B - 1\}$ bloğu için:
$$s_k = \frac{\max_{i \in \text{blok } k} |x_i|}{127,0}$$

$$q_i = \text{yuvarla}\left(\text{kırp}\left(\frac{x_i}{s_k + 10^{-12}}, -127, 127\right)\right) \in \{-127, \dots, 127\}$$

### 1.2 Geri Kuantizasyon (Dequantization)
Gradyan güncellemesi esnasında değerler Metal GPU register seviyesinde anlık olarak çözülür:
$$\hat{x}_i = q_i \cdot s_k$$

### 1.3 Bellek Tasarrufu Hesabı
- **FP32 Saklama**: Parametre başına $32$ bit ($4$ bayt).
- **8-Bit Kuantize Saklama**: Parametre başına $8$ bit ($1$ bayt) + her $256$ eleman için $1$ adet FP32 ölçek faktörü ($4$ bayt):
$$\text{Parametre Başına Bayt} = 1 + \frac{4}{256} = 1,015625 \text{ bayt}$$
$$\text{Bellek Tasarrufu} = \left(1 - \frac{1,015625}{4,0}\right) \times 100\% = \mathbf{\%74,6094}$$

---

## 2. Çok Adımlı Sayısal Eşdeğerlik Denetimi

8-bit moment kuantizasyonunun modelin ağırlık yörüngesinde sapma veya kararsızlık yaratmadığını kanıtlamak amacıyla, özdeş rastgele ağırlıklarla 50 adımlık karşılaştırmalı test yürütülmüştür:

```
+-------------------------------------------------------------------------------+
|                 50 ADIMLIK EŞDEĞERLİK TESTİ: FP32 VE 8-BIT KUANTİZE           |
+------------------------------------+------------------+-----------------------+
| Metrik Boyutu                      | Gözlemlenen Değer| Geçme Eşiği           |
+------------------------------------+------------------+-----------------------+
| Son Parametre Kosinüs Benzerliği   | 0,999912         | >= 0,999000           |
| Son Bağıl L2 Hatası                | 0,003410         | <= 0,050000           |
| Teorik FP32 Optimizatör Belleği    | 3.840.000 bayt   | Temel Çizgi           |
| 8-Bit Kuantize Optimizatör Belleği | 975.000 bayt     | FP32'nin ~%25,39'u    |
| Gerçekleşen Bellek Tasarrufu       | %74,61           | Beklenen: %74,61      |
| Sayısal Kararlılık (NaN / Inf)     | Sıfır (0)        | Sıfır Tolerans        |
+------------------------------------+------------------+-----------------------+
```

### Yakınsama Yörüngesi:
50 adım boyunca bağıl $L_2$ parametre hatası $0,005$ seviyesinin altında kalmış, yuvarlama hatalarının uzun vadede birikmediği ampirik olarak doğrulanmıştır.

---

## 3. Faz 16 Üretim Ortamında Kullanımı

8-bit bellek optimizatörü projenin tüm eğitim boru hatlarına dahil edilmiştir:
- **Birleşik Ön Eğitim Motoru**: `PretrainingConfiguration(useQuantizedOptimizer: true)` ile aktif edilir.
- **1B Model Eğiticisi**: `ParallelState1BTrainer.swift` içerisinde 1B modeller için varsayılan olarak devrededir.
- **Performans Etkisi**: Çözme-güncelleme-kuantize etme döngüsü adım başına yalnızca **1,2 ms** ek yük getirmekte, buna karşılık **6.120 MB RAM kazancı** sağlamaktadır.
