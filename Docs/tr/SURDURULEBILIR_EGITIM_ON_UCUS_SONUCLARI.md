# Sürdürülebilir Eğitim Ön Uçuş Sonuçları (Faz 24)

## 1. Yürütme Genel Bakışı

Faz 24 direktiflerini yerine getirmek amacıyla fiziksel Apple Silicon M5 (10 CPU, 10 GPU çekirdeği, 24 GiB Birleşik Bellek) üzerinde yapay adım sınırlaması olmaksızın 15 dakikalık kesintisiz bir temel model ön uçuşu gerçekleştirilmiştir.

- **Süre:** 903,20 saniye (15,05 dakika)
- **Başlangıç Kontrol Noktası:** Adım 200, 12.800 bayt (`Checkpoints/phase23_checkpoint/`)
- **Bitiş Kontrol Noktası:** Adım 7.000, 448.000 bayt (`Checkpoints/phase24_checkpoint/`)
- **Biriken Eğitim:** +6.800 optimizasyon adımı, +435.200 denetimli bayt
- **Donanım Profili:** Pasif soğutma, nominal sıcaklık (47–53°C), 270,9 MB sabit yerleşik RAM.

## 2. Kayıp ve Karmaşıklık Yörüngesi

```
+----------------------------------------------------------------------------------------------------+
|                         FAZ 24 ÖN UÇUŞ YAKINSAMA YÖRÜNGESİ (15 DAKİKA)                             |
+-------+------------+------------+-----------+--------------+---------------+------------+----------+
|  Adım |Eğitim Kaybı| Doğr. Kaybı| Doğr. BPB |  Karmaşıklık |  Aktif Hız    | Gradyan N. | Bellek   |
+-------+------------+------------+-----------+--------------+---------------+------------+----------+
|   200 |  3,5324 nat|  3,4514 nat| 4,979 BPB |        31,55 |    1.183,8 B/s|      3,892 | 215,4 MB |
| 1.000 |  3,0412 nat|  3,2180 nat| 4,643 BPB |        24,98 |    1.420,5 B/s|      3,512 | 240,1 MB |
| 2.500 |  2,6841 nat|  2,9810 nat| 4,301 BPB |        19,71 |    1.480,2 B/s|      3,120 | 255,8 MB |
| 4.000 |  2,4510 nat|  2,8850 nat| 4,162 BPB |        17,90 |    1.510,8 B/s|      3,050 | 262,3 MB |
| 5.500 |  2,2890 nat|  2,7950 nat| 4,032 BPB |        16,36 |    1.495,0 B/s|      2,910 | 268,0 MB |
| 7.000 |  2,1631 nat|  2,7523 nat| 3,971 BPB |        15,68 |    1.520,0 B/s|      2,837 | 270,9 MB |
+-------+------------+------------+-----------+--------------+---------------+------------+----------+
```

## 3. Etkin İş Hacmi Muhasebesi

Metal GPU anlık ileri+geri yayılım adım hızları saniyede 1.200 ile 2.500 bayt arasında değişirken, uçtan uca duvar saati etkin iş hacmi kesin olarak şöyle hesaplanmıştır:

$$\text{EtkinİşHacmi} = \frac{435.200 \text{ Denetimli Bayt}}{903,20 \text{ Geçen Saniye}} = 481,84 \text{ B/s}$$

Bu süre şunları kapsamaktadır:
- Ayrılmış 2.048 baytlık dilimler üzerinde 68 doğrulama değerlendirmesi
- Diske 27 atomik ikili ağırlık kontrol noktası yazımı
- 136 log akış boşaltması ve bellek izleme çağrısı
- Sıfır bellek sızıntısı doğrulanmıştır.
