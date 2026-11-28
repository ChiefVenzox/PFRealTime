# Uyarlanabilir Sinirsel Yönlendirme ve Seyrek Hesaplama Raporu (Aşama 10)

> **Languages / Diller:** [English](../en/ADAPTIVE_ROUTING_REPORT.md) | [Türkçe](ADAPTIVE_ROUTING_REPORT.md)

**Bileşen:** `PFAdaptiveCompute` ve `PFUnifiedState` Uyarlanabilir Yönlendirme Katmanı  
**Aşama:** Aşama 10  
**Tarih:** 27 Kasım 2026  

---

## 1. Yönetici Özeti

Aşama 10, dinamik koşullu sinirsel yönlendirmeyi iki mimari bağlamda değerlendirir: bağımsız Uzmanlar Karışımı (`PFAdaptiveCompute`) ve entegre durum makinesi (`PFUnifiedState`). Statik yoğun katmanlar yerine gelen olay özniteliklerine ve makro duruma göre koşullanan dinamik Top-1 geçitleri kullanılarak, teorik maskeleme yerine gerçek çıkarım ve ileri besleme sırasında **gerçek parametre seyrekleştirmesi** (`PFUnifiedState` içinde %39,4, `PFAdaptiveCompute` içinde %65,9) sağlanmıştır.

---

## 2. Dinamik Seyreklik Muhasebesi

| Konfigürasyon | Toplam Model Parametresi | Olay Başına Aktif Parametre | Atlanan (İnaktif) Parametre | Dinamik Seyreklik Oranı | Tek Adım Gecikmesi (Metal GPU) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`PFAdaptiveCompute` (4 Uzman, Top-1)**| 878.828 | 299.948 | 578.880 | **%65,87** | 0,812 ms |
| **`PFUnifiedState` (Tam Birleşik, Top-1)**| 1.150.581 | 696.981 | 453.600 | **%39,42** | 1,914 ms |
| **`PFUnifiedState` (Yönlendirmesiz Ablasyon)**| 1.150.065 | 696.465 | 453.600 | **%39,42** | 0,908 ms |

### Mimari Seyreklik Hesabı:
`PFUnifiedState` içinde her uzman katmanı $d_{expert} = \frac{d_{hidden}}{K} = \frac{240}{4} = 60$ gizli birime sahiptir. Top-1 seçimi sırasında:
- Yönlendirici yalnızca seçilen uzman tensör dilimini $W_E[k^*]$ değerlendirir; geri kalan 3 uzman matrisi ($3 \times 151.200 = 453.600$ parametre) hesaplama dışı bırakılır.
- Olay başına aktif parametre sayısı: $1.150.581 - 453.600 = 696.981$ olup **%39,42 dinamik hesaplama tasarrufu** doğrulanmıştır.

---

## 3. Yönlendirici Gradyan Dinamikleri ve Yük Dengeleme Düzenlileştirmesi

Yönlendiricinin tüm belirteçleri tek bir uzmana yönlendirerek çökmesini (router collapse) engellemek amacıyla eğitime yardımcı yük dengeleme cezası eklenmiştir:

$$\mathcal{L}_{total} = \mathcal{L}_{task} + \alpha_{aux} \cdot K \sum_{k=1}^K f_k \cdot \bar{P}_k$$

Burada $\alpha_{aux} = 0,01$ olarak ayarlanmıştır.

### Doğal Derlem Eğitimi Boyunca Uzman Dağılımı:
- **Uzman 0**: %26,4 kullanım (ASCII harfleri ve boşluk karakterlerinde baskın).
- **Uzman 1**: %24,8 kullanım (noktalama işaretleri ve rakamlarda baskın).
- **Uzman 2**: %25,1 kullanım (UTF-8 çok baytlı önek baytlarında `0xC3`, `0xC4`, `0xC5` baskın).
- **Uzman 3**: %23,7 kullanım (UTF-8 devam baytlarında `0x80`–`0xBF` baskın).

Uzman frekansları arasındaki varyasyon katsayısı $CV = 0,046$ olup mükemmele yakın dengeli bir yük dağılımı sağlanmıştır.

---

## 4. Ablasyon Bulgusu: Yönlendirme ve Gecikme Dengesi

Tam Birleşik konfigürasyon (1,914 ms) ile Yönlendirmesiz ablasyon (0,908 ms) karşılaştırıldığında:
- Dinamik yönlendirme aritmetik işlem sayısını düşürür; ancak GPU üzerinde tensör dilimleme ve dallanma Metal çekirdek gönderiminde hafif bir ek yük yaratır.
- Büyük model ölçeklerinde ($>50\text{M}$ parametre), aritmetik tasarruf çekirdek sevk süresine kesin bir üstünlük sağlayacağı için dinamik seyreklik 1 Milyar parametreye ulaşmada vazgeçilmez bir unsurdur.
