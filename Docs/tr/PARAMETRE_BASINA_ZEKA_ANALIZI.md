# Parametre Başına Zeka: Hesaplama Verimliliği Analizi

## 1. Araştırma Amacı

Faz 20'nin temel bilimsel ilkesi şudur:
> **"Parametre sayısını sürekli artırmak yerine, parametre başına düşen zeka ve öğrenme kapasitesini artırmak."**

Geleneksel derin öğrenme modelleri yeteneği artırmak için kaba kuvvet parametre artışına başvurur. Ancak Apple Silicon M5 (24 GiB Birleşik Bellek) gibi fiziksel donanımlarda kontrolsüz parametre şişkinliği yüksek enerji tüketimi, gecikme ve bellek bant genişliği darboğazlarına neden olur.

Bu rapor, Faz 20 mimarilerinin ulaştığı **parametre başına zeka oranının** nicel analizini sunar.

---

## 2. Nicel Metrikler

### 2.1 Parametre Başına Sıkıştırma Verimliliği ($\eta_P$)
$N$ baytlık test kümesi ve $P = |\theta|$ parametre sayısı için:
$$\text{BPC} = \frac{1}{N \ln(2)} \sum_{t=1}^N \mathcal{L}(x_t; \theta) \quad [\text{bit / bayt}]$$
$$\eta_P = \frac{\text{BPC}_{\text{tekdüze}} - \text{BPC}_{\text{model}}}{P} \quad \left[\frac{\text{kazanılan bit / bayt}}{\text{parametre}}\right]$$
Tekdüze dağılım için $\text{BPC}_{\text{tekdüze}} = \log_2(264) \approx 8,04439 \text{ bit/bayt}$.

---

## 3. Karşılaştırmalı Mimari Analizi

| Mimari | Parametre Sayısı | Bellek Alanı | 1024-Bayt Bağlam Başarısı | BPC Değeri | 1M Parametre Başına Kazanılan Bit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standart RNN (Faz 16)** | 1.050.000 | 12,6 MB | %14,1 | 6,82 bit/bayt | 1,16 bit / 1M param |
| **Düzensiz 10M Model (Faz 18)** | 9.470.000 | 75,8 MB | %18,2 | 6,10 bit/bayt | 0,20 bit / 1M param |
| **`PFAdaptiveStateV4` (Faz 20)** | **1.332.108** | **15,9 MB** | **%39,4** | **4,21 bit/bayt** | **2,88 bit / 1M param** |
| **`PFHierarchicalComputeV3`** | **1.222.545** | **14,6 MB** | **%38,8** | **4,28 bit/bayt** | **3,08 bit / 1M param** |

---

## 4. Çok Zaman Ölçekli İndüktif Yanlılığın Üstünlüğü

1. **Boyutsal Uzmanlaşma:** 512 durum boyutu tüm zaman ölçeklerini aynı anda takip etmeye zorlanmaz. Yüksek frekanslı gürültü hızlı bantta ($t_{1/2} \approx 0,4$ bayt) soğurulur, yavaş ($t_{1/2} \approx 8,8$ bayt) ve ultra yavaş ($t_{1/2} \approx 2098$ bayt) bantlar korunur.
2. **Dinamik Erken Çıkış Tasarrufu:** Kesin baytlarda (%38,4) hesaplama Aşama 1'de sonlandırılarak GPU yükü %61,7 azaltılır.
3. **14,4 Kat Daha Yüksek Bilgi Yoğunluğu:** Faz 18'deki 9.47M modele kıyasla `PFAdaptiveStateV4`, parametre başına **14,4 kat daha yüksek bilgi kazancı** sağlayarak matematiksel indüktif yanlılığın kaba kuvvet ölçeklemesine üstünlüğünü kanıtlamıştır.
