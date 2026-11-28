# PFRealTime — Sürdürülebilir Çoklu-Model Eğitimi ve Dil Öğrenimi Raporu

## 1. Genel Bakış ve Bilimsel Motivasyon

Faz 11'de temel hedef, PFRealTime'ı kısa pilot deneylerin ötesine geçirerek doğal dil derlemleri üzerinde sürdürülebilir eğitime taşımaktı. İki farklı mimari paradigma değerlendirilmiştir:
1. **PFParallelState (1M Profili)**: Apple Silicon Metal GPU üzerinde $O(\log T)$ paralel önek taramasıyla çözülen ilişkisel doğrusal yineleme.
2. **PFRT-10M (10.3M Profili)**: Zaman gecikmeli entegrasyona sahip kapılı durum hücreleri kullanan çok katmanlı ardışık durumlu model.

Her iki model de doğal iki dilli derlemler (`Datasets/natural_corpus_1mb.txt` ve `Datasets/natural_corpus_100kb.txt`) üzerinde katı veri ayrımı izolasyonu altında (%80 eğitim, %10 doğrulama, %10 test) eğitilmiştir.

---

## 2. Kontrol Noktası Devam Protokolü (Yalnızca-Ağırlık Devamı)

Eğitimden önce her iki mimari de önceki Faz 10 kontrol noktalarından başlatıldı:
- **PFParallelState-1M**: `Checkpoints/pfparallelstate_1m_sustained/` üzerinden yüklendi (Adım 200, Önceki Kayıp: 2.1959).
- **PFRT-10M**: `Checkpoints/pfrt10m_pilot_step50/` üzerinden yüklendi (Adım 50, Önceki Kayıp: 2.9703).

### Resmi Bilimsel Kabul:
Kontrol noktası dizinlerinin incelenmesi sonucunda yalnızca sinir ağı parametre ikili dosyalarının (`.bin`) ve meta veri JSON'unun serileştirildiği doğrulanmıştır. Optimize edici momentumları ($m_t, v_t$) kaydedilmemiştir. Dolayısıyla, her iki eğitim süreci de yeni oturumun 0. adımında taze başlatılan AdamW durumlarıyla **yalnızca-ağırlık devamı** olarak yürütülmüştür.

---

## 3. Sürdürülebilir PFParallelState (1M) Eğitim Dinamikleri

- **Toplam Parametre Sayısı**: 1,034,248 parametre.
- **Optimize Edici**: AdamW ($\eta = 0.002, \beta_1 = 0.9, \beta_2 = 0.999, \lambda = 0.01$).
- **Dizi Uzunluğu**: Yığın başına 64 bayt.

### İki Aşamalı Kümülatif Bütçe:
- **Aşama 1 (100 KB Bütçe / 150 Adım)**:
  - Adım 1: Kayıp = 2.3983 (BPC: 3.460, Karmaşıklık: 11.00)
  - Adım 50: Kayıp = 2.4373 (BPC: 3.516, Karmaşıklık: 11.44)
  - Adım 100: Kayıp = 2.5336 (BPC: 3.655, Karmaşıklık: 12.60)
  - Adım 150: Kayıp = 2.1504 (BPC: 3.102, Karmaşıklık: 8.59)
  - Aşama 1 Çalışma Süresi: 1.59 saniye | Verim: **6,052.8 B/s**
- **Aşama 2 (1 MB Kümülatif Bütçe / 200 Ek Adım)**:
  - Adım 50 (küm. 200): Kayıp = 1.9191 (BPC: 2.769, Karmaşıklık: 6.82)
  - Adım 100 (küm. 250): Kayıp = 2.1230 (BPC: 3.063, Karmaşıklık: 8.36)
  - Adım 150 (küm. 300): Kayıp = 2.2317 (BPC: 3.220, Karmaşıklık: 9.32)
  - Adım 200 (küm. 350): Kayıp = 2.2603 (BPC: 3.261, Karmaşıklık: 9.59)
  - Toplam Oturum Süresi: 3.70 saniye | Kümülatif Verim: **6,046.2 B/s**

### Bağımsız Genelleştirme Metrikleri:
- **Son Eğitim Kaybı**: 2.2603 (Bayt BPC: 3.261)
- **Ayrık Doğrulama Kaybı**: 1.9510 (Bayt BPC: 2.815)
- **Kaydedilen Kontrol Noktası**: `Checkpoints/pfparallelstate_1m_phase11_1m/`

---

## 4. Sürdürülebilir PFRT-10M Eğitim Dinamikleri

- **Toplam Parametre Sayısı**: 10,321,640 parametre (8 katman, 560 gizli boyut, 384 gömme boyutu).
- **Optimize Edici**: AdamW ($\eta = 0.0008, \text{ağırlık azalımı} = 0.01$).
- **Dizi Uzunluğu**: TBPTT yığını başına 64 bayt.
- **Eğitim Bütçesi**: Doğal derlem üzerinde 100 sürdürülebilir adım.

### Adım İlerlemesi:
- Adım 1: Kayıp = 3.2101 (BPC: 4.631, Karmaşıklık: 24.78)
- Adım 25: Kayıp = 3.1500 (BPC: 4.545, Karmaşıklık: 23.34)
- Adım 50: Kayıp = 2.9705 (BPC: 4.286, Karmaşıklık: 19.50)
- Adım 75: Kayıp = 3.2148 (BPC: 4.638, Karmaşıklık: 24.90)
- Adım 100: Kayıp = 3.5247 (BPC: 5.085, Karmaşıklık: 33.94)

### Performans ve Bellek Metrikleri:
- **Toplam Eğitim Süresi**: 21.34 saniye
- **Verim**: **299.9 B/s**
- **Adım Gecikmesi**: **213.38 ms/adım**
- **Kaydedilen Kontrol Noktası**: `Checkpoints/pfrt10m_phase11_100k/`

---

## 5. Mimari Karşılaştırma: 10M Ölçeğinde Yinelemeli ve Paralel Tarama

10M ölçeğinde sıralı yinelemeli modellerin hesaplama tavanını ilişkisel paralel taramayla karşılaştırmak için `PFParallelState-10M` (9,470,728 parametre, 1024 gömme boyutu, 1792 durum boyutu) test edilmiştir:

| Metrik | PFRT-10M (Sıralı Yinelemeli) | PFParallelState-10M (İlişkisel Paralel Tarama) | Kazanç |
|---|---|---|---|
| **Parametreler** | 10,321,640 | 9,470,728 | Karşılaştırılabilir (~10M) |
| **Adım Gecikmesi** | 213.38 ms | 30.47 ms | **7.00 kat daha düşük gecikme** |
| **Verim** | 299.9 B/s | 2,100.7 B/s | **7.00 kat daha yüksek verim** |
| **Metal GPU Kullanımı** | Parçalı çekirdek gönderimleri | Paralel SIMD önek indirgemesi | Doygun GPU yürütmesi |

Bu ampirik kıyaslama, Apple Silicon Metal GPU'larında ilişkisel paralel önek taramasının 10M ölçeğinde ezici bir hesaplama üstünlüğü sunduğunu doğrulamaktadır.
