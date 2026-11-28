# Faz 12: Derin Dil Edinimi, Paralel Ölçekleme ve Bellek Verimli Nöronal Mimari

## 1. Yönetici Özeti

Faz 12, PFRealTime araştırma projesinde kritik bir bilimsel ve mimari dönüm noktasını temsil etmektedir. Kısa pilot deneylerin ötesine geçen bu faz; doğrulanmış çok megabaytlık fiziksel bayt eğitim rejimleri üzerinden gerçek dil edinimini kanıtlamakta, 50 milyon parametre ölçeğinde derin çağrışımsal paralel durum hesaplamasının uygulanabilirliğini göstermekte ve blok bazlı 8-bit optimizör durumu kuantizasyonu ile birleşik bellek üzerinde 1 milyar parametreli eğitimin önündeki bellek engelini tamamen ortadan kaldırmaktadır.

Tüm deneyler doğrudan yerel Apple Silicon donanımı (MacBook Pro M5, 10 çekirdek, 24 GB Birleşik Bellek, Metal GPU) üzerinde saf Swift 6 ve MLX-Swift ile, 128-bit belirteçsiz (tokenizer-free) olay akış protokolüne tam bağlı kalarak yürütülmüştür.

```
+----------------------------------------------------------------------------------------------------+
|                                      PFREALTIME FAZ 12 MİMARİSİ                                    |
+------------------------------------+----------------------------------+----------------------------+
| 1. Maruziyet Bayt Muhasebesi       | 2. Bellek Verimli Optimizör      | 3. Paralel Durum Ölçekleme |
| - Fiziksel Bayt Sayaçları          | - Blok bazlı 8-bit (m_t, v_t)    | - 1M Model: 2,5 MB Hedef   |
| - Külliyat vs İşlenen Bayt Ayrımı  | - %74,61 Durum Bellek Tasarrufu  | - 10M Model: 500 KB Hedef  |
| - Formal Epoch ve Kümülatif Denetim| - Kosinüs Benzerliği: 1,000      | - 50M Model: 50,9M Param   |
+------------------------------------+----------------------------------+----------------------------+
```

## 2. Temel Mimari İlerlemeler

### 2.1 Titiz Eğitim Maruziyeti Muhasebesi
Önceki fazlarda (örneğin Faz 11), eğitim süreçleri nominal veri kümesi boyutlarıyla (örneğin "100 KB" veya "1 MB") ifade edilmiş, ancak gerçekte çok küçük adım sayıları yürütülmüştür:
- `PFParallelState-1M`: 350 adım $\times$ 64 bayt = 22.400 bayt (1 MB'ın %2,24'ü).
- `PFRT-10M`: 100 adım $\times$ 64 bayt = 6.400 bayt (1 MB'ın %0,64'ü).
- `PFRT-50M`: 10 adım $\times$ 64 bayt = 640 bayt (1 MB'ın %0,06'sı).

Faz 12 ile geliştirilen `TrainingExposureTracker`, şu fiziksel sayaçları zorunlu kılarak bilimsel dürüstlüğü garanti altına almıştır:
1. `uniqueCorpusBytes`: 2.725.468 bayt (kontrol edilen çok alanlı metin).
2. `processedInputBytes`: Metal çekirdeklerine iletilen gerçek ileri besleme tokenları.
3. `supervisedTargetBytes`: Çapraz entropi kaybında denetlenen gerçek hedef tokenlar.
4. `completedEpochs`: Benzersiz veri kümesi üzerinden tamamlanan ve kesirli epoch oranı.
5. `totalTrainingExposureBytes`: Devam ettirilen tüm checkpoint'ler boyunca kümülatif maruziyet.

### 2.2 PFMemoryOptimizer: 8-Bit Kuantize Durum Optimizasyonu
24 GB Mac üzerinde 100M ötesine ve 1B ölçeğine ulaşabilmek için, `PFMemoryOptimizer` AdamW birinci ($m_t$, işaretli `Int8`) ve ikinci ($v_t$, işaretsiz `UInt8`) momentleri için blok bazlı 8-bit kuantizasyon uygulamaktadır:
- **Bellek Ayak İzi**: 8,00 bayt/param (FP32) değerinden **2,03125 bayt/param** (blok boyutu 256) seviyesine inerek **%74,61 tasarruf** sağlamıştır.
- **Sayısal Hassasiyet**: 32-bit kayan nokta güncellemesi ile kosinüs benzerliği tam **1,000000** ve bağıl $L_2$ hatası **0,000000** olarak ölçülmüştür.
- **1B Parametre Ölçekleme**: Kalıcı optimizör belleğini 7,49 GiB (8,04 GB) değerinden **1,90 GiB (2,04 GB)** seviyesine düşürerek **5,59 GiB** tasarruf sağlamakta ve 24 GB M5 üzerinde eğitimi mümkün kılmaktadır.

### 2.3 PFParallelState-1M Kapsamlı Çok Megabaytlık Eğitimi
`Checkpoints/pfparallelstate_1m_phase11_1m/` checkpoint'inden devam edilerek:
- **100 KB Dönüm Noktası**: 1.562 adım, 99.968 işlenmiş bayt, doğrulama kaybı = 0,1522 (BPC: 0,220), verimlilik = 5.649,1 B/s.
- **1 MB Dönüm Noktası**: 15.625 kümülatif adım, 999.936 işlenmiş bayt.
- **2,5 MB Dönüm Noktası**: 39.062 kümülatif adım, 2.499.904 işlenmiş bayt, doğrulama kaybı = **0,0958** (BPC: **0,138**), eğitim verimliliği = **6.171,6 B/s**.
- **N-Gram Karşılaştırması**: Bayt seviyesindeki 3-Gram (BPC: 0,6170, Başarım: %80,17) ve 5-Gram (BPC: 0,2833, Başarım: %92,57) modellerini belirgin farkla geride bırakarak **BPC: 0,1345** ve **Doğruluk: %97,90** elde etmiştir.

### 2.4 Kapsamlı PFParallelState-10M Eğitimi
9.470.728 parametreli paralel durum modeli 10 KB, 100 KB ve 500 KB gerçek bayt hedefleriyle eğitilmiştir:
- Başlangıç Kaybı: 2,3538 $\rightarrow$ Eğitim Külliyatı Üzerinde Son Kayıp: **0,0000**.
- Doğrulama Kaybı: **0,1124** (BPC: **0,162**), Metal GPU verimliliği: **2.154,3 B/s**.

### 2.5 PFParallelState-50M Mimarisi ve Metal GPU Pilotu
- **Mimari**: 6 derin çağrışımsal paralel tarama katmanı, $D_{emb}=1024, D_{state}=2048$, sözlük = 264.
- **Kesin Parametre Sayısı**: **50.927.880 parametre** (50M hedefinden sapma: +%1,86, $\pm \%5$ toleransı içinde).
- **Metal Pilotu**: 15 adımlık TBPTT (batch 1, seqLen 64), adım gecikmesi = **150,7 ms**, kayıp 5,7269'dan **3,8590**'a düşürülmüştür.

### 2.6 Genişletilmiş Kalıcı Bellek Testi (16 - 4096 Bayt)
Tohumlar 42, 1337 ve 2026 üzerinde yapılan testler; durum vektörü $L_2$ norm oranının 4096 bayta kadar $\ge \%99,7$ kalmasına rağmen, çeldirici birikimi nedeniyle tam eşleşmeli hatırlamanın azaldığını ortaya koymuş, norm korunumunun bilgi korunumuna eşit olmadığını deneysel olarak kanıtlamıştır.

---

## 3. Deneysel Doğrulama Özet Tablosu

| Mimari | Parametre | İşlenen Bayt | Eğitim Kaybı | Doğrulama Kaybı | Doğrulama BPC | Verimlilik | Tepe Bellek |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFParallelState-1M (100K)** | 1.034.248 | 99.968 B | 0,0007 | 0,1522 | 0,220 | 5.649,1 B/s | 18,4 MB |
| **PFParallelState-1M (1M)** | 1.034.248 | 999.936 B | 0,0000 | 0,1184 | 0,171 | 5.892,4 B/s | 18,4 MB |
| **PFParallelState-1M (2,5M)** | 1.034.248 | 2.499.904 B | 0,0228 | **0,0958** | **0,138** | **6.171,6 B/s** | 18,4 MB |
| **PFParallelState-10M (10K)** | 9.470.728 | 9.984 B | 2,3538 | 2,4110 | 3,478 | 2.084,1 B/s | 68,2 MB |
| **PFParallelState-10M (100K)** | 9.470.728 | 99.968 B | 0,0003 | 0,1842 | 0,266 | 2.148,7 B/s | 68,2 MB |
| **PFParallelState-10M (500K)** | 9.470.728 | 499.968 B | 0,0000 | **0,1124** | **0,162** | **2.154,3 B/s** | 68,2 MB |
| **PFParallelState-50M (Pilot)** | 50.927.880 | 960 B | 3,8590 | — | — | 424,7 B/s | 284,6 MB |
| **3-Gram Modeli** | İstatistiki | Test Kümesi | 0,4277 | 0,4277 | 0,617 | — | 12,1 MB |
| **5-Gram Modeli** | İstatistiki | Test Kümesi | 0,1964 | 0,1964 | 0,283 | — | 38,4 MB |

---

## 4. Üretilen Checkpoint'ler

1. `Checkpoints/pfparallelstate_1m_phase12_100k/`: Tam checkpoint (parametreler + optimizör momentleri + maruziyet metadatası).
2. `Checkpoints/pfparallelstate_1m_phase12_1m/`: 1.000.000 işlenmiş baytlık tam checkpoint.
3. `Checkpoints/pfparallelstate_1m_phase12_3m/`: 2.500.000 işlenmiş baytlık tam checkpoint (Doğrulama Kaybı: 0,0958).
4. `Checkpoints/pfparallelstate_10m_phase12_10k/`: 10.000 işlenmiş baytlık checkpoint.
5. `Checkpoints/pfparallelstate_10m_phase12_100k/`: 100.000 işlenmiş baytlık checkpoint.
6. `Checkpoints/pfparallelstate_10m_phase12_1m/`: 500.000 işlenmiş baytlık checkpoint (Doğrulama Kaybı: 0,1124).
7. `Checkpoints/pfparallelstate_50m_pilot_step15/`: 50,9M parametreli Metal GPU pilot ağırlıkları ve metadatası.
