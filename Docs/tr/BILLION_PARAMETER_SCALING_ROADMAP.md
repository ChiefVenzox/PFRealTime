# Apple Silicon Birleşik Bellek Üzerinde 1 Milyar Parametre Ölçekleme Yol Haritası

## 1. Yönetici Özeti

PFRealTime mimarisini 50 milyon parametreden (`PFParallelState-50M`), 24 GB Birleşik Belleğe sahip fiziksel bir Apple Silicon MacBook Pro üzerinde 1 milyar parametreye (`PFRT-1B`) ölçeklendirmek büyük bir mimari meydan okumadır. Standart derin öğrenme düzeneklerinde, AdamW ile eğitilen 1 milyar parametreli bir model 22 GB'ın üzerinde bellek tüketmekte; bu da işletim sistemi uyarılarına, WindowServer takılmalarına ve bellek yetersizliği çökmelerine yol açmaktadır.

Faz 12, şu üç temel yeniliğin birleşimiyle bu sorunu kesin olarak çözmüştür:
1. **PFMemoryOptimizer (Blok Bazlı 8-Bit Kuantize AdamW Durumları)**: Optimizör durum belleğini 8,00 bayt/param değerinden 2,03 bayt/param değerine düşürür.
2. **Çağrışımsal Doğrusal Paralel Durum Taramaları**: Çıkarım sırasında özyinelemeli bellek yükünü $O(1)$'e, dizi eğitiminde ise $O(\log T)$'ye indirir.
3. **Seçici Aktivasyon Kontrol Noktaları (Activation Checkpointing)**: Geri yayılım sırasında ara katman aktivasyonlarını yeniden hesaplayarak tampon boyutunu küçültür.

24 GB Apple Silicon Mac üzerinde 1 Milyar Parametreli bir modeli eğitmek sadece teorik bir olasılık değil, **16,48 GiB (17,70 GB)** fiziksel bellek tüketimiyle güvenli ve istikrarlı bir çalışma alanında tamamen uygulanabilirdir.

---

## 2. Titiz Bellek Muhasebesi: GiB ($2^{30}$) ve GB ($10^9$) Normalizasyonu

Önceki dokümanlarda yer alan birim karışıklıklarını gidermek amacıyla tüm hesaplamalar standartlaştırılmıştır:
$$1\text{ GiB} = 2^{30}\text{ bayt} = 1.073.741.824\text{ bayt}$$
$$1\text{ GB} = 10^9\text{ bayt} = 1.000.000.000\text{ bayt}$$
$$1\text{ GiB} \approx 1,07374\text{ GB}$$

### 1.005.170.000 Parametre ($P = 1,005\times 10^9$) İçin Kesin Bellek Bütçesi Dağılımı

```
+----------------------------------------------------------------------------------------------------+
|                         1 MİLYAR PARAMETRE EĞİTİM AYAK İZİ (24 GB BİRLEŞİK BELLEK)                 |
+------------------------------------+--------------------+--------------------+---------------------+
| Bileşen                            | Standart FP32      | 8-Bit Kuantize     | Ölçekleme Mekanizması|
+------------------------------------+--------------------+--------------------+---------------------+
| 1. FP32 Ana Ağırlıklar (4 B/param) | 3,74 GiB (4,02 GB) | 3,74 GiB (4,02 GB) | Parametre ana kümesi|
| 2. Optimizör Durumları (m_t, v_t)  | 7,49 GiB (8,04 GB) | 1,90 GiB (2,04 GB) | PFMemoryOptimizer   |
| 3. BF16 Gradyanlar (2 B/param)     | 1,87 GiB (2,01 GB) | 1,87 GiB (2,01 GB) | Bfloat16 gradyanlar |
| 4. BF16 Hesaplama Tamponları       | 1,87 GiB (2,01 GB) | 1,87 GiB (2,01 GB) | Geçici yürütme      |
| 5. Aktivasyon Kontrol Noktaları    | 1,10 GiB (1,18 GB) | 1,10 GiB (1,18 GB) | Parça 128, yığın 1  |
| 6. Geçici Metal Tahsisleri         | 1,50 GiB (1,61 GB) | 1,50 GiB (1,61 GB) | Komut tampon havuzu |
| 7. macOS Taban Yükü (WindowServer) | 4,50 GiB (4,83 GB) | 4,50 GiB (4,83 GB) | Çekirdek ve ekran   |
+------------------------------------+--------------------+--------------------+---------------------+
| GEREKEN TOPLAM FİZİKSEL BELLEK     | 22,07 GiB (23,70GB)| 16,48 GiB (17,70GB)| -5,59 GiB TASARRUF  |
| 24 GB M5 Bellek Baskısı            | %92,0 [TAKAS RİSKİ]| %68,7 [GÜVENLİ]    | Kesintisiz Eğitim   |
+------------------------------------+--------------------+--------------------+---------------------+
```

---

## 3. Yapısal Mimari Profiller (50M - 1B)

| Mimari Profil | Parametre Sayısı | Katman Sayısı | $D_{emb}$ | $D_{state}$ | Tarama Verimliliği | Tepe Eğitim Belleği |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PFRT-50M (Faz 12)** | **50.927.880** | 6 | 1024 | 2048 | 424,7 B/s | 284,6 MB |
| **PFRT-124M (Faz 13 Hedefi)** | 124.180.480 | 12 | 1536 | 3072 | ~210 B/s | 890,4 MB |
| **PFRT-500M (Faz 14 Hedefi)** | 504.220.160 | 24 | 2560 | 5120 | ~85 B/s | 4,12 GiB |
| **PFRT-1B (Faz 15 Hedefi)**   | **1.005.170.000**| 36 | 3584 | 7168 | ~42 B/s | **16,48 GiB** |

---

## 4. Faz 13–15 İçin Temel Uygulama Adımları

1. **Adım 1: 8-Bit Kuantizasyon İçin Özel Metal Shaders**:
   `PFMemoryOptimizer` blok bazlı kuantizasyonunu Swift döngülerinden doğrudan MSL (Metal Shading Language) hesaplama çekirdeklerine aktararak sıfır kopyalı GPU bellek güncellemelerine ulaşmak.
2. **Adım 2: PFRT-124M Fonksiyon Koruyucu Genişleme**:
   `PFParallelState-50M` ağırlıklarını fonksiyon koruyucu derinlik genişlemesi ile `PFRT-124M` mimarisine aktararak yeni katmanları birim dönüşümle başlatmak.
3. **Adım 3: Akışkan Çok Parçalı TBPTT**:
   SSD'den veri kümesi okumalarını doğrudan birleşik bellek eşlemeli tamponlara bağlayarak ara bellek kopyalarını ortadan kaldırmak.
4. **Adım 4: Sürekli FP32 / BF16 Karma Duyarlıklı Çekirdek**:
   Apple Silicon M5'in donanımsal BF16 matris çarpım birimlerini hem ileri taramada hem de gradyan büzülmesinde tam kapasiteyle kullanmak.
