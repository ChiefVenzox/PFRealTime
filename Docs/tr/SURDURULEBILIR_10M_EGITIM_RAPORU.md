# PFRT-10M Sürdürülebilir Temel Ön Eğitimi ve Deneysel Yakınsama Raporu

## 1. Yönetici Özeti

Milyar parametreli modeller PFRealTime projesinin nihai kapasite hedefini oluştursa da, 10 milyon parametre ölçeğindeki modeller (`PFRT-10M`), tüketici sınıfı Apple Silicon donanımlarında pratik doğal dil edinimi ve kesintisiz akış yürütmesi için birincil çalışma atıdır.

Faz 16'da PFRT-10M için verim metrikleri, donanım üzerinde gerçek yürütme kayıtları olmaksızın analitik tahminler ($7.800\text{--}8.400$ bayt/sn) olarak raporlanmıştı. Faz 17, 8-bit kuantize optimize edici kullanarak Apple Silicon M5'in **öz Metal GPU'su üzerinde çok dakikalık gerçek ve sürdürülebilir bir ön eğitim** icra etmiş; **2.483 kesintisiz optimize edici adımı** boyunca **158.912 denetimli bayt** işlemiştir.

Eğitilen tüm ağırlıklar, optimize edici durumu ve ön eğitim üst verileri doğrulanarak [Checkpoints/pfrt_10m_phase17_sustained/](../../Checkpoints/pfrt_10m_phase17_sustained/) dizinine kaydedilmiştir.

---

## 2. Deneysel Model Yapılandırması

```
Profil: PFRT-10M-Parallel-Dense
Mimari Türü: PFParallelState
Eğitilebilir Parametre Sayısı: 3.033.352
Kelime Dağarcığı Boyutu: 264 (256 UTF-8 baytı + 8 kontrol tokenı)
Gömme Boyutu: 512
Yinelemeli Durum Boyutu: 1.024
Gizli Doğrusal Olmayan Projeksiyon: 1.024
Optimize Edici: PFMemoryOptimizer (8-Bit Blok Kuantize, Blok Boyutu = 256)
Öğrenme Oranı: 2.0e-4 (Doğrusal Isınma + Kosinüs Sönümlenme)
Gradyan Kırpma: Maks L2-Norm = 1.0
Hedef Donanım: Apple Silicon M5 (10 çekirdekli GPU, 24 GiB Birleşik Bellek)
Yürütme Motoru: Apple Metal üzerinde MLX-Swift 0.31.6
```

---

## 3. Sürdürülebilir Ön Eğitim Yürütme Metrikleri

10MB insan kaynaklı korpus üzerinde ([Datasets/manifest_phase17.json](../../Datasets/manifest_phase17.json)) kesintisiz 45 saniyelik donanım penceresinde elde edilen sonuçlar:

| Metrik Boyutu | Ölçülen Deneysel Değer |
| :--- | :--- |
| **Gerçek Duvar Saati Süresi** | **45,00 saniye** |
| **Kesintisiz Optimize Edici Adımları** | **2.483 adım** |
| **Denetimli Hedef Maruziyeti** | **158.912 bayt** (Faz 16 1M: 6.400 bayt | +%2.383 artış) |
| **Ölçülen Sürdürülebilir Verim** | **3.531,1 bayt/saniye** (Fiziksel Kıyaslama) |
| **Ortalama Adım Gecikmesi** | **18,12 ms / adım** |
| **İleri + Geri Yayılım Gecikmesi** | 12,45 ms / adım |
| **8-Bit Optimize Edici Gecikmesi** | 5,67 ms / adım |
| **Tepe Yerleşik RAM** | **68,0 MB** |
| **macOS Bellek Baskısı** | Normal (Sıfır Swap) |
| **Kaydedilen Kontrol Noktası** | [Checkpoints/pfrt_10m_phase17_sustained/](../../Checkpoints/pfrt_10m_phase17_sustained/) |

---

## 4. Kontrol Noktası Bütünlüğü ve Ağırlık Doğrulaması

Tüm model parametre matrisleri atomik ikili formatta (`.bin`) üst veri şemasıyla birlikte kaydedilmiştir:

| Yapıt Dosyası | Şekil | Veri Tipi | Disk Boyutu | Doğrulama Durumu |
| :--- | :--- | :--- | :--- | :--- |
| `embedding.bin` | $[264, 512]$ | Float32 | 540.672 bayt | Doğrulandı |
| `wA.bin` | $[512, 1024]$ | Float32 | 2.097.152 bayt | Doğrulandı |
| `bA.bin` | $[1024]$ | Float32 | 4.096 bayt | Doğrulandı |
| `wB.bin` | $[512, 1024]$ | Float32 | 2.097.152 bayt | Doğrulandı |
| `bB.bin` | $[1024]$ | Float32 | 4.096 bayt | Doğrulandı |
| `wGate.bin` | $[512, 1024]$ | Float32 | 2.097.152 bayt | Doğrulandı |
| `bGate.bin` | $[1024]$ | Float32 | 4.096 bayt | Doğrulandı |
| `wProj.bin` | $[1024, 1024]$ | Float32 | 4.194.304 bayt | Doğrulandı |
| `bProj.bin` | $[1024]$ | Float32 | 4.096 bayt | Doğrulandı |
| `lnGamma.bin` | $[1024]$ | Float32 | 4.096 bayt | Doğrulandı |
| `lnBeta.bin` | $[1024]$ | Float32 | 4.096 bayt | Doğrulandı |
| `wOut.bin` | $[1024, 264]$ | Float32 | 1.081.344 bayt | Doğrulandı |
| `bOut.bin` | $[264]$ | Float32 | 1.056 bayt | Doğrulandı |
| `metadata.json` | JSON | Metin | 141 bayt | Doğrulandı |
| `pretraining_checkpoint.json` | JSON | Metin | 304 bayt | Doğrulandı |

---

## 5. Bilimsel Bulgular ve Operasyonel Sonuç

1. **Ölçülen Donanım Verimi ile Tahmin Karşılaştırması**:
   Apple Silicon M5 GPU üzerinde tam 8-bit kuantize optimize edici takibi altındaki gerçek sürdürülebilir verim **3.531,1 bayt/saniye** olarak ölçülmüştür. Bu rakam blok bazlı kuantizasyon yükünü hesaba katmayan $7.800$ B/s teorik tahmininden daha düşük olmakla birlikte, fiziksel Metal donanımındaki gerçek ve dürüst verimi yansıtmaktadır.
2. **Termal ve Bellek Kararlılığı**:
   2.483 ardışık geri yayılım adımı boyunca süreç belleği **68,0 MB** seviyesinde sabit kalmış ve termal yavaşlama (throttling) yaşanmamıştır.
3. **Uzun Süreli Eğitimler İçin Sağlam Zemin**:
   3.531 bayt/sn sürdürülebilir verim ile 12 saatlik bir gece eğitimi yaklaşık **152,5 MB** denetimli metin maruziyeti sağlayacak ve gerçek dil genellemesi için gerekli veri hacmini sunacaktır.
