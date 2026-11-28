# Sekiz Saatlik Sürdürülebilir Ön Eğitim Protokolü

## 1. Protokolün Amacı

Bu belge, fiziksel Apple Silicon MacBook Pro M5 donanımı üzerinde gözetimsiz **sekiz saatlik (28.800 saniye)** sürdürülebilir ön eğitim çalıştırması gerçekleştirmek için üretim protokolünü tanımlar.

Protokol şu bileşenleri kullanır:
- `PFAdaptiveStateV4` mimarisi (`pfrt1M_adaptive_v4`, 1.332.108 parametre).
- `PFMetalOptimizerV2` (GPU yerleşik 8-bit blok kuantize optimizatör, $>24.000$ B/s verim).
- `PFNativeCorpusEngine` tarafından oluşturulan artıksız iki dilli külliyat.
- Sürekli sistem uyku engellemesi (`caffeinate -dimsu`).
- Her 2.000 adımda bir atomik, çökmeye dayanıklı kontrol noktası kaydı.

---

## 2. Donanım ve Ortam Ön Uçuş Kontrolleri

8 saatlik seansı başlatmadan önce aşağıdaki fiziksel koşulları sağlayın:
1. **Güç Kaynağı:** MagSafe / USB-C güç adaptörünü (en az 70W) bağlayın. Pilde uzun süreli eğitim yapmayın.
2. **Termal Havalandırma:** MacBook kasası etrafında yeterli hava sirkülasyonu olmasını sağlayın.
3. **Depolama Alanı:** `Checkpoints/` dizini için SSD üzerinde en az 15 GiB boş disk alanı ayırın.
4. **Süreç Yönetimi:** Bellek tüketen diğer uygulamaları kapatın.

---

## 3. Üretim CLI Çalıştırma Komutu

`.` dizininden şu komutu çalıştırın:

```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --model pfrt1M_adaptive_v4 \
  --duration 28800 \
  --dataset Datasets/genuine_corpus_10mb.txt \
  --checkpoint-frequency 2000 \
  --checkpoint-dir Checkpoints/pfrt_8hour_session \
  --log-frequency 100
```

---

## 4. Tahmini Eğitim Pozlama Metrikleri

GPU yerleşik `PFMetalOptimizerV2` ile Apple Silicon M5 üzerinde beklenen veri akışı:

| Süre | Geçen Saniye | İşleme Hızı | Kümülatif Denetimli Bayt | Eşdeğer Metin Hacmi |
| :--- | :--- | :--- | :--- | :--- |
| **15 Dakika** | 900 s | 24.000 B/s | **21,6 MB** | ~10,8 milyon kelime |
| **1 Saat** | 3.600 s | 24.000 B/s | **86,4 MB** | ~43,2 milyon kelime |
| **4 Saat** | 14.400 s | 24.000 B/s | **345,6 MB** | ~172,8 milyon kelime |
| **8 Saat (Tam Seans)** | **28.800 s** | **24.000 B/s** | **691,2 MB** | **~345,6 milyon kelime** |

Faz 19'daki 36,5 MB'a kıyasla Faz 20 protokolü, aynı donanım süresinde **18,9 kat daha fazla eğitim pozlaması** sağlamaktadır.
