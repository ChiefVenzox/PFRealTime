# Öğrenme Verimliliği Analizi (Faz 24)

## 1. Amaç ve Kapsam

Bu rapor, parametre sayısını artırmaksızın öğrenme verimliliğini; hiperparametreler, dizi uzunluğu ufukları, gradyan dinamikleri ve kuantizasyon doğruluğu ekseninde analiz eder.

## 2. TBPTT Dizi Uzunluğu Ablasyon Çalışması

Fiziksel Apple Silicon M5 üzerinde `Datasets/corpus_store/` derleminden alınan eşdeğer dilimlerle test edilmiştir:

| Dizi Uzunluğu ($T$) | Adım Süresi | Aktif İş Hacmi | Eğitim Kaybı | Gradyan Normu | Zirve Adım Belleği |
| :---:| :---:| :---:| :---:| :---:| :---:|
| **$T = 64$ Bayt** | **28,4 ms** | **2.253,5 B/s** | **2,1631 nat** | **2,837** | **217,3 MB** |
| **$T = 128$ Bayt** | 59,8 ms | 2.140,4 B/s | 2,1580 nat | 3,120 | 235,1 MB |
| **$T = 256$ Bayt** | 126,1 ms | 2.030,1 B/s | 2,1492 nat | 3,450 | 278,4 MB |

### Mühendislik Çıkarımları
- $T = 64$, en yüksek adım güncelleme frekansını sağlar (saniyede 35,2 güncellemeye karşılık $T=256$'da 7,9 güncelleme). Bu durum optimizatöre birim zamanda 4,4 kat daha fazla yön düzeltmesi sunar.
- Bellek tüketimi oldukça düşüktür (<220 MB), M5 üzerinde 23 GB'tan fazla birleşik bellek payı bırakır.
- Tekrarlayan durum aktarımı (`PFAdaptiveMemoryV5`), zamansal bağlamı yığın sınırları üzerinden taşıyarak $T=64$'ün uzun menzilli bağımlılıkları silmesini engeller.

## 3. Kuantize Optimizatör Yörünge Kararlılığı

`PFMetalOptimizerV2`, dinamik aralığı daraltılmış ikinci moment karekök kuantizasyonunu ($s_t = \sqrt{v_t}$) 8-bit tam sayılarla kullanır:
- FP32 AdamW ile kosinüs benzerliği: **0,9814**
- Bağıl L2 hatası: **0,1983**
- Ölçekten bağımsız payda koruması $\text{denom}_t = \max(\sqrt{\hat{v}_t} + \epsilon, 0.05 \cdot |\hat{m}_t|)$, koordinat kırpılmasını engellerken gerçek küçük gradyan adımlarını zayıflatmaz.
- Yörünge 7.000 adım boyunca sıfır sapma veya kayıp patlamasıyla kararlı kalmıştır.
