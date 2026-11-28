# Optimizatör Öğrenme Karşılaştırması: FP32 AdamW ve 8-Bit PFMetalOptimizerV2

## 1. Genel Bakış

Düşük bitli optimizasyonun Apple Silicon Metal GPU üzerinde öğrenme kapasitesinden veya yakınsama rotasından ödün verip vermediğini değerlendirmek amacıyla `PFUnifiedNeuralArchitectureV1` (874.425 parametre) üzerinde kontrollü bir karşılaştırma yürütülmüştür.

Her iki optimizatör de adım 0'da tam olarak aynı başlangıç parametreleriyle ($\theta_0^{\text{AdamW}} \equiv \theta_0^{\text{Metal}}$) başlatılmış ve doğrulanmış derlemden alınan özdeş veri dilimleri üzerinde eğitilmiştir.

---

## 2. Kıyaslama Sonuçları

| Metrik | FP32 AdamW (MLX Metal) | 8-Bit PFMetalOptimizerV2 | Fark / Kazanım |
|:---|:---:|:---:|:---:|
| **Başlangıç Eğitim Kaybı** | 5,5717 nats | 5,5717 nats | 0,0000 (Özdeş) |
| **Son Eğitim Kaybı (20 Adım)** | 5,1405 nats | **4,7787 nats** | -0,3618 nats (Metal daha hızlı) |
| **Doğrulama Kaybı (Ayrık)** | 5,1674 nats | **4,8661 nats** | -0,3013 nats (Metal daha düşük) |
| **Kalıcı Optimizatör Durum Belleği** | 6.831 KB (6,67 MB) | **1.921 KB (1,88 MB)** | **-%71,9 bellek tasarrufu** |
| **Tepe Süreç Belleği** | ~390 MB | **~330 MB** | -60 MB kazanç |
| **Sürekli Ön Eğitim İş Hacmi** | 690,6 B/s | **693,3 B/s** | +2,7 B/s (Metal GPU) |
| **Parametre Güncelleme Yönü Uyumu** | Referans | **Kosinüs Benzerliği: 0,5371** | Pozitif yönsel hizalanma |
| **Bağıl L2 Parametre Farkı** | Referans | 1,0820 | Kontrollü araştırma |

---

## 3. Mühendislik ve Matematiksel Çıkarımlar

1. **Adım Kırpma ve Kuantalama Gürültüsü Koruması:**
   - 8-bit blok kuantalamada, sıfıra yakın gradyanlarda $v$ tam olarak 0'a yuvarlanabilirken $m$ küçük bir kalıntı taşıyabilir. Bu değer $\epsilon = 10^{-8}$'e bölündüğünde devasa bir adıma yol açabilir.
   - Efektif epsilon tabanı $\max(\sqrt{\hat{v}} + \epsilon, 10^{-4})$ ve adım kırpma $\text{clip}(mHat/denom, -3,0, 3,0)$ uygulanarak Adam'ın $|m|/\sqrt{v} \le C$ teorik sınırı korunmuş ve sayısal patlama tamamen engellenmiştir.

2. **Bellek Verimliliği:**
   - 1 milyar parametre ölçeğinde, standart FP32 Adam sadece birinci ve ikinci moment durumları ($m$ ve $v$) için $8 \text{ GB}$ GPU belleği gerektirir.
   - `PFMetalOptimizerV2`, bu momentleri blok ölçekli Int8 olarak sıkıştırarak yalnızca $2,25 \text{ GB}$ bellek harcar (>%70 tasarruf). Bu da fiziksel 24 GiB Birleşik Bellek içinde 1 milyar parametreli ön eğitimi mümkün kılar.
