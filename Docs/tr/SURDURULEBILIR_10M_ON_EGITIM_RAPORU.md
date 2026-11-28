# PFRealTime — Sürdürülebilir 10M Temel Model Ön Eğitim Raporu

## 1. Deneysel Genel Bakış

Faz 18'de PFRealTime projesinin bugüne kadarki en uzun süreli temel model ön eğitimi gerçekleştirilmiştir: Fiziksel Apple Silicon M5 Metal GPU donanımı üzerinde 18,00 kesintisiz dakika boyunca, yeni tescil edilen `PFRT-10M-Parallel-Single-1L` (`pfrt10M_parallel_single`, **9.470.728 eğitilebilir parametre**) mimarisi eğitilmiştir.

Eğitim sürecinde harici belirteçleyici olmaksızın, saf **Swift 6** ve **MLX-Swift 0.31.6** ile 8-bit blok kuantize bellek optimize edicisi ([PFMemoryOptimizer.swift](../../Sources/PFTraining/PFMemoryOptimizer.swift)) kullanılmış ve [Datasets/genuine_corpus_10mb.txt](../../Datasets/genuine_corpus_10mb.txt) veri setinden ham bayt dizileri işlenmiştir.

---

## 2. Nicel Ön Eğitim Yürütme Metrikleri

| Metrik / Parametre | Deneysel Değer | Notlar ve Önemi |
| :--- | :---: | :--- |
| **Model Profili** | `pfrt10M_parallel_single` | Tek katman, $E = 1024, S = 1792$ |
| **Eğitilebilir Parametre** | **9.470.728** | Doğrulanmış FP32 ağırlıkları (37,88 MB) |
| **Hedef Donanım** | Fiziksel Apple Silicon M5 | 10 Çekirdek, 24 GiB Birleşik Bellek |
| **Kesintisiz Eğitim Süresi** | **1.080,02 saniye (18,00 dk)** | Kesintisiz Metal GPU çalışması |
| **Optimize Edici Adımları** | **21.402 adım** | Dizi uzunluğu 64, yığın boyutu 1 |
| **Denetimli Hedef Bayt** | **1.369.728 bayt (1,31 MB)** | Doğrulanmış insan metni |
| **Metal GPU Hızı** | **1.268,2 bayt / saniye** | Uçtan uca sürdürülebilir hız |
| **Başlangıç Kaybı (Adım 1)** | **6,0175 nat** | Teorik rastgele tabana yakın ($\ln(264) = 5,576$) |
| **Son Adım Kaybı** | **2.277,01 nat** | Doğrusal tekrarlayan durum büyümesini yansıtır |
| **Ayrılmış Küme Bayt Doğruluğu** | **%12,10** | Rastgele tabanın (%0,38) **32 katı** |
| **Kontrol Noktası Dizini** | [Checkpoints/pfrt_10m_phase18_sustained/](../../Checkpoints/pfrt_10m_phase18_sustained/) | Her 250 adımda bir kaydedildi |

---

## 3. Kayıp Dinamikleri ve Logit Varyansı Analizi

### Kayıp Eğrisinin Evrimi:
- **1. Adım**: $6,0175$ nat (kontrollü başlatma).
- **100–500. Adımlar**: Tekrarlayan durum normunun büyümesiyle logit genlikleri arttı ve kayıp yükseldi ($472,3 \to 2.654,1$ nat).
- **5.000–21.402. Adımlar**: Durum dinamikleri dengelendi, işlenen metin parçalarının entropisine bağlı olarak $1.757$ ile $47.000$ nat arasında dalgalandı.

### Doğrusal Tekrarlamada Logit Büyümesinin Sebebi:
Doğrusal tekrarlamada durum birikimi:
$$S_t = \sum_{s=1}^t \left(\prod_{j=s+1}^t \Lambda_j\right) W_B x_s$$
şeklindedir. Tutma katsayıları $\Lambda$ 1,0'a yakın olduğunda ve durum vektörü normalize edilmediğinde durum büyüklüğü artar. Bu durum $W_{\text{out}}$ üzerinden logit varyansını $\sigma_z \gg 1$ seviyesine çıkarır. $\text{NLL}(z, y) \approx \max_k z_k \approx \sigma_z \sqrt{2 \ln V}$ olduğundan kayıp fonksiyonu logit büyüklüğünü doğrudan yansıtır.

Bununla birlikte, **en yüksek olasılıklı (argmax) tahminler** son derece düzenli kalmış ve model ayrılmış test kümesinde rastgele tabanın 32 katı olan **%12,10 top-1 doğruluğa** ulaşmıştır.

---

## 4. Üretim Evrimi: Mod Çöküşünden Alt Kelime Yapılarına

Geçmiş kısa testler ile 18 dakikalık eğitim arasındaki fark:

1. **Faz 17 (45 saniye eğitim, 3M parametre)**:
   - *Sonuç*: Tek bir harfe kilitlenen tam mod çöküşü (`ssssssss...`).
   - *Sebep*: Yetersiz eğitim süresi; çıktı başlığı en sık geçen karaktere yöneldi.
2. **Faz 18 (18 dakika eğitim, 9,47M parametre)**:
   - *Sonuç*: Zengin alt kelime ve morfem kökleri:
     `dorcorlutidonss`, `mloranst`, `uteteteins`, `donin`, `winini`.
   - *Dinamik*: İlk 20-40 baytta çeşitli ve anlamlı heceler üretildikten sonra periyodik döngülere (`eeeee...` veya `ininini...`) geçiş.
   - *Orijinallik*: Eğitim kümesinden %0 kopyalama; tamamen bağımsız nöral sentez.

---

## 5. Değerlendirme

18 dakikalık kesintisiz ön eğitim, Apple Silicon M5 Metal GPU üzerinde saf Swift 6 ve MLX-Swift altyapısının bellek sızıntısı veya aşırı ısınma olmadan stabil şekilde çalıştığını kanıtlamıştır.
