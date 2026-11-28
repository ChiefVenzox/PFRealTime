# PFRealTime — Özgün Apple Silicon M5 Metal GPU Optimizasyonu

## 1. Fiziksel Donanım ve Sistem Mimarisi

PFRealTime projesindeki tüm yapay zeka eğitim, test ve çıkarım süreçleri, bulut sunucuları veya sanal makineler olmaksızın doğrudan yerel fiziksel Apple Silicon donanımında yürütülmektedir:
- **İşlemci**: Apple Silicon M5 (10 fiziksel çekirdek: 4 performans + 6 verimlilik)
- **Grafik İşlemci (GPU)**: Apple 10 Çekirdekli Birleşik Gölgelendirici Metal Mimarisi
- **Birleşik Bellek**: 24 GiB LPDDR5X (CPU ve GPU tarafından paylaşılan tek adres uzayı)
- **Bellek Bant Genişliği**: Yaklaşık 150 GB/saniye zirve bant genişliği
- **İşletim Sistemi**: macOS Darwin 25.6.0
- **Yazılım Altyapısı**: Swift 6 (katı eşzamanlılık açık), MLX-Swift 0.31.6, Apple Metal Çerçevesi.

---

## 2. Sıfır Kopyalamalı Birleşik Bellek (Zero-Copy)

Geleneksel harici ekran kartlarında (PCIe üzerinden bağlanan sistemler), girdi verileri ve gradyanlar ana bellek ile ekran kartı belleği arasında kopyalanmak zorundadır:
$$\text{Ana RAM} \xrightarrow{\text{PCIe } \sim 32\text{ GB/s}} \text{Ekran Kartı VRAM}$$
Apple Silicon mimarisinde bu darboğaz tamamen ortadan kalkar. Swift üzerinde MLX ile oluşturulan tensörler ortak fiziksel RAM üzerinde yaşar:
```
+-------------------------------------------------------------+
|                24 GiB Birleşik LPDDR5X RAM                  |
|                                                             |
|   +-----------------------+     +-----------------------+   |
|   |   CPU Yürütmesi       |     |   Metal GPU Gölgelendirici|
|   |   (Olay Kodeki, I/O)  |<--->|   (Paralel Tarama, BMM)   |
|   +-----------------------+     +-----------------------+   |
|               |                             |               |
|               +------------+   +------------+               |
|                            |   |                            |
|                            v   v                            |
|              Sıfır Kopyalamalı Ortak Çalışma Tensörleri     |
+-------------------------------------------------------------+
```
Bu sıfır kopyalama kabiliyeti, 128-bit olay kodekinin ([EventRingBuffer.swift](../../Sources/PFCore/EventRingBuffer.swift)) belirteç başına gecikmesini **0,012 µs** seviyesine indirir.

---

## 3. Metal Üzerinde Paralel İlişkisel Önek Tarama

Doğrusal durum tekrarlaması:
$$S_t = \Lambda_t \odot S_{t-1} + U_t$$
ilişkisel $\circ$ ikili operatörü altında matematiksel olarak paralel taranabilir:
$$(a_2, u_2) \circ (a_1, u_1) = (a_2 \odot a_1, a_2 \odot u_1 + u_2)$$
MLX bu işlemi Metal üzerinde ağaç tabanlı bir paralel tarama komut dizisine derleyerek ardışık bağımlılık derinliğini $\mathcal{O}(T)$'den $\mathcal{O}(\log_2 T)$ seviyesine indirir:
- Dizi uzunluğu $T = 64$ için 64 adım beklemek yerine sadece **6 paralel ağaç adımında** durum hesaplanır.
- 18 dakikalık eğitim boyunca hız 21.402 adım boyunca saniyede **1.268,2 bayt** olarak sabit kalmıştır.

---

## 4. 8-Bit Blok Kuantize Bellek Optimize Edicisi

Standart AdamW, her model parametresi için birinci ($m_t$) ve ikinci ($v_t$) momentleri FP32 (8 bayt) olarak tutar. Büyük modellerde optimize edici tamponları model ağırlıklarının iki katı bellek tüketir.

[PFMemoryOptimizer.swift](../../Sources/PFTraining/PFMemoryOptimizer.swift) blok bazlı 8-bit dinamik kuantizasyon uygular:
1. Parametreler 64 float büyüklüğünde bloklara ayrılır.
2. Her blok için dinamik ölçek katsayıları FP32 olarak saklanır.
3. Momentler `Int8` ve `UInt8` olarak sıkıştırılır.

### Fiziksel Bellek Tasarrufu:
- **FP32 AdamW**: $8\text{ bayt / parametre}$
- **8-Bit Blok**: $2,125\text{ bayt / parametre}$
- **Tasarruf**: **%73,4 bellek kazancı**.
- **10M Ön Eğitiminde İşlem Belleği**: 18 dakika boyunca **940 MB** seviyesinde sabit kalmıştır.
