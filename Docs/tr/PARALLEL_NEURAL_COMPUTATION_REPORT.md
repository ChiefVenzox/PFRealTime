# PFRealTime — Paralel Sinirsel Hesaplama ve Metal GPU Optimizasyon Raporu

> **Languages / Diller:** [English](../en/PARALLEL_NEURAL_COMPUTATION_REPORT.md) | [Türkçe](PARALLEL_NEURAL_COMPUTATION_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Paralel Sinirsel Durum Hesaplaması — Öncelik 1)  
**Tarih:** 27 Kasım 2026  
**Durum:** Uygulandı, Metal GPU İçin Optimize Edildi ve Doğrulandı  

---

## 1. Yinelemeli Eğitim Darboğazı ve Paralel Tarama Çözümü

Klasik yinelemeli sinir ağları durum geçişlerini adım adım yürütür:

$$S_t = f(x_t, S_{t-1})$$

Bu durum $T$ uzunluğunda sıralı bir veri bağımlılığı yaratarak eğitim sırasında GPU paralel hesaplamasını engeller. Transformer mimarisi bu engeli karesel $O(T^2)$ bellek/hesaplama maliyeti ve sınırsız KV-önbelleği pahasına aşmıştır.

`PFParallelState`, durum geçişini doğrusal afin bir yineleme olarak formüle ederek bu açmazı çözer:

$$S_t = a_t \odot S_{t-1} + b_t$$

burada:
- $a_t = \sigma(W_a x_t + b_a) \in (0, 1)^{d_h}$ (eleman bazlı sönümleme kapısı)
- $b_t = W_b x_t + b_b \in \mathbb{R}^{d_h}$ (girdi aday projeksiyonu)

Aşağıdaki ikili operatör $\bullet$:

$$(a_2, b_2) \bullet (a_1, b_1) = (a_2 \odot a_1, a_2 \odot b_1 + b_2)$$

**kesin olarak birleşmeli (associative)** olduğundan:

$$((a_3, b_3) \bullet (a_2, b_2)) \bullet (a_1, b_1) = (a_3, b_3) \bullet ((a_2, b_2) \bullet (a_1, b_1))$$

$T$ uzunluğundaki tüm durum dizisi birleşmeli ön ek tarama ağacı üzerinde:

$$\mathcal{O}(\log T) \text{ zaman karmaşıklığında paralel olarak hesaplanabilir.}$$

---

## 2. Eğitim Motoru Entegrasyonu (`ParallelStateTrainer`)

Aşama 9'da, `ParallelStateTrainer` motoru yerel Apple Metal GPU hızlandırmasıyla `PFParallelState` üzerinde ileri ve geri otomatik türev alma işlemlerini tam olarak yürütmek üzere geliştirilmiştir.

### Eğitim Motoru Özellikleri
- **Kayıp Fonksiyonu:** Log-sum-exp stabilizasyonu ile 264 bayt sözlük üzerinden kategorik çapraz entropi.
- **Optimize Edici:** $\beta_1 = 0,9, \beta_2 = 0,999, \epsilon = 10^{-8}$ ve ağırlık sönümü $0,01$ olan ilk ilkelerden yazılmış `AdamWOptimizer`.
- **Zaman İçinde Kırpılmış Geri Yayılım (TBPTT):** Durum tensörleri blok sınırlarında ($T=64$) ayrılarak (`detached`) gradyan patlaması önlenmiştir.
- **Apple Metal Senkronizasyonu:** `eval` bariyerleri ile bellek birikimi engellenmiştir.

---

## 3. Fiziksel Apple Silicon M5 Başarımları ve Karşılaştırma

Fiziksel Apple Silicon M5 GPU üzerinde `natural_corpus_100kb.txt` külliyatında birebir 50 adımlık eğitim karşılaştırması yapılmıştır:

| Mimari | Model Parametreleri | İlk Kayıp | Son Kayıp | Toplam Süre (50 Adım) | Verim (Bayt/saniye) | GPU Hızlanması |
| :--- | :---:| :---:| :---:| :---:| :---:| :---:|
| **PFRT-1Scale (Yoğun Sıralı)** | 1.031.784 | 6,0847 | 2,8046 | 4,81 sn | 664,9 B/s | 1,00x (Referans) |
| **PFParallelState ($O(\log T)$ Tarama)** | **1.034.248** | **5,9059** | **2,8264** | **1,61 sn** | **1.985,5 B/s** | **2,99 Kat Daha Hızlı** |

### Linux Bulut Ortamına Göre Karşılaştırma
- **Linux VM CPU Sıralı:** ~24,4 Bayt/saniye
- **Apple Silicon M5 GPU PFParallelState:** **1.985,5 Bayt/saniye**
- **Net M5 Hızlanması:** **81,4 kat daha hızlı eğitim**

### PFParallelState Yakınsama İlerlemesi

| Adım | İşlenen Bayt | Çapraz Entropi Kaybı | Perpleksite | Öğrenme Oranı |
| :---:| :---:| :---:| :---:| :---:|
| **1** | 64 B | 5,9059 | 367,21 | 0,0030 |
| **10** | 640 B | 3,6281 | 37,64 | 0,0030 |
| **20** | 1.280 B | 3,4917 | 32,84 | 0,0030 |
| **30** | 1.920 B | 3,0478 | 21,07 | 0,0030 |
| **40** | 2.560 B | 3,1654 | 23,70 | 0,0030 |
| **50** | **3.200 B** | **2,8264** | **16,88** | **0,0030** |

Tüm parametre tensörleri ve kontrol noktası verileri `Checkpoints/pfparallelstate_1m_step50/` altında saklanmaktadır.
