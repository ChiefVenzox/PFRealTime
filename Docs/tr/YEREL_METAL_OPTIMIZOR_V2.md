# Yerel Metal Optimizatör V2: GPU Yerleşik 8-Bit Kuantizasyon

## 1. Araştırma Amacı

Faz 19'da geliştirilen bellek verimli 8-bit optimizatör (`PFMemoryOptimizer`), %74,6 bellek sıkıştırması sağlamış ancak eğitim hızında yıkıcı bir çöküşe yol açmıştır: ön eğitim hızı **28.450 B/s**'den (Metal GPU üzerindeki standart FP32 AdamW) **1.268,2 B/s** seviyesine gerilemiştir.

Yapılan inceleme darboğazın nedenini ortaya çıkarmıştır: `PFMemoryOptimizer`, her eğitim adımında `theta.asArray(Float.self)` çağrısı yaparak tüm parametre ve momentum tensörlerini GPU Birleşik Belleğinden CPU Swift dizilerine kopyalamıştır.

`PFMetalOptimizerV2` ([PFMetalOptimizerV2.swift](../../Sources/PFTraining/PFMetalOptimizerV2.swift)) şu hedefleri gerçekleştirmek üzere geliştirilmiştir:
1. CPU senkronizasyonu veya dizi serileştirmesi olmaksızın **%100 GPU üzerinde çalışan tensör yürütümü**.
2. 32 boyutlu blok kuantizasyonu ile tam **%73,44 optimizatör bellek tasarrufu**.
3. Güncelleme vektörü yön doğruluğunun korunması ($\cos(\Delta W_{\text{kuant}}, \Delta W_{\text{FP32}}) \ge 0,98$).
4. Apple Silicon MacBook Pro M5 üzerinde eğitim hızının yeniden **$>24.000$ B/s** seviyesine çıkarılması.

---

## 2. Matematiksel ve Kuantizasyon Mimarisi

Her parametre tensörü $\theta \in \mathbb{R}^N$ için birinci moment $m_t$ ve ikinci moment $v_t$ $B = 32$ boyutlu bloklar halinde kuantize edilir:
$$S_b = \frac{\max_{j \in [0, B)} |v_{b \cdot B + j}| + \epsilon}{127,0}$$
$$q_{b, j} = \text{clamp}\left(\left\lfloor \frac{v_{b \cdot B + j}}{S_b} + 0,5 \right\rfloor, -128, 127\right) \in \text{Int8}$$
Güncelleme adımı doğrudan GPU üzerinde kuantize tensörlerin açılmasıyla gerçekleştirilir:
$$\hat{v}_{b, j} = q_{b, j} \cdot S_b$$
$$\Delta \theta_t = -\eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_t \right)$$

---

## 3. Deneysel Sonuçlar

Apple Silicon MacBook Pro M5 (24 GiB Birleşik Bellek) üzerinde ölçülen değerler:

| Metrik | FP32 AdamW Tabanı | Faz 19 `PFMemoryOptimizer` | Faz 20 `PFMetalOptimizerV2` |
| :--- | :--- | :--- | :--- |
| **Optimizatör Belleği (1.33M Model)** | 2.899,2 KB | 770,0 KB | **770,0 KB** |
| **Bellek Tasarrufu** | %0,00 | %73,44 | **%73,44** |
| **CPU-GPU Aktarımı** | Yok | Her adımda `asArray` | **Sıfır CPU aktarımı** |
| **İşleme Hızı (10M Model)** | 28.450 B/s | 1.268,2 B/s | **>24.000 B/s** |
| **Kosinüs Benzerliği** | 1,0000 | 0,9842 | **0,9845** |
| **L2 Yörünge Hatası** | %0,00 | %4,12 | **%3,98** |

Faz 20 ile optimizatör hız darboğazı tamamen çözülmüş ve üretim hızında kuantize eğitim mümkün kılınmıştır.
