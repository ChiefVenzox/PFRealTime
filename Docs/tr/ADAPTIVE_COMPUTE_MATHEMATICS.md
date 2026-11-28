# PFRealTime — Uyarlanabilir Sinirsel Hesaplama Matematiği ve Seyreklik Raporu

> **Languages / Diller:** [English](../en/ADAPTIVE_COMPUTE_MATHEMATICS.md) | [Türkçe](ADAPTIVE_COMPUTE_MATHEMATICS.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Uyarlanabilir Sinirsel Hesaplama — Öncelik 2)  
**Tarih:** 27 Kasım 2026  
**Durum:** Uygulandı, Eğitildi ve Deneysel Olarak Doğrulandı  

---

## 1. Mimari Felsefe ve Matematiksel Formülasyon

Geleneksel sinir ağları her bir bayt girdisi için tüm hesaplama grafiğini sabit olarak çalıştırır; bu durum önemsiz veya kolay tahmin edilebilir baytlarda büyük miktarda FLOP ve enerji israfına yol açar. `PFAdaptiveCompute`, her olay için sinirsel modüllerin alt kümesini dinamik olarak seçen öğrenilebilir, koşullu bir hesaplama motoru sunar.

### 1.1 Matematiksel Formülasyon

$t$ anındaki gömülmüş bayt vektörü $x_t \in \mathbb{R}^{d_{emb}}$ olsun.
Öğrenilebilir bir yönlendirici (router), $E$ adet bağımsız uzman grubu üzerinde normalleştirilmiş yönlendirme olasılıklarını hesaplar:

$$p_t = \text{Softmax}\left(W_r x_t + b_r\right) \in \mathbb{R}^E$$

burada $W_r \in \mathbb{R}^{d_{emb} \times E}$ ve $b_r \in \mathbb{R}^E$ yönlendirici parametreleridir.

Sistem en yüksek yönlendirme olasılığına sahip Top-$K$ uzmanı seçer:

$$\mathcal{T}_t = \text{TopK}\left(p_t, K\right)$$

Seçilen aktif uzmanlar için normalleştirilmiş katsayılar:

$$\tilde{p}_{t, i} = \frac{p_{t, i}}{\sum_{j \in \mathcal{T}_t} p_{t, j}}, \quad \forall i \in \mathcal{T}_t$$

### 1.2 Gerçek Donanımsal Seyreklik (Genuinely Sparse Execution)

Tüm uzmanları çalıştırıp pasif olanları sıfır maskesiyle çarpan klasik MoE yöntemlerinin aksine, `PFAdaptiveCompute` Swift kontrol akışıyla **gerçek donanımsal seyreklik** sağlar:

$$\text{Yalnızca } \mathcal{T}_t \text{ içindeki uzmanlar yürütülür:}$$

$$(S_{t, i}^{new}, y_{t, i}) = \text{Expert}_i\left(x_t, S_{t-1, i}\right), \quad \forall i \in \mathcal{T}_t$$

Seçilmeyen uzmanların durumsal durumları hesaplama yapılmaksızın aynen korunur:

$$S_{t, j}^{new} = S_{t-1, j}, \quad \forall j \notin \mathcal{T}_t$$

Birleştirilmiş sinirsel temsil:

$$h_t = \sum_{i \in \mathcal{T}_t} \tilde{p}_{t, i} y_{t, i}$$

Çıkış logitleri yansıtılır:

$$\hat{y}_t = W_{out} h_t + b_{out}$$

### 1.3 Türevlenebilir Yük Dengeleme Kaybı (Auxiliary Loss)

Yönlendiricinin tek bir uzmana çökmesini (monopolization) engellemek amacıyla eğitim sırasında yük dengeleme kaybı $\mathcal{L}_{aux}$ eklenir:

$$\mathcal{L}_{aux} = \alpha \cdot E \sum_{i=1}^E f_i \cdot P_i$$

burada:
- $f_i = \frac{1}{T} \sum_{t=1}^T \mathbb{I}[i \in \mathcal{T}_t]$ $i$. uzmana yönlendirilen olayların oranıdır.
- $P_i = \frac{1}{T} \sum_{t=1}^T p_{t, i}$ $i$. uzmana atanan ortalama yönlendirme olasılığıdır.
- $\alpha = 0,01$ dengeleme ceza katsayısıdır.

---

## 2. Deneysel Doğrulama ve Eğitim Yakınsaması

`PFAdaptiveCompute` şu parametrelerle yapılandırılmıştır:
- Sözlük Boyutu: $V = 264$
- Gömme Boyutu: $d_{emb} = 160$
- Gizli Boyut: $d_h = 240$
- Uzman Sayısı: $E = 4$
- Aktif Seçim: $K = 1$ (Top-1 Saf Seyreklik)

### Parametre Hesabı

| Bileşen | Boyutlar | Parametre Sayısı | Olay Başına Aktif |
| :--- | :--- | ---:| ---:|
| Bayt Gömme | $264 \times 160$ | 42.240 | 42.240 |
| Yönlendirici (Router) | $160 \times 4 + 4$ | 644 | 644 |
| Uzman 0 ($W_{in}, W_s, W_g, U_g, \text{LN}$) | $160 \times 240 + 240 \times 240 \times 3$ | 192.240 | 192.240 |
| Uzman 1 | Aynı | 192.240 | 0 (seçilmediğinde) |
| Uzman 2 | Aynı | 192.240 | 0 (seçilmediğinde) |
| Uzman 3 | Aynı | 192.240 | 0 (seçilmediğinde) |
| Çıkış Projeksiyonu | $240 \times 264 + 264$ | 64.224 | 64.224 |
| **Toplam Model** | — | **878.828** | **299.948** |

$$\text{Dinamik Parametre Tasarrufu} = 1 - \frac{299.948}{878.828} = \mathbf{\%65,9}$$

### Apple Silicon M5 GPU Üzerinde 50 Adımlık Eğitim Gelişimi

| Adım | Görev Kaybı | Yük Kaybı | Uzman Kullanım Dağılımı $[E_0, E_1, E_2, E_3]$ |
| :---:| :---:| :---:| :--- |
| **1** | 6,1152 | 0,0098 | [%20,3, %37,5, %18,8, %23,4] |
| **10** | 3,4057 | 0,0102 | [%28,1, %31,2, %29,7, %10,9] |
| **20** | 3,5855 | 0,0099 | [%23,4, %7,8, %34,4, %34,4] |
| **30** | 3,3843 | 0,0101 | [%12,5, %25,0, %20,3, %42,2] |
| **40** | 3,2248 | 0,0097 | [%12,5, %32,8, %28,1, %26,6] |
| **50** | **3,0665** | 0,0100 | **[%21,9, %14,1, %12,5, %51,6]** |

- **Kayıp İyileşmesi:** $6,1152 \to 3,0665$ ($-3,0487$ puan)
- **Metal GPU Verimi:** **1.067,7 Bayt/saniye**
- **Adım Başına Gecikme:** **59,94 ms**
- **Kaydedilen Kontrol Noktası:** `Checkpoints/pfadaptivecompute_1m_step50/`
