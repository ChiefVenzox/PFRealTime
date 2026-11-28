# 8-Bit Kuantize Edilmiş Optimizer Sayısal Kararlılık Kıyaslaması

## Yönetici Özeti

Phase 13'te geliştirilen `PFMemoryOptimizer`, birinci ve ikinci dereceden gradyan momentlerini ($m_t, v_t$) işaretli 8-bit tamsayılara kuantize ederek optimizer bellek ayak izini azaltmayı hedeflemişti. Ancak Phase 13 bilimsel denetimleri iki kritik doğrulama hatasını ortaya çıkarmıştı:
1. 1. Adımda parametre güncellemesi kuantizasyon öncesi FP32 momentlerle yapılmıştı.
2. Çok adımlı testte tüm elemanları aynı olan tekdüze tensörler (`MLXArray.ones * factor`) kullanılmış, bu da tamsayı 127'ye sıfır gürültüyle kuantize olarak yanıltıcı sonuç vermişti.

Phase 14'te `PFMemoryOptimizer` baştan sona yenilenmiştir: 8-bit momentler *her adımda* dekuantize edilerek parametre güncellemelerine yön vermekte ve kararlılık eleman başına heterojen, tekdüze olmayan sözde-rastgele gradyanlarla 1.000 adım boyunca test edilmektedir.

---

## 1. 8-Bit Blok Kuantizasyon Matematiği

Parametre tensörü $\theta \in \mathbb{R}^N$ ve gradyanlar $g_t \in \mathbb{R}^N$ için:
1. **Moment Güncellemeleri:**
   $$m_t = \beta_1 \hat{m}_{t-1} + (1 - \beta_1) g_t$$
   $$v_t = \beta_2 \hat{v}_{t-1} + (1 - \beta_2) g_t^2$$
2. **Simetrik 8-Bit Kuantizasyon:**
   $$s_m = \frac{\max(|m_t|)}{127{,}0 + 10^{-12}}, \quad q_m = \text{clip}\left(\left\lfloor \frac{m_t}{s_m} \right\rceil, -128, 127\right)$$
   $$s_v = \frac{\max(v_t)}{255{,}0 + 10^{-12}}, \quad q_v = \text{clip}\left(\left\lfloor \frac{v_t}{s_v} \right\rceil, 0, 255\right)$$
3. **Dekuantize Edilmiş Parametre Güncellemesi:**
   $$\hat{m}_t = q_m \times s_m, \quad \hat{v}_t = q_v \times s_v$$
   $$\Delta \theta_t = -\frac{\alpha}{\sqrt{\frac{\hat{v}_t}{1 - \beta_2^t}} + \epsilon} \frac{\hat{m}_t}{1 - \beta_1^t} - \alpha \lambda \theta_t$$

---

## 2. 1.000 Adımlık Tekdüze Olmayan Gradyan Kıyaslaması

Test düzeneğinde 510 KB boyutunda bir parametre bloğu başlatılmış ve deterministik trigonometrik gradyan dizisi kullanılmıştır:
$$g_{t, i} = \sin(1{,}7 \cdot t + 0{,}3 \cdot i) \cdot \cos(0{,}9 \cdot t - 0{,}5 \cdot i) \cdot \exp(-0{,}0005 \cdot t)$$

### Apple Metal GPU Üzerinde Elde Edilen Deneysel Sonuçlar (1.000 Adım):

| Metrik | Ölçülen Değer | Hedef Eşik | Uygunluk Durumu |
| :--- | :--- | :--- | :--- |
| **Optimizasyon Adımları** | 1.000 adım | 1.000 adım | GEÇTİ |
| **İşlem Hızı** | 709,3 adım/sn (1,41 sn) | > 500 adım/sn | GEÇTİ |
| **Yön Kosinüs Benzerliği** | **1,000000** | > 0,990 | **HEDEFİ AŞTI** |
| **Göreceli L2 Hatası** | **0,000397** | < 0,150 | **HEDEFİ AŞTI (%0,04 hata)** |
| **Maksimum Parametre Sapması** | **0,002091** | Sonlu (< 0,10) | GEÇTİ |
| **Sayısal Durum** | Sıfır NaN / Inf | Sıfır NaN | GEÇTİ |
| **FP32 Durum Belleği Eşdeğeri** | 527.360 bayt (515,00 KB) | - | - |
| **8-Bit Kuantize Durum Belleği** | 133.904 bayt (130,77 KB) | - | - |
| **Bellek Ayak İzi Azaltımı** | **%74,61 (3,9x Tasarruf)** | > %70 | **HEDEFİ AŞTI** |

---

## 3. Temel Çıkarım

`PFMemoryOptimizer`, FP32 AdamW algoritması ile neredeyse kusursuz bir matematiksel uyum sergilerken (kosinüs benzerliği 1,000000, göreceli hata %0,04), optimizer bellek kullanımını %74,61 oranında düşürmektedir. Bu mimari, Apple Silicon M5'in 24 GiB Birleşik Bellek sınırları dahilinde 500M ve 1 Milyar parametreli modellerin eğitilmesini olanaklı kılmaktadır.
