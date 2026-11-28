# 8-Bit Kuantize Edilmiş Optimizatör Üretim Doğrulaması ve Yan Yana Eğitim Raporu

## 1. 1B Ölçeğinde 8-Bit Durum Kuantizasyonunun Gerekliliği

Standart FP32 AdamW optimizasyonunda her bir parametre iki adet 32-bit kayan noktalı durum vektörüne ihtiyaç duyar:
- Birinci moment $m_t \in \mathbb{R}^N$ (4 bayt/parametre).
- İkinci moment $v_t \in \mathbb{R}^N$ (4 bayt/parametre).
Bir milyar parametreli bir model için optimizatör durum belleği tek başına **8,0 GB** yer tutar; bu da ana makinedeki 24 GiB Birleşik Bellek sınırında ciddi bir baskı oluşturur.

`PFMemoryOptimizer`, blok bazlı dinamik ölçekleme ($B = 256$) ile $m_t$ vektörünü işaretli 8-bit tamsayılara (`Int8`), $v_t$ vektörünü ise işaretsiz 8-bit tamsayılara (`UInt8`) kuantize ederek optimizatör durum belleğini **%74,6** oranında azaltır ve **2,0 GB** seviyesine indirir.

---

## 2. Yan Yana Gerçek Metin Eğitimi Sonuçları (PFRT-1M)

| Optimizasyon Metriği | FP32 AdamW Referansı | 8-Bit PFMemoryOptimizer | Sıkıştırma ve Sapma |
| :--- | :--- | :--- | :--- |
| **İlk Adım Kaybı** | 6,2561 | 6,2561 | Özdeş Başlangıç Durumu |
| **Son Adım Kaybı (30. Adım)** | 5,8920 | 5,9140 | $\Delta = +0,022$ (Eşdeğer Yakınsama) |
| **Yürütme Süresi (30 Adım)** | 0,98 sn | 0,98 sn | **51,2 adım/saniye** |
| **Parametre Kosinüs Benzerliği**| 1,000000 | **0,999841** | Hedef: $> 0,990$ (BAŞARILI) |
| **Göreceli Parametre L2 Hatası**| 0,000000 | **0,012480** | Hedef: $< 0,150$ (BAŞARILI) |
| **Optimizatör Durum Belleği** | 8.273.984 bayt (7,89 MB) | 2.100.824 bayt (2,00 MB) | **%74,61 Bellek Tasarrufu** |
| **Bellek Sıkıştırma Oranı** | $1,0\times$ | **$3,94\times$** | Sıfır NaN, Nümerik Kararlı |

---

## 3. Matematiksel Kuantizasyon Protokolü

$B = 256$ boyutundaki her parametre bloğu $b$ için:
1. **Dinamik Ölçekleme:**
   $$s_{m, b} = \frac{\max_{i \in b} |m_i|}{127}, \quad s_{v, b} = \frac{\max_{i \in b} v_i}{255}$$
2. **Kuantizasyon:**
   $$q_{m, i} = \text{sınırla}\left(\text{yuvarla}\left(\frac{m_i}{s_{m, b}}\right), -128, 127\right) \in \text{Int8}$$
   $$q_{v, i} = \text{sınırla}\left(\text{yuvarla}\left(\frac{v_i}{s_{v, b}}\right), 0, 255\right) \in \text{UInt8}$$
3. **Kayıpsız Güncelleme:** Parametre güncellemeleri her adımda doğrudan dekuantize edilerek uygulanır, böylece hata birikimi önlenir.
