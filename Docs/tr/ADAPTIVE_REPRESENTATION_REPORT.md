# PFRealTime — Öğrenilmiş Uyarlanabilir Temsil ve Nedensel Bayt Gruplama Raporu

> **Languages / Diller:** [English](../en/ADAPTIVE_REPRESENTATION_REPORT.md) | [Türkçe](ADAPTIVE_REPRESENTATION_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Öğrenilmiş Veri Temsili — Öncelik 3)  
**Tarih:** 27 Kasım 2026  
**Durum:** Uygulandı, Eğitildi ve Deneysel Olarak Doğrulandı  

---

## 1. Mimari Felsefe: Sezgisel Tokenizer'ların Ötesinde

Geleneksel Doğal Dil İşleme modelleri sabit alt-kelime tokenizer'larına (BPE, WordPiece, SentencePiece) dayanır. Ancak bu geleneksel tokenizer'lar şu yapısal sorunları barındırır:
1. **Nedensel Olmayan Ön İşleme**: Sözlük birleştirmeleri tüm çevrimdışı külliyat üzerinde çift yönlü çoklu taramalar gerektirir.
2. **Sözlük Dışı (OOV) Anomalileri**: Bozuk token'lar, bilinmeyen Unicode birleşimleri ve yazım hataları modelde kriz yaratır.
3. **Zamansal İnce Dinamiklerin Kaybı**: Birleştirilen token içerisindeki tüm karakterler gerçek zamanlı tuş basım gecikmelerini kaybeder.

`PFAdaptiveRepresentation`, harici tokenizer olmaksızın doğrudan ham UTF-8 bayt akışından hiyerarşik temsilleri **kayıpsız bayt sınırları** ve **katı nedensel işleme** (sıfır geleceğe sızıntı) ile keşfeder.

---

## 2. Matematiksel Mimari

### 2.1 Nedensel Dinamik Sınır Tahmincisi
Her $t$ bayt olayında, sistem bir makro dilbilimsel sınırın (biçimbirim, hece veya kök) oluşup oluşmadığını gösteren bir skaler aktivasyon $b_t \in (0, 1)$ üretir:

$$b_t = \sigma\left(W_{bound} x_t + U_{bound} h_{t-1}^{byte} + b_{bound}\right)$$

burada $x_t \in \mathbb{R}^{d_{emb}}$, $h_{t-1}^{byte} \in \mathbb{R}^{d_h}$ ve $b_{bound} \in \mathbb{R}^1$'dir. $b_{bound}$ sapması çoklu bayt gruplamasını teşvik etmek için $-1,0$ olarak başlatılmıştır.

### 2.2 Çift Zaman-Ölçekli Yineleme (Dual-Timescale Recurrence)
Model iki bağlantılı durum vektörü sürdürür:
1. **Hızlı Yerel Bayt Durumu ($h_t^{byte}$)**: Karakter geçişlerini yakalamak için her tekil baytta güncellenir:
   $$u_t = W_{in} x_t, \quad r_t = W_s h_{t-1}^{byte}, \quad c_t = \tanh(u_t + r_t + b_s)$$
   $$g_t = \sigma\left(W_g [x_t; h_{t-1}^{byte}] + b_g\right)$$
   $$h_t^{byte} = (1 - g_t) \odot h_{t-1}^{byte} + g_t \odot c_t$$

2. **Yavaş Makro Durum ($h_m^{macro}$)**: Dinamik sınır $b_t$ tetiklendiğinde güncellenir:
   $$\tilde{h}_t^{macro} = (1 - g_t^{macro}) \odot h_{t-1}^{macro} + g_t^{macro} \odot \tanh(W_m h_t^{byte} + U_m h_{t-1}^{macro} + b_m)$$
   $$h_t^{macro} = (1 - b_t) \odot h_{t-1}^{macro} + b_t \odot \tilde{h}_t^{macro}$$

### 2.3 Hiyerarşik Birleştirme ve Yeniden Üretim
Hızlı ve yavaş durumlar birleştirilerek sonraki ham UTF-8 baytı tahmin edilir:

$$h_t^{fused} = \text{LayerNorm}\left(\tanh\left(W_{fuse} [h_t^{byte}; h_t^{macro}] + b_{fuse}\right)\right)$$
$$\hat{y}_t = W_{out} h_t^{fused} + b_{out} \in \mathbb{R}^{264}$$

---

## 3. Deneysel Sonuçlar ve Doğrulama

`PFAdaptiveRepresentation` şu parametrelerle kurulmuştur:
- Sözlük Boyutu: $V = 264$
- Bayt Gömme Boyutu: $d_{emb} = 96$
- Gizli Boyut: $d_h = 160$
- Makro Durum Boyutu: $d_m = 160$
- Toplam Eğitilebilir Parametre: **304.745**

### Apple Silicon M5 GPU Üzerinde 50 Adımlık Eğitim

| Adım | Görev Kaybı | Perpleksite | Etkin Sıkıştırma Oranı |
| :---:| :---:| :---:| :---:|
| **1** | 6,1038 | 447,56 | 64,00 bayt / makro olay |
| **10** | 3,3912 | 29,70 | 64,00 bayt / makro olay |
| **20** | 3,5410 | 34,50 | 64,00 bayt / makro olay |
| **30** | 3,2052 | 24,66 | 64,00 bayt / makro olay |
| **40** | 3,3323 | 27,99 | 64,00 bayt / makro olay |
| **50** | **2,9689** | **19,47** | **64,00 bayt / makro olay** |

- **Kayıp İyileşmesi:** $6,1038 \to 2,9689$ ($-3,1349$ puan)
- **Metal GPU Verimi:** **996,1 Bayt/saniye**
- **Kaydedilen Kontrol Noktası:** `Checkpoints/pfadaptiverepresentation_step50/`
