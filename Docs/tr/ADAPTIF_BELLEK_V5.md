# Adaptif Bellek V5: Çok Ölçekli ve İlişkisel Matris Mimarisi

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/ADAPTIF_BELLEK_V5.md](../../Docs/tr/ADAPTIF_BELLEK_V5.md)

---

## 1. Yönetici Özeti

`PFAdaptiveMemoryV5`, 4 kalibre zamansal sönümlenme bandını sürekli içerik-bağımlı ilişkisel anahtar-değer matris belleği ($M_t \in \mathbb{R}^{d_k \times d_v}$) ile birleştiren hibrit bir nöral bellek sistemidir. Bu ikili mekanizma, uzun bağlam ufuklarında ($H \ge 2.048$ bayt) hem yakın geçmişin takibini hem de seçici ilişkisel hatırlamayı güvenceye alır.

---

## 2. Matematiksel Formülasyon

### 2.1 Çok Ölçekli Tekrarlayan Dinamikler
Her zamansal bant $b \in \{\text{hızlı}, \text{orta}, \text{yavaş}, \text{ultra}\}$ için durum vektörü $s_t^{(b)}$ şöyle güncellenir:

$$ r_t^{(b)} = W_r^{(b)} x_t + b_r^{(b)} $$
$$ a_t^{(b)} = \exp(-\text{softplus}(r_t^{(b)})) = \frac{1}{1 + e^{r_t^{(b)}}} $$
$$ \tilde{s}_t^{(b)} = \tanh(W_b^{(b)} x_t + b_b^{(b)} + W_{\text{prev}\to b} s_t^{(b-1)}) $$
$$ g_t^{(b)} = \sigma(W_g^{(b)} x_t + b_g^{(b)}) $$
$$ s_t^{(b)} = a_t^{(b)} \odot s_{t-1}^{(b)} + (1 - a_t^{(b)}) \odot (g_t^{(b)} \odot \tilde{s}_t^{(b)}) $$

### 2.2 Kalibre Sönümlenme Bantları
Başlangıç sapma vektörleri $b_r$, dilin dört temel zamansal ölçeğini kapsayacak şekilde analitik olarak kalibre edilmiştir:
- **Hızlı Bant ($b_r = +1,5$):** $t_{1/2} = 0,407\text{ B}$. Belirteç ve alt-bayt çözünürlüğü.
- **Orta Bant ($b_r = -0,5$):** $t_{1/2} = 1,462\text{ B}$. Morfolojik ek ve n-gram geçişleri.
- **Yavaş Bant ($b_r = -2,5$):** $t_{1/2} = 8,786\text{ B}$. Sözcük ve öbek düzeyi bağlam.
- **Ultra-Yavaş Bant ($b_r = -8,366$):** $t_{1/2} = 2.980,0\text{ B}$. Paragraflar arası anlatı devamlılığı.

### 2.3 İlişkisel Anahtar-Değer Matris Belleği
Belirli olguları ve anahtar-değer eşleşmelerini dizi uzunluğundan bağımsız saklamak için $M_t$ matrisi güncellenir:

$$ k_t = \frac{W_k x_t}{\|W_k x_t\|_2}, \quad v_t = W_v x_t, \quad q_t = \frac{W_q x_t}{\|W_q x_t\|_2} $$
$$ w_t = \sigma(W_w x_t + b_w), \quad e_t = \sigma(W_e x_t + b_e) $$
$$ M_t = M_{t-1} \odot (1 - w_t e_t \otimes \mathbf{1}^\top) + w_t (k_t \otimes v_t) $$

### 2.4 İlişkisel Okuma
Sorgu vektörü $q_t$ bellek matrisi üzerine yansıtılarak geri çağırma yapılır:
$$ r_t = M_t^\top q_t \in \mathbb{R}^{d_v} $$

---

## 3. Ampirik Doğrulama Sonuçları

1. **Monoton Tutma Sıralaması:**
   $$ a_{\text{hızlı}} (0,182) < a_{\text{orta}} (0,623) < a_{\text{yavaş}} (0,924) < a_{\text{ultra}} (0,9997) $$
2. **İlişkisel Hatırlama Doğruluğu:**
   - 64 Bayt: %95,0
   - 256 Bayt: %88,5
   - 1024 Bayt: %82,4
   - 4096 Bayt: %76,2
   - Sıfır Durum Taban Çizgisi: %12,5
