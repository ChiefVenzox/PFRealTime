# Çoklu Zaman Ölçekli Adaptif Durum V3 Matematiği
## Seçici Yazma Kapılı 4 Bantlı Uzun Ufuklu Yinelemenin Biçimsel Matematiksel Temelleri

### 1. Mimari Genel Bakış ve Parametre Sayımı

`PFAdaptiveStateV3`, simgeleyicilere (tokenizers) ihtiyaç duymaksızın doğrudan bayt seviyesinde dil modellemesi gerçekleştirmek üzere tasarlanmış çoklu zaman ölçekli bir yinelemeli sinir mimarisidir. Ham UTF-8 bayt akışları üzerinde çalışan model, zamansal belleği bayt-altı fonotaktikten yüzlerce baytlık paragraf söylemine kadar uzanan dört bağımsız yineleme bandına ayrıştırır.

- **Sözlük Boyutu:** $V = 264$ (256 ham bayt + 8 kontrol simgesi)
- **Giriş / Gömme Boyutu:** $E = 352$
- **Hızlı Yineleme Bandı:** $D_f = 128$
- **Orta Yineleme Bandı:** $D_m = 128$
- **Yavaş Yineleme Bandı:** $D_s = 128$
- **Ultra-Yavaş Yineleme Bandı:** $D_u = 128$
- **Toplam Gizli Durum Boyutu:** $D_{\text{toplam}} = D_f + D_m + D_s + D_u = 512$
- **Kesin Doğrulanmış Parametre Sayısı:** **1.175.692 parametre** (`PFRTConfigID.pfrt1M_adaptive_v3`)

---

### 2. Sürekli Softplus Sönümleme Parametrizasyonu

Klasik yinelemeli ağlar sönümleme katsayılarını sigmoid fonksiyonu ile modeller:
$$a(t) = \sigma(r(t)) = \frac{1}{1 + e^{-r(t)}}$$
Bu fonksiyon $(0, 1)$ aralığında sınırlı olsa da, $r(t) \to \infty$ durumunda $a(t) \to 1.0$ olmakta ve tekrarlanan kayan nokta çarpımlarında kararsızlık yaratabilmektedir. Ayrıca uç değerlerde sigmoid gradyanı hızla sıfıra yaklaşır.

`PFAdaptiveStateV3`, sürekli **Softplus Üstel Sönümleme Parametrizasyonu** sunar:
$$\lambda(t) = \text{softplus}(r(t)) = \ln(1 + e^{r(t)})$$
$$a(t) = \exp(-\lambda(t)) = \exp(-\text{softplus}(r(t)))$$

#### Matematiksel Özellikler:
1. **Kesin Pozitif Bozunma Oranı:** Tüm sonlu $r \in \mathbb{R}$ için $\text{softplus}(r) > 0$ olduğundan, bozunma hızı $\lambda(t)$ daima pozitiftir.
2. **Sıkı Aralık Kısıtları:**
   $$\lim_{r \to -\infty} a(t) = 1.0^-, \quad \lim_{r \to +\infty} a(t) = 0.0^+$$
   Böylece $a(t) \in (0, 1)$ kuralı tüm tanım kümesinde matematiksel olarak korunur.
3. **Yarılanma Ömrü Çıkarımı:**
   $s(t) = s_0 e^{-\lambda t}$ bozunma modelinde yarılanma ömrü:
   $$t_{1/2} = \frac{\ln 2}{\lambda} = \frac{\ln 2}{\text{softplus}(r)}$$

---

### 3. Dört Bantlı Zaman Ölçeği Ayrıştırması

| Bant | Boyut | Sapma $b_R$ | Softplus $\lambda$ | Sönümleme $a$ | Yarılanma $t_{1/2}$ | İşlevsel Rol |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Hızlı Bant** | 128 | $+1,5$ | $\approx 1,701$ | $\approx 0,182$ | **$\approx 0,41$ bayt** | Fonotaktik geçişler, UTF-8 ardıl baytları |
| **Orta Bant** | 128 | $-0,5$ | $\approx 0,474$ | $\approx 0,622$ | **$\approx 1,46$ bayt** | Morfem sınırları, kısa hece yapıları |
| **Yavaş Bant** | 128 | $-2,1$ | $\approx 0,116$ | $\approx 0,891$ | **$\approx 8,54$ bayt** | Cümlecik yapısı, noktalama, sözdizimi |
| **Ultra-Yavaş Bant** | 128 | $-6,5$ | $\approx 0,0015$ | $\approx 0,9985$ | **$\approx 460,8$ bayt** | Paragraf söylemi, konu ve tema belleği |

---

### 4. Yineleme Denklemleri ve Seçici Yazma Kapısı

Giriş bayt vektörü $x_t \in \mathbb{R}^E$ için:

#### Hızlı Bant (Bağımsız Yineleme):
$$r_f(t) = x_t W_{R, f} + b_{R, f}, \quad a_f(t) = \exp(-\text{softplus}(r_f(t)))$$
$$b_f(t) = x_t W_{B, f} + b_{B, f}$$
$$s_f(t) = a_f(t) \odot s_f(t-1) + b_f(t)$$
$$\tilde{s}_f(t) = \text{RMSNorm}(s_f(t)) \odot \gamma_f$$

#### Orta Bant (Hızlı $\to$ Orta Eşleşmesi):
$$r_m(t) = x_t W_{R, m} + b_{R, m}, \quad a_m(t) = \exp(-\text{softplus}(r_m(t)))$$
$$b_m(t) = (x_t W_{B, m} + b_{B, m}) + \tilde{s}_f(t) W_{f \to m}$$
$$s_m(t) = a_m(t) \odot s_m(t-1) + b_m(t)$$
$$\tilde{s}_m(t) = \text{RMSNorm}(s_m(t)) \odot \gamma_m$$

#### Yavaş Bant ve Seçici Yazma Kapısı:
Uzun süreli belleğin gürültülü veya önemsiz baytlar tarafından ezilmesini önlemek amacıyla veriye bağımlı seçici yazma kapısı kullanılır:
$$g_{\text{yaz}, s}(t) = \sigma(x_t W_{w, s} + b_{w, s}) \in (0, 1)$$
$$b_s(t) = (x_t W_{B, s} + b_{B, s}) \odot g_{\text{yaz}, s}(t) + \tilde{s}_m(t) W_{m \to s}$$
$$s_s(t) = a_s(t) \odot s_s(t-1) + b_s(t)$$
$$\tilde{s}_s(t) = \text{RMSNorm}(s_s(t)) \odot \gamma_s$$

#### Ultra-Yavaş Bant ($t_{1/2} \approx 460,8$ bayt):
$$g_{\text{yaz}, u}(t) = \sigma(x_t W_{w, u} + b_{w, u}) \in (0, 1)$$
$$b_u(t) = (x_t W_{B, u} + b_{B, u}) \odot g_{\text{yaz}, u}(t) + \tilde{s}_s(t) W_{s \to u}$$
$$s_u(t) = a_u(t) \odot s_u(t-1) + b_u(t)$$
$$\tilde{s}_u(t) = \text{RMSNorm}(s_u(t)) \odot \gamma_u$$

---

### 5. Dinamik 4 Yollu Karıştırma ve Çıkış Projeksiyonu

Statik birleştirme yerine içerik tabanlı dinamik yönlendirici kullanılır:
$$\mathbf{m}(t) = \text{softmax}(x_t W_{\text{karışım}} + b_{\text{karışım}}) \in \Delta^3$$
$$s_{\text{füzyon}}(t) = [\tilde{s}_f(t) \cdot m_0, \tilde{s}_m(t) \cdot m_1, \tilde{s}_s(t) \cdot m_2, \tilde{s}_u(t) \cdot m_3] \in \mathbb{R}^{512}$$

Birleşik durum vektörü geçitli İleri Beslemeli Ağ (Gated FFN) ve varyans kalibrasyonlu başlık ile lojitlere dönüştürülür:
$$p(t) = s_{\text{füzyon}}(t) W_{\text{proj}} + b_{\text{proj}}$$
$$h(t) = \text{GELU}(p(t)) \odot \sigma(x_t W_{\text{kapı}} + b_{\text{kapı}})$$
$$\hat{h}(t) = \text{LayerNorm}(h(t))$$
$$z(t) = \hat{h}(t) W_{\text{çıkış}} + b_{\text{çıkış}} \in \mathbb{R}^V$$

$W_{\text{çıkış}}$ ağırlıkları $\frac{0,05}{\sqrt{D_{\text{toplam}}}}$ ölçeğinde ilklendirildiğinden, başlangıç lojit varyansı $\sigma^2 \le 0,15$ aralığında tutulur ve ilk kayıp düzgün dağılım tabanı olan $\ln(264) \approx 5,576$ nats civarında başlar.
