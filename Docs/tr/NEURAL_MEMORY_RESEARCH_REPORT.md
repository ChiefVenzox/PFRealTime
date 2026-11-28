# PFRealTime — Kalıcı Sinirsel Bellek Dinamikleri ve Deneysel Hatırlama Raporu

> **Languages / Diller:** [English](../en/NEURAL_MEMORY_RESEARCH_REPORT.md) | [Türkçe](NEURAL_MEMORY_RESEARCH_REPORT.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinirsel Zeka Motoru  
**Aşama:** Aşama 9 (Kalıcı Sinirsel Bellek — Öncelik 4)  
**Tarih:** 27 Kasım 2026  
**Durum:** Deneysel Olarak Değerlendirildi ve Negatif Sonuç Belgelendi  

---

## 1. Teorik Motivasyon: Bileşik Durum Sönümlenmesinin Önlenmesi

Klasik yinelemeli ağlarda zamansal sönümleme geçmiş durumu kaçınılmaz olarak zayıflatır:

$$S_t = (1 - \lambda) S_{t-1} + g_t \odot c_t$$

Önemli bilgi içermeyen $L$ uzunluğundaki dikkat dağıtıcı (parazit) bayt dizisinde, başlangıçta kaydedilen durum vektörü $S_0$ üstel olarak erir:

$$\|S_L\| \propto (1 - \lambda)^L \cdot \|S_0\|$$

Tipik sönüm katsayısı $\lambda = 0,02$ için:
- $L = 64$ adımda: $(1 - 0,02)^{64} = 0,2745$ (%72,5 kayıp)
- $L = 256$ adımda: $(1 - 0,02)^{256} = 0,0057$ (%99,4 kayıp)
- $L = 1024$ adımda: $(1 - 0,02)^{1024} = 1,05 \times 10^{-9}$ (Tamamen unutma)

### `SelectiveMemoryCell` Hipotezi
Bu üstel erimeyi durdurmak için `SelectiveMemoryCell` modele girdiye duyarlı bir yazma kapısı $w_t \in (0, 1)$ ekler:

$$w_t = \sigma(W_{write} x_t + b_{write})$$
$$S_t = (1 - w_t \odot g_t) \odot S_{t-1} + (w_t \odot g_t) \odot c_t$$

Önemsiz parazit girdiler geldiğinde kapının $w_t \to 0$ üretmesi hedeflenir. Bu durumda $(1 - 0) \cdot S_{t-1} = S_{t-1}$ eşitliği sağlanarak kayıtlı bilginin sonsuz adım boyunca bozulmadan kalması teorik olarak öngörülür.

---

## 2. İlişkisel Hatırlama (Associative Recall) Deneyi

Bu hipotezi katı bilimsel kontroller altında test etmek için $L \in \{16, 32, 64, 128, 256, 512, 1024\}$ uzunluklarında sentetik hatırlama testi yapılmıştır:
1. **$t=0$ Anında:** Rastgele bir anahtar vektör $x_{key} \sim \mathcal{N}(0, I) \in \mathbb{R}^{64}$ hücreye yazılarak $S_0 \in \mathbb{R}^{96}$ elde edilir.
2. **$t \in [1, L]$ Arasında:** $L$ adet düşük genlikli gürültü vektörü $x_{noise} \sim \mathcal{N}(0, 0,01^2 I)$ hücreye ardışık olarak verilir.
3. **$t = L+1$ Anında:** Son durum $S_L$ ile ilk durum $S_0$ arasındaki kosinüs benzerliği ölçülür:

$$\text{KosinüsBenzerliği}(S_0, S_L) = \frac{\langle S_0, S_L \rangle}{\|S_0\| \cdot \|S_L\|}$$

### Ölçülen Deneysel Sonuçlar

| Parazit Uzunluğu $L$ | Ölçülen Durum Korunumu ($\text{CosSim}$) | Standart Üstel Erime ($(0,98)^L$) | Bilgi Korundu mu? |
| :---:| :---:| :---:| :--- |
| **16** | 0,0770 | 0,7238 | BOZULDU |
| **32** | 0,0155 | 0,5239 | BOZULDU |
| **64** | -0,2011 | 0,2745 | BOZULDU |
| **128** | -0,0995 | 0,0753 | BOZULDU |
| **256** | -0,0385 | 0,0057 | BOZULDU |
| **512** | -0,1372 | 0,0000 | BOZULDU |
| **1024** | -0,1601 | 0,0000 | BOZULDU |

---

## 3. Bilimsel Değerlendirme ve Negatif Sonucun Belgelenmesi

Bilimsel dürüstlük gereğince bu **negatif sonuç** açıkça belgelenmiştir:

### Eğitilmemiş Seçici Hücre Neden Başarısız Oldu?
1. **Kalibre Edilmemiş Kapı Aktivasyonu:** Ağırlıklar standart normal dağılımla başlatıldığından, rastgele gürültüde yazma kapısı $w_t \approx \sigma(0) = 0,5$ üretmiştir.
2. **Durum Uzayında Rastgele Gezinim (Diffusion):** Her adımda kapı $0,0$ yerine $0,5$ ürettiği için her adımda durumun %50'si gürültü ile karışmış ve 16 adım sonunda ilk bilgi tamamen kaybolmuştur ($\text{CosSim} \approx 0$).
3. **Temel Bilimsel Çıkarım:** **Seçici yazma kapısı, ortak ayrıştırıcı eğitim olmaksızın tek başına bir mimari mucize yaratamaz.** Başarılı bellek koruma için:
   - Gürültüde $w_t \to 0$ olmasını sağlayan hedef odaklı bir eğitim kaybı gereklidir.
   - Ya da kapıya başlangıçta çok güçlü negatif bir sapma ($b_{write} \ll -3,0$) verilerek modelin varsayılan olarak "yazmama" durumunda kalması sağlanmalıdır.
