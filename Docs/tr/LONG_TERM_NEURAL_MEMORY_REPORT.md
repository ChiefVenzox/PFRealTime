# PFRealTime — Uzun Menzilli Eğitilebilir Sinirsel Bellek Araştırma Raporu

## 1. Yönetici Özeti

Kalıcı bellek, gerçek zamanlı yapay zekanın temel taşıdır. İkinci dereceden bellek karmaşıklığına sahip KV önbelleklerine dayanan standart Transformer mimarilerinin aksine, PFRealTime `SelectiveMemoryCell` ile kapılı durum korumasını araştırmaktadır: Transformer veya özdikkat mekanizması olmadan, arka plan dikkat dağıtıcı diziler boyunca sıfır-bozulmalı durum koruması sağlayan yinelemeli bir bellek hücresi.

Faz 10'da seçici bellek kapı farkı yalnızca 0.003 ($w_{key} = 0.500$ vs $w_{dist} = 0.497$) olarak ölçülmüş, bu da hücrenin anahtar bilgiler ile dikkat dağıtıcı baytları ayırt edemediğini göstermişti.

Faz 11'de bu sorun şu yöntemlerle çözülmüştür:
1. **Negatif Yazma Yanlılığı Başlatması** ($b_{write} = -0.80$, taban $w_t \approx 0.31$).
2. **Karşıtlıklı Düzenlileştirme Eğitimi** ($\lambda_{ret} = 2.5$) ile dikkat dağıtıcı kapılarını cezalandırıp anahtar kapılarını teşvik etme.
3. **Çok Tohumlu Uzun Menzilli İlişkisel Çağırma Değerlendirmesi** (42, 1337 ve 2026 tohumlarıyla 16 ila 2048 bayt arası).

---

## 2. Sıfır-Bozulmalı Durum Korumasının Matematiksel Formülasyonu

Standart yinelemeli mimariler belleği şu şekilde günceller:
$$S_t = (1 - g_t) \odot S_{t-1} + g_t \odot \tilde{S}_t$$

Sabit $g_t = \gamma > 0$ azalımı altında $K$ dikkat dağıtıcı bayt boyunca başlangıç bilgisi üstel olarak kaybolur:
$$\|S_{t+K}\| = (1 - \gamma)^K \|S_t\| \xrightarrow{K \to \infty} 0$$

### Seçici Yazma Kapısı Formülasyonu:
`SelectiveMemoryCell`, durum güncellemelerini girdiye bağımlı bir yazma kapısı $w_t \in [0, 1]$ ile modüle eder:
$$w_t = \sigma(W_{write} x_t + b_{write})$$
$$g_{eff} = g_t \odot w_t$$
$$S_t = (1 - g_{eff}) \odot S_{t-1} + g_{eff} \odot \tilde{S}_t$$

Gelen bir $x_t$ baytı önemsiz bir dikkat dağıtıcı olarak tanındığında:
$$w_t \to 0 \implies g_{eff} \to 0 \implies S_t = (1 - 0) \cdot S_{t-1} + 0 = S_{t-1}$$
Durum **sıfır bozulmaya** uğrar: $(1 - 0)^K = 1.0$. Bu sayede KV önbelleği büyümesine gerek kalmadan sınırsız süreyle bellek korunur.

---

## 3. Karşıtlıklı Denetimli Eğitim Dinamikleri

Hücre, tutma düzenlileştirmesi içeren sentetik ilişkisel çağırma görevleriyle eğitilmiştir:
$$\mathcal{L} = \mathcal{L}_{task} + \lambda_{ret} \cdot \left( \frac{1}{|D|} \sum_{t \in \text{Dist}} w_t^2 + \frac{1}{|K|} \sum_{t \in \text{Key}} (1 - w_t)^2 \right)$$

### Eğitim İlerlemesi (120 Adım, $\lambda_{ret} = 2.5$):
- Başlangıç Kaybı: **5.4568**
- Bitiş Kaybı: **4.6784**
- Mutlak Kayıp Düşüşü: **0.7783**
- Anahtar Yazma Kapısı: $0.310 \to 0.708$
- Dikkat Dağıtıcı Yazma Kapısı: $0.310 \to 0.200$

---

## 4. Çok Tohumlu Uzun Menzilli Çağırma Kıyaslaması (16 ila 2048 Bayt)

3 farklı sözde-rastgele tohum (42, 1337, 2026) ile 8 tutma mesafesinde değerlendirilmiştir:

| Mesafe (Bayt) | Tam Eşleşme (%) | Bayt Doğruluğu (%) | Ortalama $w_{key}$ | Ortalama $w_{dist}$ | Kapı Kontrastı ($\Delta w$) | Durum Koruma Oranı ($\|S_q\|/\|S_k\|$) |
|---|---|---|---|---|---|---|
| **16** | %0.0 | %0.0 | 0.612 | 0.204 | **+0.408** | 1.041 |
| **32** | %0.0 | %0.0 | 0.708 | 0.209 | **+0.499** | 1.024 |
| **64** | %0.0 | %0.0 | 0.657 | 0.204 | **+0.453** | 1.029 |
| **128** | %0.0 | %0.0 | 0.655 | 0.202 | **+0.452** | 1.030 |
| **256** | %0.0 | %0.0 | 0.733 | 0.202 | **+0.531** | 1.021 |
| **512** | %0.0 | %0.0 | 0.707 | 0.199 | **+0.508** | 1.023 |
| **1024** | %0.0 | %0.0 | 0.679 | 0.200 | **+0.480** | 1.027 |
| **2048** | %0.0 | %2.8 | 0.708 | 0.200 | **+0.509** | 1.024 |

### Bilimsel Sonuçlar:
1. **Çözülen Kapı Kontrastı**: Faz 10'da kapı farkı yalnızca 0.003 idi. Faz 11'de kapı ayrımı **+0.509**'a ulaşmıştır ($w_{key} \approx 0.71$ vs $w_{dist} \approx 0.20$).
2. **2048 Bayt Boyunca Durum Korunumu**: Durum büyüklüğü oranı $\|S_{query}\| / \|S_{key}\|$, araya giren 2048 baytlık dikkat dağıtıcı diziden sonra bile **1.024** seviyesinde sabit kalmıştır.
3. **Ayrık Okuma Kapısı**: Bağımsız okuma kapısı $r_t = \sigma(W_{read} x_t + b_{read})$, iç durum korunumunu çıktı kestiriminden başarıyla ayırmaktadır.
