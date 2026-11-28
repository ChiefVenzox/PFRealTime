# Adaptif Durum V4 Matematiği ve Mimarisi

## 1. Araştırma Amacı

Ham UTF-8 bayt akışları üzerinde çalışan yinelemeli sinir ağı modelleri, ciddi zamansal kredi atama zorluklarıyla karşılaşır. Kelimeler ve cümleler birden çok bayttan oluştuğu için, paragraflar arası bağımlılıkları yakalamak binlerce baytı aşan yinelemeli bellek ufukları gerektirir.

`PFAdaptiveStateV4` ([PFAdaptiveStateV4.swift](../../Sources/PFNeural/PFAdaptiveStateV4.swift), **1.332.108 parametre**), şu sorunları çözmek amacıyla geliştirilmiştir:
1. Kısa vadeli gürültü baytlarının durum üzerine kontrolsüzce yazması.
2. Uzun zamansal mesafelerde gradyan kaybolması.
3. Kontrolsüz çıktı projeksiyonu kaynaklı lojit patlaması ve mod çökmesi.
4. Bağımsız belge sınırlarında durum sızıntısı.

---

## 2. Matematiksel Formülasyon

### 2.1 Durum Yinelemesi
$x_t \in \{0, \dots, 263\}$ girdi baytı için gömme vektörü $e_t = E[x_t] \in \mathbb{R}^D$ ($D = 512$) olarak tanımlanır.
Çok zaman ölçekli durum vektörü $s_t \in \mathbb{R}^D$ şu şekilde güncellenir:
$$s_t = a_t \odot s_{t-1} + g_t \odot b_t$$
Burada:
- **Aday Durum:** $b_t = \tanh(W_b e_t + U_b s_{t-1} + \text{bias}_b)$
- **Yazma Kapısı:** $g_t = \sigma(W_g e_t + U_g s_{t-1} + \text{bias}_g) \in (0, 1)$
- **Sürekli Tutma Faktörü:** $a_t = \exp(-\text{softplus}(W_r e_t + \text{bias}_r)) \in (0, 1)$

### 2.2 Sürekli Softplus Tutma Dinamikleri
Tutma kapısı, gradyan süreksizlikleri oluşturmadan her girdide kararlı büzülme dönüşümü ($a_t \in (0, 1)$) sağlamak için softplus ile parametrize edilmiştir:
$$\text{softplus}(r) = \ln(1 + e^r)$$
$$a(r) = \exp(-\ln(1 + e^r)) = \frac{1}{1 + e^r} = \sigma(-r)$$
Bu fonksiyonun türevi her yerde pürüzsüz ve $[-0,25, 0]$ aralığında sınırlıdır.

### 2.3 Kalibre Edilmiş Çoklu Zaman Ölçeği Bantları
$\text{bias}_r \in \mathbb{R}^{512}$ yanlılık vektörü, dört adet 128 boyutlu banda ayrılmıştır:
1. **Bant 0 (Hızlı, $0 \dots 127$):** $\text{bias}_r = +1,50 \implies a_0 \approx 0,1824 \implies t_{1/2} \approx 0,41 \text{ bayt}$.
2. **Bant 1 (Orta, $128 \dots 255$):** $\text{bias}_r = -0,50 \implies a_1 \approx 0,6225 \implies t_{1/2} \approx 1,46 \text{ bayt}$.
3. **Bant 2 (Yavaş, $256 \dots 383$):** $\text{bias}_r = -2,50 \implies a_2 \approx 0,9241 \implies t_{1/2} \approx 8,78 \text{ bayt}$.
4. **Bant 3 (Ultra Yavaş, $384 \dots 511$):** $\text{bias}_r = -8,00 \implies a_3 \approx 0,99966 \implies t_{1/2} \approx 2.098,5 \text{ bayt}$.

Bu yapı, modelin aynı anda karakter ikililerini, biçimbirimleri, sözdizimsel kalıpları ve tematik bağlamı öğrenmesini sağlar.

### 2.4 Artık Durum Otoyolu
Zamanda geriye doğru gradyan akışını kolaylaştırmak için duruma doğrusal artık bağlantı eklenmiştir:
$$s_{\text{hwy}, t} = s_t + \alpha \cdot s_{t-1}, \quad \alpha = 0,10$$

### 2.5 Kalibre Edilmiş Çıktı Projeksiyonu
Lojit değerleri LayerNorm sonrasında hesaplanır:
$$z_t = W_{\text{out}} \cdot \text{LayerNorm}(s_{\text{hwy}, t})$$
$W_{\text{out}}$ ağırlıkları $\frac{0,05}{\sqrt{D}}$ ölçeği ile ilklendirilerek lojit varyansı $\sigma^2 \le 0,15$ ile sınırlandırılmış ve mod çökmesi engellenmiştir.

### 2.6 Belge Sınırı Durum Sıfırlaması
`<DOC_RESET>` (bayt 258) simgesi görüldüğünde durum sıfırlanır:
$$s_t = \mathbf{0} \quad (x_t = 258 \text{ ise})$$
Böylece bağımsız belgeler arasında anlamsal karışma önlenir.

---

## 3. Parametre Doğrulaması

`ArchitectureRegistry.swift` içinde `pfrt1M_adaptive_v4` modeli olarak kayıtlıdır ve **tam olarak 1.332.108 eğitilebilir parametre** içermektedir.
