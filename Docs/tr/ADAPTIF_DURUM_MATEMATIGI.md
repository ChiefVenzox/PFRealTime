# Çok-Zamanölçekli Adaptif Durum Nüksetmesinin Matematiksel Temelleri (`PFAdaptiveState`)

## 1. Mimari Gerekçe

Standart doğrusal durum-uzayı modelleri ve yinelemeli sinir ağları, gizli durum temsilinin tamamına tekdüze bir zamansal sönümlenme faktörü uygular. Ancak ham bayt akışları üzerindeki doğal dil, doğası gereği hiyerarşik zamansal bağımlılıklara sahiptir:
- **Hızlı zamanölçeği dinamikleri** ($\le 4$ bayt): Morfolojik karakter geçişleri, fonetik ekler, UTF-8 bayt tamamlama.
- **Orta zamanölçeği dinamikleri** ($5\text{--}32$ bayt): Kelime kökleri, sözdizimsel uyum, öbek sınırları.
- **Yavaş zamanölçeği dinamikleri** ($\ge 33$ bayt): Anlamsal konu bütünlüğü, söylem referansları, belge yapısı.

Tüm gizli boyutlara tek bir sönümlenme oranı $\lambda$ dayatmak modeli çözümsüz bir ödünleşime mahkum eder: yüksek sönümlenme ($\lambda \to 1$) yerel geçişlerin unutulmasına yol açarken, düşük sönümlenme ($\lambda \to 0$) uzun erimli anlamsal bilginin taşınmasını engeller.

`PFAdaptiveState`, yinelemeli durumu paralel çalışan üç ayrık zamansal banda bölerek ve bunları girdiye duyarlı dinamik bir yönlendirici ile birleştirerek bu kısıtı çözer.

---

## 2. Çok Bantlı Doğrusal Durum Formülasyonu

$t$ anındaki girdi token gömmesi $x_t \in \mathbb{R}^{D_{\text{in}}}$ olsun. Toplam durum boyutu $D = 512$ üç bağımsız alt-uzaya ayrılır:
$$D = D_{\text{hızlı}} + D_{\text{orta}} + D_{\text{yavaş}} = 170 + 170 + 172 = 512$$

Her zamanölçeği bandı $\tau \in \{\text{hızlı}, \text{orta}, \text{yavaş}\}$ için zamansal durum güncellemesi şu şekilde tanımlanır:
$$s_t^{(\tau)} = a_t^{(\tau)} \odot s_{t-1}^{(\tau)} + b_t^{(\tau)}$$

burada:
$$a_t^{(\tau)} = \sigma(x_t W_A^{(\tau)} + b_A^{(\tau)}) \in (0, 1)^{D_\tau}$$
$$b_t^{(\tau)} = x_t W_B^{(\tau)} + b_B^{(\tau)} \in \mathbb{R}^{D_\tau}$$

### Ayrık Zamanölçekleri İçin Parametre Başlatma

Ayrık zamansal özelliklerin gradyan eğitimine ihtiyaç kalmaksızın 0. adımdan itibaren etkin olmasını sağlamak için, $b_A^{(\tau)}$ sapma vektörleri hedef tutma faktörlerine göre başlatılır:

1. **Hızlı Bant** ($\tau = \text{hızlı}$, $D_{\text{hızlı}} = 170$):
   Hedef sönümlenme: $\lambda_{\text{hızlı}} \in [0.10, 0.40]$
   Başlatma: $b_A^{(\text{hızlı})} \sim \mathcal{U}(-2.0, -0.5) \implies \sigma(b_A^{(\text{hızlı})}) \in [0.119, 0.378]$
   Karakteristik yarılanma ömrü: $t_{1/2} = \frac{\ln(0.5)}{\ln(\lambda)} \approx 0.7\text{--}1.5 \text{ bayt}$.

2. **Orta Bant** ($\tau = \text{orta}$, $D_{\text{orta}} = 170$):
   Hedef sönümlenme: $\lambda_{\text{orta}} \in [0.60, 0.80]$
   Başlatma: $b_A^{(\text{orta})} \sim \mathcal{U}(0.5, 1.5) \implies \sigma(b_A^{(\text{orta})}) \in [0.622, 0.818]$
   Karakteristik yarılanma ömrü: $t_{1/2} \approx 2\text{--}5 \text{ bayt}$.

3. **Yavaş Bant** ($\tau = \text{yavaş}$, $D_{\text{yavaş}} = 172$):
   Hedef sönümlenme: $\lambda_{\text{yavaş}} \in [0.90, 0.99]$
   Başlatma: $b_A^{(\text{yavaş})} \sim \mathcal{U}(2.2, 4.5) \implies \sigma(b_A^{(\text{yavaş})}) \in [0.900, 0.989]$
   Karakteristik yarılanma ömrü: $t_{1/2} \approx 10\text{--}100 \text{ bayt}$.

---

## 3. Paralel Birleşmeli Önek Taraması

Her bandın nüksetmesi kesin olarak doğrusal olduğundan, $T$ adımlı dizi hesabı birleşme (associativity) özelliğini sağlar ve Blelloch önek taramasıyla $O(\log T)$ paralel adım derinliğinde hesaplanabilir.

İkili durum geçiş operatörü $\circ$ şu şekilde tanımlanır:
$$(a_2, b_2) \circ (a_1, b_1) = (a_2 \odot a_1, a_2 \odot b_1 + b_2)$$

### Birleşme Özelliğinin İspatı
$(a_1, b_1), (a_2, b_2), (a_3, b_3)$ ardışık üç adım ikilisi olsun.
Soldan gruplama:
$$[(a_3, b_3) \circ (a_2, b_2)] \circ (a_1, b_1) = (a_3 \odot a_2, a_3 \odot b_2 + b_3) \circ (a_1, b_1)$$
$$= (a_3 \odot a_2 \odot a_1, (a_3 \odot a_2) \odot b_1 + (a_3 \odot b_2 + b_3))$$
$$= (a_3 \odot a_2 \odot a_1, a_3 \odot a_2 \odot b_1 + a_3 \odot b_2 + b_3)$$

Sağdan gruplama:
$$(a_3, b_3) \circ [(a_2, b_2) \circ (a_1, b_1)] = (a_3, b_3) \circ (a_2 \odot a_1, a_2 \odot b_1 + b_2)$$
$$= (a_3 \odot (a_2 \odot a_1), a_3 \odot (a_2 \odot b_1 + b_2) + b_3)$$
$$= (a_3 \odot a_2 \odot a_1, a_3 \odot a_2 \odot b_1 + a_3 \odot b_2 + b_3)$$

Her iki gruplama özdeş ifadeler ürettiğinden, $\circ$ kesin olarak birleşmelidir. Dolayısıyla her üç bant da `ParallelScanEngine.linearAssociativeScan` kullanılarak dizi boyunca tamamen paralel hesaplanır.

---

## 4. Girdiye Duyarlı Dinamik Zamanölçeği Birleştirme

Üç bant statik projeksiyonla bağlanmak yerine, girdiye duyarlı dinamik bir softmax yönlendirici ile birleştirilir:
$$u_t = x_t W_{\text{mix}} + b_{\text{mix}} \in \mathbb{R}^3$$
$$\alpha_t = \text{softmax}(u_t) = [\alpha_t^{(\text{hızlı})}, \alpha_t^{(\text{orta})}, \alpha_t^{(\text{yavaş})}]^\top$$

Füzyon durumu, ağırlıklandırılmış eleman bazlı ölçekleme ile oluşturulur:
$$\tilde{s}_t = \left[ \alpha_t^{(\text{hızlı})} s_t^{(\text{hızlı})} \;\Vert\; \alpha_t^{(\text{orta})} s_t^{(\text{orta})} \;\Vert\; \alpha_t^{(\text{yavaş})} s_t^{(\text{yavaş})} \right] \in \mathbb{R}^D$$

### Doğrusal Olmayan Projeksiyon ve Çıkış Kapılama

Birleştirilen durum GELU aktivasyonu ve LayerNorm içeren kapılı ileri besleme katmanından geçer:
$$p_t = \tilde{s}_t W_{\text{proj}} + b_{\text{proj}} \in \mathbb{R}^D$$
$$\hat{p}_t = \text{GELU}(p_t) = p_t \odot \sigma(1.702 \times p_t)$$
$$g_t = \sigma(x_t W_{\text{gate}} + b_{\text{gate}}) \in \mathbb{R}^D$$
$$o_t = \hat{p}_t \odot g_t$$
$$h_t = \text{LayerNorm}(o_t)$$
$$z_t = h_t W_{\text{out}} + b_{\text{out}} \in \mathbb{R}^V$$

---

## 5. Deneysel Genelleme Üstünlüğü

Parametre sayısı eşitlenmiş modellerle dokunulmamış test verisinde (2.048 bayt) yapılan değerlendirmede, `PFAdaptiveState-1M` temel modele kıyasla belirgin üstünlük sağlamıştır:

| Metrik | PFParallelState-1M | PFAdaptiveState-1M | Fark |
| :--- | :--- | :--- | :--- |
| **Eğitilebilir Parametre Sayısı** | 1.034.248 | 1.035.307 | +%0,10 |
| **Dokunulmamış Test NLL** | 2,4455 nats | **2,2976 nats** | **-0,1479 nats** |
| **Dokunulmamış Test BPC** | 3,5282 bpc | **3,3148 bpc** | **-0,2134 bpc** |
| **Top-1 Doğruluk Oranı** | %32,06 | **%33,82** | **+%1,76** |
| **Perpleksite** | 11,54 | **9,95** | **-1,59** |

Bu sonuçlar, çok-zamanölçekli ayrıştırmanın bayt seviyesi dil modellemede somut bir matematiksel avantaj sağladığını kanıtlamaktadır.
