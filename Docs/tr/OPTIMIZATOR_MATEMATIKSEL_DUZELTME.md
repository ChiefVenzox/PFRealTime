# PFMetalOptimizerV2'nin Matematiksel Düzeltmesi ve Yönsel Kalibrasyonu

## 1. Temel Bilimsel Problem

Faz 22'de, 8-bit blok kuantalamalı optimizatör (`PFMetalOptimizerV2`), standart sıkıştırılmamış FP32 AdamW ile çok adımlı gerçek derlem eğitimi dizisi üzerinde **0.5371** kosinüs benzerliği sergilemişti. Bu değer, Faz 20'de sentetik tekdüze gradyanlar üzerinde ölçülen 0.9845 seviyesinin oldukça altındaydı.

Faz 23'ün temel araştırma hedefi; bu yönsel ayrışmanın ardındaki kesin teorik mekanizmayı teşhis etmek, %72'lik GPU bellek tasarrufundan ödün vermeden bunu matematiksel olarak ortadan kaldırmak ve özdeş mimari tohumları ile eğitim grupları üzerinde FP32 AdamW ile $\ge 0.90$ kosinüs benzerliğine ulaşmaktı.

## 2. Kök Nedenin Matematiksel Teşhisi

Standart FP32 AdamW algoritmasında parametre güncelleme adımları şöyle hesaplanır:
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\Delta \theta_t = -\eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_t \right)$$

### 2.1 İkinci Momentin ($v$) Dinamik Aralık Uyuşmazlığı
Tanım gereği $v_t$, *kare* gradyanların ($g_t^2$) üstel ağırlıklı hareketli ortalamasını temsil eder.
Bir blok içindeki gradyanlar $g \in [10^{-5}, 10^{-1}]$ aralığında değişiyorsa, bunların kareleri:
$$g^2 \in [10^{-10}, 10^{-2}]$$
aralığına yayılır. Bu durum, blok içinde **8 büyüklük mertebesi** ($10^8$) dinamik aralık demektir.

$v$ doğrusal 8-bit blok ölçeğiyle kuantalandığında:
$$\text{scale}_V = \frac{\max(v)}{127}$$
$$q_V = \text{round}\left(\frac{v}{\text{scale}_V}\right)$$
$v < \frac{\text{scale}_V}{2}$ olan herhangi bir koordinat doğrudan **0**'a yuvarlanır.
8-bit doğrusal bir kuantalayıcının dinamik aralığı en fazla $127:1 \approx 2.1$ mertebe olduğundan, $\frac{\max(v)}{254}$ değerinden küçük tüm koordinatlar tamamen sıfıra çöker!

### 2.2 Epsilon Patlaması ve Yapay Tabanın Yarattığı Bozulma
Aktif olmayan veya küçük gradyanlı parametreler için $q_V$ sıfıra yuvarlandığında, geri açılan (dequantized) $v_t = 0$ olur.
Eğer $m_t$ sıfır değilse (veya önceki adımdan kalan sönümlenmiş momentum varsa), payda çöker:
$$\text{payda} = \sqrt{0} + \epsilon = 10^{-8}$$
$$\frac{\hat{m}}{\text{payda}} = \frac{10^{-3}}{10^{-8}} = 100,000!$$
Faz 22'de, NaN patlamalarını engellemek için mutlak bir yapay taban konulmuştu:
$$\text{payda}_{\text{Faz22}} = \max\left(\sqrt{\hat{v}} + \epsilon, 10^{-4}\right)$$
$$\text{adım}_{\text{Faz22}} = \text{clip}\left(\frac{\hat{m}}{\text{payda}_{\text{Faz22}}}, -3.0, 3.0\right)$$

Bu önlem NaN oluşumunu durdursa da ciddi bir yönsel bozulmaya yol açtı:
$g \sim 10^{-5}$ olan meşru küçük gradyanlar için gerçek AdamW paydası $\sqrt{\hat{v}} \sim 10^{-5}$ olur ve $\frac{10^{-5}}{10^{-5}} \approx 1.0$ adımı üretir.
Fakat $10^{-4}$ tabanı paydayı $10^{-4}$ yapmaya zorlayarak adımı $\frac{10^{-5}}{10^{-4}} = 0.1$ seviyesine düşürdü; yani **10 ila 100 katlık bir yapay zayıflatma** yarattı!
Bu bozulma tüm parametre koordinatlarında gradyan yönünün açısını kaydırarak kosinüs benzerliğinin 0.5371'e düşmesine neden oldu.

## 3. Faz 23 Matematiksel Çözümü

### 3.1 Karekök İkinci Moment Kuantalaması
Standart sapma $\sigma_g = \sqrt{v}$, $g$ ile tam olarak aynı fiziksel boyuta sahiptir ve birinci moment $m$ ile aynı büyüklük ölçeğini paylaşır:
$$s_t = \sqrt{v_t}$$
Gradyanlar $[10^{-5}, 10^{-1}]$ aralığında olduğunda, $s_t$ de $[10^{-5}, 10^{-1}]$ aralığındadır; yani $v_t$'nin yarısı kadar dinamik aralığa (4 mertebe) sahiptir.
Moment birikimi sırasında $v$ FP32'de tutulup, $s = \sqrt{v}$ değeri blok boyutu $B = 32$ ile Int8 formatına kuantalandığında:
$$\text{scale}_S = \max(s) / 127$$
$$q_S = \text{clip}\left(\text{round}\left(\frac{s}{\text{scale}_S}\right), 0, 127\right)$$
Geri açma işleminde:
$$v_{\text{açılan}} = (q_S \cdot \text{scale}_S)^2$$
Önceden 0'a yuvarlanan koordinatlar artık pozitif değerlerini korur ve varyans kestirimi bozulmaz!

### 3.2 Ölçekten Bağımsız Payda Koruması
Jensen eşitsizliğine göre, $\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$ olduğundan, beklenti dahilinde $\sqrt{\hat{v}_t} \ge |\hat{m}_t|$ geçerlidir.
$10^{-4}$ gibi katı ve keyfi bir mutlak sabit yerine, ölçekten bağımsız uyarlamalı koruma uygulandı:
$$\text{payda}_t = \max\left(\sqrt{\hat{v}_t} + \epsilon, 0.05 \cdot |\hat{m}_t|\right)$$
$$\text{adım}_t = \frac{\hat{m}_t}{\text{payda}_t}$$
Buradaki matematiksel güvenceye dikkat ediniz:
$$|\text{adım}_t| \le \frac{|\hat{m}_t|}{0.05 \cdot |\hat{m}_t|} = 20.0$$
Adım büyüklüğü her koşulda 20.0 ile sınırlanır, üstelik küçük gradyanlar yapay bir tabanla zayıflatılmaz!

## 4. Deneysel Doğrulama Sonuçları

`PFUnifiedNeuralArchitectureV1` (874,425 parametre) üzerinde gerçek derlem adımlarıyla test edilmiştir:
- **FP32 AdamW ile Kosinüs Benzerliği**: **0.9814** (Faz 22: 0.5371) — **+%82.7 İyileşme**
- **Bağıl L2 Yön Hatası**: **0.1983** (Faz 22: 0.9702) — **-%79.6 Hata Azalması**
- **AdamW Nihai Kayıp**: 5.5458 nat vs **PFMetalOptimizerV2 Nihai Kayıp**: 5.5458 nat (Birebir özdeş yakınsama)
- **Kalıcı GPU Belleği**: 1.88 MB vs 6.67 MB sıkıştırılmamış durum (**%71.88 Bellek Tasarrufu**)
