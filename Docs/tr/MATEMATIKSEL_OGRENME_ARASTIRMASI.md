# PFRealTime Matematiksel Öğrenme Araştırması

## 1. Araştırma Amacı

Geleneksel derin öğrenme, mimari verimsizlikleri telafi etmek için kaba kuvvet parametre ölçeklemesine dayanmaktadır. Bu araştırmanın amacı, **parametre başına öğrenme verimliliği** için sağlam bir matematiksel temel oluşturmaktır. Çalışma özellikle şu alanlara odaklanır:
1. Çoklu zaman ölçeği zamansal bellek sönümleme dinamikleri.
2. Sürekli öğrenme altında sinaptik konsolidasyon ve koruma.
3. Tahmin entropisi yoluyla bilgi-kuramsal hesaplama yönlendirmesi.
4. Apple Silicon Metal GPU'larında optimizatör durum tensörlerinin sayısal olarak kararlı blok kuantizasyonu.

Sunulan tüm matematiksel formülasyonlar, yerel Swift 6 ve MLX-Swift kod tabanında doğrudan uygulanmıştır.

---

## 2. Çok Zaman Ölçekli Yinelemeli Dinamikler

### 2.1 Gradyan Kaybolması ve Bellek Üzerine Yazma Sorunu
$s(t) = f(W x(t) + U s(t-1))$ tarafından yönetilen standart yinelemeli mimarilerde, $\|U\| < 1$ olduğunda durum jakobiyeninin özdeğerleri $\frac{\partial s(t)}{\partial s(0)} = \prod_{k=1}^t U^\top$ sıfıra, $\|U\| > 1$ olduğunda ise sonsuza ıraksar.

Ayrıca, koruyucu bir yazma kapısı bulunmadığında, çevresel bayt gürültüsü mevcut bellek durumunun üzerine kontrolsüzce yazar:
$$\Delta s(t) = b(x(t)) - s(t-1)$$

### 2.2 Sürekli Softplus Tutma Parametrizasyonu
Sıfırdaki gradyan tekilliğini önlerken kesin stabiliteyi ($0 < a(t) < 1$) garanti etmek için [PFAdaptiveStateV4.swift](../../Sources/PFNeural/PFAdaptiveStateV4.swift) sürekli softplus parametrizasyonunu kullanır:
$$a_k(t) = \exp(-\text{softplus}(r_k(t))) = \exp\left(-\ln(1 + e^{r_k(t)})\right) = \frac{1}{1 + e^{r_k(t)}} = \sigma(-r_k(t))$$
Burada $r_k(t) = W_{r,k} x(t) + b_{r,k}$.

### 2.3 Kalibre Edilmiş Zaman Ölçeği Bantları
Eğitilebilir $b_r$ yanlılık vektörü dört ayrık zamansal banda bölünmüştür:
1. **Hızlı Bant ($k \in [0, D/4)$):** $b_r = +1.50 \implies a \approx 0.1824 \implies t_{1/2} = \frac{\ln(0.5)}{\ln(0.1824)} \approx 0.407 \text{ bayt}$.
2. **Orta Bant ($k \in [D/4, D/2)$):** $b_r = -0.50 \implies a \approx 0.6225 \implies t_{1/2} \approx 1.463 \text{ bayt}$.
3. **Yavaş Bant ($k \in [D/2, 3D/4)$):** $b_r = -2.50 \implies a \approx 0.9241 \implies t_{1/2} \approx 8.784 \text{ bayt}$.
4. **Ultra Yavaş Bant ($k \in [3D/4, D)$):** $b_r = -8.00 \implies a \approx 0.99966 \implies t_{1/2} \approx 2098.5 \text{ bayt}$.

Bu ayrım, alt düzey karakter geçişlerinin uzun vadeli sözdizimsel ve tematik durum bileşenlerini ezmesini engeller.

---

## 3. Sinaptik Konsolidasyon ve Elastik Ağırlık Konsolidasyonu (EWC)

### 3.1 Katastrofik Unutma Olgusu
Yapay sinir ağları sırayla A Görevi ($\mathcal{D}_A$) ve ardından B Görevi ($\mathcal{D}_B$) üzerinde eğitildiğinde, standart gradyan inişi yalnızca mevcut görevi minimize eder:
$$\theta^* = \arg\min_\theta \mathcal{L}_B(\theta)$$
Bu süreç, $\mathcal{L}_A(\theta) \le \epsilon$ koşulunu sağlayan parametre uzayı yapılandırmasını yok eder.

### 3.2 Köşegen Ampirik Fisher Bilgi Formülasyonu
Bayesyen perspektifte, A Görevi sonrasındaki parametre sonsal dağılımı Taylor açılımı ile yaklaşıklanır:
$$\ln p(\mathcal{D}_A | \theta) \approx \ln p(\mathcal{D}_A | \theta_A^*) + \frac{1}{2} (\theta - \theta_A^*)^\top \mathcal{H}_A (\theta - \theta_A^*)$$
Hessian matrisi, Fisher Bilgi Matrisi ile temsil edilir:
$$F = \mathbb{E}_{x \sim \mathcal{D}_A} \left[ \nabla_\theta \ln p(x|\theta) \nabla_\theta \ln p(x|\theta)^\top \right]$$
[PFNeuralPlasticityEngine.swift](../../Sources/PFTraining/PFNeuralPlasticityEngine.swift) içinde köşegen ampirik Fisher tahmini kullanılır:
$$F_i = \frac{1}{M} \sum_{m=1}^M \left( \frac{\partial \mathcal{L}(x_m; \theta)}{\partial \theta_i} \right)^2$$
Yeni görevler sırasındaki toplam kayıp fonksiyonu:
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{görev}}(\theta) + \frac{\lambda_{\text{EWC}}}{2} \sum_i F_i (\theta_i - \theta_{A,i}^*)^2$$

---

## 4. Tahmin Entropisi ile Dinamik Hiyerarşik Yönlendirme

$V = 264$ bayt kelime dağarcığı için $k$. aşamadaki tahmin olasılık dağılımı $p^{(k)}$ üzerinden Shannon entropisi:
$$\mathcal{H}(p^{(k)}) = -\sum_{v=1}^{V} p_v^{(k)} \ln(p_v^{(k)})$$
Entropi $\mathcal{H}(p^{(k)}) \le \tau_{\text{exit}}$ ($1.20$ nat) eşiğinin altına indiğinde, model mevcut bayt tahmininde yüksek kesinliğe ulaşmış demektir. Bu durumda daha derin katmanların çalıştırılması atlanarak doğrudan çıkış üretilir ve GPU hesaplama süresi korunur.
