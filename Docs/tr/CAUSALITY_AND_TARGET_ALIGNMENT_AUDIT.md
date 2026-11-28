# Nedensellik ve Hedef Hizalama Bilimsel Denetimi

## 1. Önek Tarama Nedenselliğinin Matematiksel Temeli

Öz-bağlanımlı (autoregressive) dizi modellemesinde nedensellik kuralı; $t$ anındaki model tahmininin ($\hat{y}_t$), kesinlikle geçmiş girdilere ($x_0, x_1, \dots, x_t$) dayanmasını ve gelecekteki herhangi bir $x_{t+k}$ ($k \ge 1$) girdisi hakkında hiçbir bilgi içermemesini zorunlu kılar:

$$\frac{\partial \hat{y}_t}{\partial x_{t+k}} = 0 \quad \forall k > 0$$

PFRealTime mimarisindeki `PFParallelState` bloğunda doğrusal özyinelemeli durum geçişi şu denklemle tanımlanır:

$$S(t) = a(t) \odot S(t-1) + b(t)$$

Burada:
- $a(t) = \sigma(W_a x(t) + b_a) \in (0, 1)$, girdiye bağlı durum koruma faktörüdür.
- $b(t) = W_b x(t) + b_b \in \mathbb{R}^{D_{durum}}$, yeni girdi enjeksiyon vektörüdür.

$(a(t), b(t))$ ikilisi, gelecekteki belirteçlere veya durumlara başvurulmaksızın yalnızca $x(t)$ üzerinden noktasal olarak hesaplandığından, aşağıdaki birleşmeli tarama işleci:

$$(a_2, b_2) \circ (a_1, b_1) = (a_2 \odot a_1, a_2 \odot b_1 + b_2)$$

kesinlikle soldan sağa doğru bir önek tarama (prefix scan) olarak işler. Logaritmik ağaç indirgemelerinde (Blelloch algoritması) her $i$ düğümü yalnızca $i - 2^s$ konumundaki geçmiş düğümlerden bilgi toplar; hiçbir zaman $i + 2^s$ konumundaki gelecek düğümlerden bilgi almaz.

---

## 2. Apple Silicon Metal GPU Üzerinde Deneysel Doğrulama

Metal çekirdek yürütmesinin, paylaşılan bellek alanlarının ve autograd çizgesinin nedenselliği eksiksiz koruduğunu belgelemek amacıyla dört bağımsız test yürütülmüştür:

### Test 1: Gelecek Belirteç Bozunum Değişmezliği (Perturbation Invariance)
- Dizi uzunluğu: $T = 32$. Kesme anı: $t = 12$. Gelecek bozunum indisi: $k = 20$.
- Girdi dizisi $X$, yalnızca 20. indisteki bayt değiştirilerek $X'$ haline getirilmiştir.
- **Sonuç**:
  $$\max_{0 \le \tau \le 12} \|\text{logits}_\tau(X) - \text{logits}_\tau(X')\|_\infty = 0,000000$$
  20. indisteki logit değerleri $> 0,01$ oranında değişirken, geçmişe yönelik sızıntı tam olarak sıfırdır.

### Test 2: Dört Yollu Yürütme Denkliği (Four-Way Path Equivalence)
Aynı ağırlıklar ve girdiler üzerinde dört farklı yürütme mekanizması test edilmiştir:
1. `forwardParallelScan`: Metal GPU üzerinde logaritmik birleşmeli paralel önek tarama.
2. `forwardSequential`: Zaman adımları üzerinde sıralı döngüsel hesaplama.
3. `step(token:previousState:)`: Bayt bayt gerçek zamanlı tek adımlı çıkarım.
4. `Teacher-Forcing Unrolling`: Sıralı tek adımlı öğretmen zorlaması.

**Sayısal Metrikler**:
- Yol A ve Yol B Karşılaştırması (Paralel ve Sıralı Yığın):
  - Maksimum mutlak fark: $1,29 \times 10^{-4}$ ($< 5,0 \times 10^{-4}$).
  - Bağıl $L_2$ hatası: $6,74 \times 10^{-5}$ ($< 2,0 \times 10^{-4}$).
- Yol A ve Yol C Karşılaştırması (Paralel Yığın ve Tek Adımlı Akış):
  - Maksimum mutlak logit farkı: $3,66 \times 10^{-3}$ ($< 5,0 \times 10^{-3}$).
  - Bağıl $L_2$ hatası: $6,74 \times 10^{-4}$ ($< 1,0 \times 10^{-3}$).
  - Nihai durum vektörü farkı: $6,51 \times 10^{-4}$ ($< 1,0 \times 10^{-3}$).

Toplu GEMM ağaç indirgemesi ile tek adımlı GEMV Horner hesaplaması arasındaki $3,66 \times 10^{-3}$ seviyesindeki fark; Metal SIMD şeritlerindeki 32-bit kayan nokta toplama sırası değişiminden kaynaklanmakta olup fiziksel sayısal toleranslar dahilindedir.

### Test 3: Gradyan Nedenselliği
Kısmi dizi kaybı $\mathcal{L}_{\le t}$ üzerinden geriye yayılım hesaplandığında; gelecekteki girdilere ve parametrelere yönelik gradyanların sıfır olduğu kanıtlanmıştır: $\nabla_{x_{t+k}} \mathcal{L}_{\le t} \equiv 0$.

### Test 4: Hedef Hizalama Kaydırması
Eğitim döngüsünün $X[0 \dots T-1]$ girdisini kesin olarak $Y[0 \dots T-1] = X[1 \dots T]$ hedefine eşlediği, böylece $t$ adımının kendisini değil daima bir sonraki $x_{t+1}$ baytını tahmin ettiği teyit edilmiştir.

---

## 3. Aşama 12 Bilimsel Tutarsızlığının Kök Neden Analizi ve Çözümü

Aşama 12'de modeller olağanüstü düşük doğrulama kayıpları (1M için 0,0958, 10M için 0,1124) raporlamış olmasına rağmen, serbest dil üretiminde parçalanmış ve bağlamsız çıktılar gözlemlenmiştir.

### Tanısal İnceleme:
1. **Külliyat Fazlalığı**: `Datasets/controlled_10mb.txt` ve önceki veri kümelerinde sentetik cümleler, 20 sabit şablonun sürekli tekrarlanmasıyla üretilmişti.
2. **Bölümleme Sızıntısı**: `DatasetEngine`, doküman sınırlarını ayrıştırmaksızın doğrusal pencereleme yaptığı için, aynı cümle şablonları hem eğitim hem de doğrulama kümesine sızmıştır.
3. **Ezberleme ve Genelleme Ayrımı**: 1M ve 10M modelleri bu şablonları kolayca ezberlemiş ve kaybı sıfıra yaklaştırmıştır. Ancak açık uçlu ve şablon dışı bir istem verildiğinde model dağılım dışı kalmıştır.

### Mimari Düzeltme:
- Doküman düzeyinde sınırlandırılmış (`<|doc|>` etiketli) bağımsız doğal dil külliyatı inşa edilmiştir.
- Eğitim kümesinden tamamen yalıtılmış kilitli test kümesi (`Datasets/natural_test_locked.txt`) oluşturulmuştur.
- Katı özetleme (SHA-256) ve ayrık veri bölümlemesiyle, doğrulama kaybının sentetik şablon ezberini değil gerçek dil edinimini ölçmesi sağlanmıştır.
