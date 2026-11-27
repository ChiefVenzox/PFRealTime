# PFRealTime — Gerçek Zamanlı Durumsal Sinir Motoru
## Sistem Mimarisi ve Teknik Şartnamesi

> **Diller / Languages:** [English](../en/ARCHITECTURE.md) | [Türkçe](ARCHITECTURE.md)

---

### 1. Yönetici Özeti ve Temel Felsefe

**PFRealTime**, birinci prensiplerle tasarlanmış deneysel, gerçek zamanlı ve durumsal bir yapay zeka akış motorudur. Karesel karmaşıklıktaki dikkat (attention) mekanizmaları hesaplanmadan önce tüm dizilerin yığınlanmasını (batching) ve tamponlanmasını gerektiren geleneksel istek tabanlı Büyük Dil Modellerinin (LLM) aksine, PFRealTime **sürekli çalışan bir sinirsel akış işlemcisi** olarak görev yapar.

Donanımsal ses sinyali işleme (DSP) hatlarından ve düşük gecikmeli etkileşimli girdi denetleyicilerinden (örneğin klavye kesme hatları) esinlenen sistem, gelen olayları dizi sonunu beklemeden **bayt seviyesinde artımsal (incremental) olarak** geldikleri anda işler. Sinirsel durum olay sınırları boyunca kalıcıdır; bu sayede geçmiş dizinin yeniden kodlanması veya her adımda büyüyen bir Anahtar-Değer (KV) önbelleği tutulması ihtiyacı tamamen ortadan kalkar.

#### Katı Türetilmemişlik Paradigması
- **Saf Swift 6 & MLX-Swift**: Tensör matematiği, otomatik türev ve GPU/Metal hızlandırması.
- **Harici Ağırlık veya Önceden Eğitilmiş Model Yok**: İstatistiki dağılımlarla (Xavier/He/ortogonal ilklendiriciler) sıfırdan oluşturulmuş parametreler.
- **Belirteçleyici (Tokenizer) Bağımsızlığı**: Açık kontrol kodları ile genişletilmiş 256 standart baytlık kelime haznesi üzerinden doğrudan bayt seviyesinde işleme ($V = 264$).
- **Büyüyen Bağlamlar Yerine Gerçek Yineleme**: Çıkarım sırasında zaman adımı başına $O(1)$ sınırlı kalıcı bellek.
- **Deterministik ve Kayıpsız**: Çift yönlü olay serileştirme ve akışkan UTF-8 durum makineleri.
- **Paralel Durum Hesaplama**: $O(1)$ gerçek zamanlı akıştan ödün vermeksizin eğitimde $O(\log T)$ ilişkisel önek tarama sağlayan doğrusal yineleme.

---

### 2. Temel Matematiksel Formalizasyon

Kavramsal operasyonel formül:
$$A[64\text{-bit}] + g = C$$
$$C[32+32\text{-bit}] + S \times T[64\text{-bit}] = E$$

öğrenilmiş sürekli temsillerle katı bir ayrık zamanlı dinamik sistem olarak tanımlanır.

#### 2.1 Değişken Tanımları
- $t \in \mathbb{N}$: Ayrık dizi adım indeksi.
- $A(t) \in [0, 2^{64}-1]$: Fiziksel varış zamanını temsil eden mikrosaniye veya nanosaniye cinsinden monoton zaman damgası.
- $g(t)$: Ham girdi sinyali (ham bayt, kontrol kodu, düzeltme işareti veya ses belirteci).
- $C(t) = \text{Pack32}(\text{type}, \text{value})$: 32-bit `InputType` ve 32-bit `InputValue` bileşenlerinden oluşan 64-bit paketlenmiş yük.
- $\Delta A(t) = A(t) - A(t-1) \ge 0$: Ardışık olaylar arasındaki geçen duvar saati süresi ($\Delta A(0) = 0$).
- $\tau(t) \in [0, 1]$: Normalize edilmiş, kararlı zamansal fark:
  $$\tau(t) = \tanh\left(\frac{\Delta A(t)}{\tau_0}\right) \quad \text{veya} \quad \log\left(1 + \frac{\Delta A(t)}{\tau_0}\right)$$
  burada $\tau_0 > 0$ yapılandırılabilir bir zaman ölçeğidir.
- $X(t) \in \mathbb{R}^{d_{\text{in}}}$: Olay belirteci kimliğini ve isteğe bağlı zamansal temsili birleştiren sürekli gömme (embedding) temsili:
  $$X(t) = \text{Embed}(C(t)) + \mathbb{I}_{\text{temporal}} \cdot W_{\text{time}} \cdot \phi(\Delta A(t))$$
- $S(t) \in \mathbb{R}^{d_s}$: $t$ anındaki kalıcı sinirsel durum vektörü.
- $T(t) \in \mathbb{R}^{V}$: Çıktı kelime haznesi üzerindeki logit dağılımı ($V = 256 + N_{\text{control}} = 264$).
- $E(t) \in \{0, \dots, V-1\}$: $\text{Softmax}(T(t) / \beta)$ dağılımından örneklenen ayrık bayt veya kontrol olayı.

#### 2.2 Ayrık Durum Geçiş Dinamikleri
Sistemde iki tamamlayıcı tekrarlayan mekanizma yer alır:

##### Seçenek A: Standart Mikro Kapılı Yineleme
$l \in \{1, \dots, L\}$ katmanı için:
1. **Girdi**: $h^{(0)}(t) = X(t)$.
2. **Zamansal Sönümleme**:
   $$\alpha^{(l)}(t) = \exp\left(-\text{softplus}(\lambda^{(l)}) \cdot \tau(t)\right) \in (0, 1]^{d_s}$$
   $$\tilde{S}^{(l)}(t-1) = \alpha^{(l)}(t) \odot S^{(l)}(t-1)$$
3. **Kapılı Durum Adayı ve Güncelleme**:
   $$u^{(l)}(t) = W_u^{(l)} h^{(l-1)}(t)$$
   $$r^{(l)}(t) = W_r^{(l)} \tilde{S}^{(l)}(t-1)$$
   $$g^{(l)}(t) = \sigma\left(W_g^{(l)} h^{(l-1)}(t) + U_g^{(l)} \tilde{S}^{(l)}(t-1) + b_g^{(l)}\right)$$
   $$c^{(l)}(t) = \tanh\left(u^{(l)}(t) + r^{(l)}(t) + b_s^{(l)}\right)$$
   $$S^{(l)}(t) = \left(1 - g^{(l)}(t)\right) \odot \tilde{S}^{(l)}(t-1) + g^{(l)}(t) \odot c^{(l)}(t)$$

##### Seçenek B: PFParallelState İlişkisel Doğrusal Yineleme
Eğitimdeki ardışık darboğazı çözmek için `PFParallelState` yinelemeyi yalnızca girdiye bağlı doğrusal afin dönüşüm olarak modeller:
$$a_t = \sigma(W_a x_t + b_a) \in (0, 1)^{d_s}, \quad b_t = W_b x_t + b_b \in \mathbb{R}^{d_s}$$
$$S_t = a_t \odot S_{t-1} + b_t$$
İlişkisel özellik $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$ sayesinde, dizi eğitimi paralel önek tarama ile $O(\log T)$ karmaşıklığında yürütülür. Doğrusal olmayan temsil gücü yinelemenin dışına yerleştirilmiştir:
$$Y_t = \text{GELU}(S_t) \odot \sigma(W_{\text{gate}} x_t + b_{\text{gate}})$$

---

### 3. Evrensel 128-Bit İkili Olay Protokolü

Sabit 16 baytlık (128-bit) ikili paket yapısı:
```text
 0                   1                   2                   3
 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       Timestamp (UInt64)                      |
|                           [Bit 0..63]                         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                       InputType (UInt32)                      |
|                           [Bit 0..31]                         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
|                      InputValue (UInt32)                      |
|                           [Bit 0..31]                         |
+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
Toplam genişlik = 16 bayt (128 bit)
```

Olay serileştirme yükü doğrudan **0.698 µs** olarak ölçülmüş olup saniyede 1.4 milyondan fazla olayın aktarımını destekler.

---

### 4. Belirteçsiz (Tokenizer-Free) Bayt Motoru

264 belirteçli kelime haznesi:
- `0...255`: Standart UTF-8 baytları.
- Belirteç `256`: `<PAD>`
- Belirteç `257`: `<EOS>` (Dizi Sınırı)
- Belirteç `258`: `<RESET>` (Durum Sıfırlama)
- Belirteç `259`: `<REVISION>` (Girdi Düzeltme / Backspace)
- Belirteç `260`: `<GENERATE>` (Yanıt Üretimini Başlat)
- Belirteç `261`: `<MASK>` (Maskeleme Belirteci)

Akışkan artımlı UTF-8 durum makinesi, çok baytlı Türkçe karakterleri (`ğ`, `ş`, `ı`, `ç`, `ö`, `ü`) ve emojileri parça parça tamponlayarak kayıpsız biçimde metne dönüştürür.

---

### 5. Bellek ve Hesaplama Karmaşıklığı Analizi

| Metrik | Standart Transformer | Doğrusal Dikkat / Mamba | **PFRealTime Motoru** |
| :--- | :--- | :--- | :--- |
| **Çıkarım Adım Süresi** | $O(N)$ (Bağlam uzunluğu) | $O(1)$ | **$O(1)$** |
| **Çıkarım Bellek Ayırma** | $O(N)$ (KV önbellek büyümesi) | $O(1)$ (Sabit durum) | **$O(1)$ (Sabit durum)** |
| **Dizi Eğitim Süresi** | $O(N^2)$ (Attention) | $O(N)$ | **$O(N)$ veya $O(\log N)$ paralel** |
| **Durum Bellek Ayak İzi** | Sürekli büyür | Sabit $(d_s \times L)$ | **Sabit: $L \times d_s \times 4$ bayt** |

`PFRT-Micro` modeli için ($L=2, d_s=96$) kalıcı bellek boyutu kesinlikle **768 bayttır**.

---

### 6. Model Ölçekleme Profilleri

| Profil Adı | Katman ($L$) | Gizli Boyut ($d_s$) | Gömme Boyutu ($d_{\text{in}}$) | Kayıtlı Parametre | Hedef Kullanım |
| :--- | :---:| :---:| :---:| :---:| :--- |
| **PFRT-Micro** | 2 | 192 | 128 | **106,632** | Hızlı doğrulama, uç cihaz, testler |
| **PFRT-1M** | 4 | 240 | 160 | **1,031,784** | Mikro-korpus dil öğrenimi |
| **PFRT-10M** | 8 | 560 | 384 | **10,321,640** | Çok dilli metin ve akış modelleme |
| **PFRT-50M** | 16 | 1280 | 768 | **~52M** | Derin zamansal modelleme |
| **PFRT-124M** | 24 | 1600 | 1024 | **~125M** | Gerçek zamanlı masaüstü asistanı |
| **PFRT-500M** | 32 | 2560 | 1536 | **~500M** | Yüksek kapasiteli diyalog zekası |
| **PFRT-1B** | 40 | 3584 | 2048 | **~1.03B** | İleri sentez ve karmaşık muhakeme |
