# Birleşik Uyarlanabilir Durum Makinesinin Matematiksel Temelleri (PFUnifiedState)

> **Languages / Diller:** [English](../en/UNIFIED_STATE_MATHEMATICS.md) | [Türkçe](UNIFIED_STATE_MATHEMATICS.md)

**Mimari:** `PFUnifiedState`  
**Aşama:** Aşama 10  
**Yazarlar:** PFRealTime Sinirsel Zeka Araştırma Grubu  
**Tarih:** 27 Kasım 2026  

---

## 1. Üst Düzey Matematiksel İşlem Hattı

`PFUnifiedState` mimarisi; öğrenilmiş hiyerarşik veri gösterimini, dinamik koşullu uzman yönlendirmesini, paralel ilişkisel durum hesaplamasını ve seçici kalıcı sinirsel belleği kesintisiz ve kesinlikle nedensel (causal) bir matematiksel durum dizisinde birleştirir:

$$e_t \xrightarrow{} x_t \xrightarrow{} (b_t, m_t) \xrightarrow{} r_t, k^* \xrightarrow{} s_t \xrightarrow{} (w_t, M_t) \xrightarrow{} \hat{y}_t$$

Burada:
1. $e_t = (v_t, \tau_t, \text{flags}_t) \in \mathcal{E}$, 128-bit gelen olayı temsil eder.
2. $x_t \in \mathbb{R}^{d_{byte}}$, $v_t \in \{0, \dots, 263\}$ belirtecinin yoğun bayt gömmesidir.
3. $b_t \in (0, 1)$ dinamik sınır olasılığı ve $m_t \in \mathbb{R}^{d_{macro}}$ makro durum temsilidir.
4. $r_t \in \mathbb{R}^K$ ve $k^* = \arg\max_k r_{t,k}$, Top-1 uyarlanabilir uzman seçimini belirler.
5. $s_t \in \mathbb{R}^{d_{state}}$, önek taraması (prefix scan) ile hesaplanan hızlı paralel ilişkisel durumdur.
6. $w_t \in (0, 1)^{d_{mem}}$ ve $M_t \in \mathbb{R}^{d_{mem}}$, seçici kalıcı sinirsel bellek durumudur.
7. $\hat{y}_t \in \mathbb{R}^{264}$, sonraki bayt tahmin olasılık dağılımı (logit) çıktısıdır.

---

## 2. Katman Katman Durum Geçiş Denklemleri

### 2.1. Öğrenilmiş Hiyerarşik Gösterim (PFAdaptiveRepresentation)
Bayt gömme vektörü $x_t = W_{emb}[v_t]$, ardışık bir bayt hücresini ve nedensel dinamik sınır tespit ediciyi besler:

$$\tilde{h}_t^{byte} = \tanh(W_x x_t + U_x h_{t-1}^{byte} + \beta_x)$$
$$b_t = \sigma(W_{bound} x_t + U_{bound} h_{t-1}^{byte} + \beta_{bound})$$

Sürekli makro durum $m_t$, sınır olasılığı $b_t$'nin bir fonksiyonu olarak dinamik şekilde güncellenir:

$$m_t = (1 - b_t) \odot m_{t-1} + b_t \odot \tanh(W_m \tilde{h}_t^{byte} + U_m m_{t-1} + \beta_m)$$

$b_t \to 0$ olduğunda makro durum değişmeden korunur ($m_t \approx m_{t-1}$); $b_t \to 1$ olduğunda (sözcük veya ek sınırı keşfedildiğinde) makro durum aktif semantik güncellemeye tabi tutulur.

### 2.2. Türevlenebilir Top-1 Uyarlanabilir Yönlendirme (PFAdaptiveCompute)
Ortak durum öznitelikleri $z_t = [x_t; m_t] \in \mathbb{R}^{d_{byte} + d_{macro}}$ kullanılarak uzman logitleri hesaplanır:

$$r_t = W_{router} z_t + \beta_{router} \in \mathbb{R}^K$$
$$P_t = \text{softmax}(r_t)$$
$$k^* = \arg\max_{k \in \{1, \dots, K\}} r_{t,k}$$

Eğitim sırasında uzmanların dengeli yük dağılımını sağlamak ve yönlendiricinin tek bir uzmana çökmesini (router collapse) önlemek amacıyla amaç fonksiyonuna yardımcı yük dengeleme kaybı $\mathcal{L}_{aux}$ eklenir:

$$\mathcal{L}_{aux} = \alpha_{aux} \cdot K \sum_{k=1}^K f_k \cdot \bar{P}_k$$

Burada $f_k = \frac{1}{T} \sum_{t=1}^T \mathbb{I}(k^* = k)$ ampirik yönlendirme oranı ve $\bar{P}_k = \frac{1}{T} \sum_{t=1}^T P_{t,k}$ uzman $k$'ye atanan ortalama yumuşak olasılıktır.

### 2.3. Paralel İlişkisel Durum Taraması (PFParallelState)
Yönlendirilen uzman sinyali $u_t = E_{k^*}(z_t)$, sürekli bir doğrusal durum yinelemesini sürdürür:

$$s_t = A_t \odot s_{t-1} + B_t \odot u_t$$

Burada sönümlenme geçidi $A_t = \sigma(W_a u_t + \beta_a) \in (0, 1)^{d}$ ve girdi projeksiyonu $B_t = \tanh(W_b u_t + \beta_b)$ şeklindedir.

#### İlişkisel İkili İşleç:
Herhangi iki afin operatör $(A_i, B_i u_i)$ dizisi için birleşim işleci $\bullet$ şu şekilde tanımlanır:

$$(A_j, b_j) \bullet (A_i, b_i) = (A_j \odot A_i, A_j \odot b_i + b_j)$$

$\bullet$ işleci birleşme özelliğini (associativity) sağladığı için:
$$((A_k, b_k) \bullet (A_j, b_j)) \bullet (A_i, b_i) = (A_k, b_k) \bullet ((A_j, b_j) \bullet (A_i, b_i))$$
$s_1, s_2, \dots, s_T$ durum dizisi, Apple Metal GPU üzerinde dizi boyutu boyunca Blelloch önek taramasıyla $O(\log T)$ paralel zaman karmaşıklığında hesaplanır.

### 2.4. Seçici Kalıcı Sinirsel Bellek (SelectiveMemoryCell)
Binlerce bayt boyunca feci unutmayı (catastrophic forgetting) engellemek amacıyla paralel durum $s_t$, kalıcı bellek vektörü $M_t$ ile etkileşime girer:

$$w_t = \sigma(W_{write} s_t + U_{write} M_{t-1} + \beta_{write}) \in (0, 1)^{d_{mem}}$$
$$\tilde{M}_t = \tanh(W_{cand} s_t + \beta_{cand})$$
$$M_t = (1 - w_t) \odot M_{t-1} + w_t \odot \tilde{M}_t$$

Çıktı projeksiyonu hızlı durum ile kalıcı belleği birleştirir:

$$o_t = \text{LayerNorm}([s_t; M_t])$$
$$\hat{y}_t = W_{out} o_t + \beta_{out} \in \mathbb{R}^{264}$$

---

## 3. Kesin Nedensellik (Causal Correctness) Kanıtı

**Teorem 1 (Nedensel Yalıtım).** *Her $t \in [1, T]$ için tahmin edilen çıktı dağılımı $\hat{y}_t$, $v_1, \dots, v_t$ verildiğinde gelecekteki $v_{t+1}, \dots, v_T$ belirteçlerinden kesinlikle koşullu bağımsızdır.*

*Kanıt.*  
1. $x_t$ bayt gömmesi yalnızca $v_t$ belirtecine bağlıdır.
2. Gösterim katmanında $b_t$ ve $m_t$ yalnızca $x_t$, $h_{t-1}^{byte}$ ve $m_{t-1}$ terimlerine dayanır. Tümevarım ile $m_t = \phi(v_1, \dots, v_t)$ olur.
3. Yönlendirici girdisi $z_t = [x_t; m_t]$, indis $> t$ olan hiçbir bileşen barındırmaz.
4. İlişkisel tarama işleci $(A_t, b_t)$, öğeleri yalnızca $1, \dots, t$ önek indisleri üzerinde toplar. Dizi etkileşimlerindeki nedensel üst üçgen kesinlikle sıfırdır.
5. Bellek güncellemesinde $w_t$ ve $\tilde{M}_t$, yalnızca $s_t$ ve $M_{t-1}$ değerlerine dayanır.
6. Dolayısıyla her $k \ge 1$ için $\frac{\partial \hat{y}_t}{\partial v_{t+k}} = 0$'dır. Gelecek bayt sızıntısı matematiksel olarak imkansızdır. $\blacksquare$

---

## 4. Parametre ve Hesaplama Karmaşıklığı

- **Toplam Parametre Sayısı**: $1.150.581$ parametre.
- **Olay Başına Aktif Parametre**: $696.981$ parametre.
- **Dinamik Seyreklik Oranı**: $1,0 - \frac{696.981}{1.150.581} = \%39,42$.
- **Olay Başına Çıkarım Karmaşıklığı**: Bağlam uzunluğu $T$'den bağımsız sabit $O(1)$ bellek ve zaman ($O(d)$ cebirsel işlem).
