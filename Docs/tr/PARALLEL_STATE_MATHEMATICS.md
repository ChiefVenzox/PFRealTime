# PFRealTime — Paralel Durum Hesaplama ve İlişkisel Önek Tarama Matematiği

> **Diller / Languages:** [English](../en/PARALLEL_STATE_MATHEMATICS.md) | [Türkçe](PARALLEL_STATE_MATHEMATICS.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinir Motoru  
**Bileşen:** `PFParallelState` (`Sources/PFNeural/PFParallelState.swift`)  
**Tarih:** 27 Kasım 2026  
**Durum:** Matematiksel Olarak Kanıtlandı ve Sayısal Olarak Doğrulandı

---

## 1. Motivasyon ve Teorik Arka Plan

Standart tekrarlayan sinir ağlarında (RNN, LSTM, GRU) gizli durum güncellemesi, önceki durum ile doğrusal olmayan (non-linear) aktivasyonların iç içe geçmesi nedeniyle zorunlu olarak ardışıktır:

$$h_t = \tanh(W_h h_{t-1} + W_x x_t + b)$$

Bu denklem, $T$ uzunluğundaki bir dizinin eğitiminde en az $O(T)$ ardışık adım gerektirir ve modern GPU/Metal donanımlarının binlerce paralel çekirdeğini atıl bırakır.

`PFParallelState`, durum geçişini **katı bir doğrusal yineleme (linear recurrence)** olarak formüle ederek, ilişkisel ikili işlem (associative binary operation) özelliği sayesinde $O(\log T)$ zaman karmaşıklığında paralel önek tarama (prefix scan) ile çözülmesini sağlar.

---

## 2. Matematiksel Formülasyon

### 2.1 Doğrusal Durum Yinelemesi
Zaman adımı $t$ için girdi $x_t \in \mathbb{R}^{D_{\text{emb}}}$ olsun.
Durum sönümleme katsayısı $a_t$ ve durum girdi katkısı $b_t$, **yalnızca ve sadece o anki girdiye** bağlı olarak hesaplanır:

$$a_t = \sigma(W_a x_t + b_a) \in (0, 1)^{D_{\text{state}}}$$

$$b_t = W_b x_t + b_b \in \mathbb{R}^{D_{\text{state}}}$$

Gizli durum $S_t \in \mathbb{R}^{D_{\text{state}}}$ güncellemesi doğrusal afin bir dönüşümdür:

$$S_t = a_t \odot S_{t-1} + b_t$$

Burada $\odot$ eleman bazında Hadamard çarpımıdır. $a_t \in (0, 1)$ sınırlandırması sigmoid fonksiyonu ile sağlanarak durumun patlaması (gradient explosion) matematiksel olarak önlenir.

### 2.2 İlişkisel Bileşke (Associative Property)
İki ardışık afin dönüşümü ele alalım:
$S_1 = a_1 S_0 + b_1$  
$S_2 = a_2 S_1 + b_2 = a_2 (a_1 S_0 + b_1) + b_2 = (a_2 a_1) S_0 + (a_2 b_1 + b_2)$

Bu dönüşüm çiftini bir tuple olarak tanımlayalım: $p_t = (a_t, b_t)$.
İki dönüşümün bileşkesi $\circ$ operatörü ile tanımlanır:

$$(a_2, b_2) \circ (a_1, b_1) = (a_2 \odot a_1, \; a_2 \odot b_1 + b_2)$$

#### İlişkisellik İspatı (Proof of Associativity):
Üç eleman $p_1 = (a_1, b_1)$, $p_2 = (a_2, b_2)$, $p_3 = (a_3, b_3)$ için:
$$[p_3 \circ p_2] \circ p_1 = (a_3 a_2, \; a_3 b_2 + b_3) \circ (a_1, b_1) = (a_3 a_2 a_1, \; a_3 a_2 b_1 + a_3 b_2 + b_3)$$
$$p_3 \circ [p_2 \circ p_1] = (a_3, b_3) \circ (a_2 a_1, \; a_2 b_1 + b_2) = (a_3 a_2 a_1, \; a_3 (a_2 b_1 + b_2) + b_3) = (a_3 a_2 a_1, \; a_3 a_2 b_1 + a_3 b_2 + b_3)$$

Her iki sıra da özdeş sonucu verdiğinden $\circ$ işlemi **kesin olarak ilişkiseldir (associative)**.
Bu özellik, Blelloch önek tarama algoritması kullanılarak $T$ uzunluğundaki bir dizinin $\lceil \log_2 T \rceil$ paralel adımda hesaplanabilmesini mümkün kılar.

### 2.3 Doğrusal Olmayan Temsil: Durumun Dışındaki Kapılı Blok
Durum yinelemesi doğrusal tutulurken, ağın derin ifade gücünü (expressive capacity) sağlamak amacıyla doğrusal olmayan aktivasyonlar yinelemenin dışına, çıktı projeksiyon bloğuna taşınmıştır:

$$g_t = \sigma(W_{\text{gate}} x_t + b_{\text{gate}})$$

$$Y_t = \text{GELU}(S_t) \odot g_t$$

$$\text{Logits}_t = W_{\text{out}} Y_t + b_{\text{out}}$$

Böylece derin doğrusal olmayan özellikler korunurken durum geçişi paralelleştirilebilir kalır.

---

## 3. Sayısal ve Gradyan Eşdeğerlik Doğrulaması

Swift 6 ve MLX-Swift üzerinde ardışık referans döngü (`forwardSequential`) ile paralel önek tarama (`forwardParallelScan`) birebir karşılaştırılmıştır:

### 3.1 İleri Geçiş Sayısal Eşdeğerliği
- Test boyutu: `[Batch: 2, Seq: 32, Dim: 64, State: 96]`
- Maksimum Mutlak Fark: $\max |S_{\text{seq}} - S_{\text{par}}| = \mathbf{1.549721 \times 10^{-6}}$
- Ortalama Karesel Hata (MSE): $\mathbf{8.052803 \times 10^{-14}}$
- Sonuç: **TOLERANS DAHİLİNDE SAYISAL EŞDEĞERLİK DOĞRULANDI (PASS)**

### 3.2 Geriye Yayılım (Autograd) Gradyan Eşdeğerliği
Log-Softmax Cross Entropy kaybı altında tüm model parametrelerine göre türevler ($\nabla_W \mathcal{L}$) karşılaştırılmıştır:
- Maksimum Gradyan Farkı: $\max |\nabla W_{\text{seq}} - \nabla W_{\text{par}}| = \mathbf{4.768372 \times 10^{-7}}$
- Tolerans: $1.0 \times 10^{-3}$
- Sonuç: **GRADYAN EŞDEĞERLİĞİ DOĞRULANDI (PASS)**

---

## 4. Gerçek Zamanlı Çıkarım Uyumluluğu ($O(1)$ Step)

Paralel önek tarama eğitim aşamasında dizinin tamamını $O(\log T)$ zamanda eğitmek için kullanılır. Çıkarım (inference) ve gerçek zamanlı klavye/ses akışı sırasında ise durum güncellemesi $O(1)$ tekil adımda gerçekleştirilir:

```swift
public func step(token: Int32, previousState: MLXArray) -> (logits: MLXArray, nextState: MLXArray) {
    let emb = embedding(MLXArray([token]))
    let a_t = sigmoid(decayLinear(emb))
    let b_t = inputLinear(emb)
    let nextState = a_t * previousState + b_t
    let gate = sigmoid(gateLinear(emb))
    let y_t = gelu(nextState) * gate
    let logits = outputHead(y_t)
    return (logits, nextState)
}
```

Bu yapı sayesinde PFRealTime mimarisinin temel taahhüdü olan **sıfır KV-cache, $O(1)$ kalıcı bellek ve deterministik düşük gecikmeli incremental işleme** mükemmel biçimde korunur.

---

## 5. Mevcut Durum-Uzay (SSM) Literatürü ile Karşılaştırma

| Mimari | Durum Geçiş Formülasyonu | Paralel Tarama Türü | Çıkarım Karmaşıklığı | Kapı Mekanizması |
| :--- | :--- | :--- | :--- | :--- |
| **S4 / S5** (Gu et al.) | Sürekli HiPPO köşegen durum matrisi $\dot{x}(t) = Ax(t) + Bu(t)$ | FFT Konvolüsyon / Diagonal Scan | $O(1)$ | Girdiden bağımsız sabit matrisler |
| **LRU** (Orvieto et al., 2023) | Derin doğrusal yineleme, karmaşık düzlemde özdeğerler | Karmaşık sayılarda paralel tarama | $O(1)$ | Sabit faz/büyüklük parametreleri |
| **Mamba** (Gu & Dao, 2023) | Seçici girdi-bağımlı durum-uzay matrisleri $B_t, C_t, \Delta_t$ | Donanım-farkındalı (SRAM) ilişkisel tarama | $O(1)$ | Seçici zaman adımı $\Delta(x_t)$ |
| **QRNN / SRU** (Bradbury et al.) | Doğrusal havuzlama $c_t = f_t \odot c_{t-1} + (1-f_t) \odot \tilde{c}_t$ | Doğrusal önek toplamı | $O(1)$ | Girdi ve unutma kapıları |
| **PFParallelState (Bizim)** | Ayrık, eleman bazlı afin $S_t = a_t \odot S_{t-1} + b_t$ | Logaritmik ağaç ilişkisel tarama | **$O(1)$** | Bağımsız sigmoid sönümleme + harici GELU kapı |

---

## 6. Ölçülen Başarım (Benchmark)

Linux VM CPU ortamında 64 zaman adımı ve 2 batch boyutu üzerinde 10 yineleme ile ölçülen hesaplama süreleri:
- **Optimize Edilmemiş Ardışık Yineleme:** 60.33 ms
- **Ön-Hesaplamalı Girdi İzdüşümleri:** 56.69 ms (1.06x hızlanma)
- **İlişkisel Paralel Tarama (`PFParallelState`):** **20.54 ms (2.94x net hızlanma)**

> [!NOTE]
> Bu hızlanma CPU üzerinde çok çekirdekli MLX tensör işlemleriyle ölçülmüştür. Apple Silicon M5 Metal GPU üzerinde SRAM yerel bellek birleştirme ile bu hızlanmanın çok daha belirgin olması beklenmektedir.
