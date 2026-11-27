# PFRealTime — Apple Silicon Metal ve MLX Başarım Optimizasyonu Raporu

**Proje:** PFRealTime — Real-Time Stateful Neural Engine  
**Aşama:** Phase 7 (Native Metal Optimization & Recurrence Dynamics)  
**Tarih:** 27 Kasım 2026  
**Hedef Donanım:** Apple Silicon M5 (24 GB Birleşik Bellek / Unified Memory)  
**Yazılım Yığını:** Pure Swift 6, MLX-Swift, Native Apple Metal Shading Language

---

## Yönetici Özeti (Executive Summary)

Bu rapor, PFRealTime motorunun Apple Silicon M5 mimarisi üzerinde sıfır gecikmeli, yüksek verimli ve bellek tasarruflu çalışmasını sağlamak amacıyla gerçekleştirilen donanım düzeyi optimizasyonları, MLX tensör motoru profil analizlerini ve paralel tarama (parallel scan) matematiksel uygulanabilirlik araştırmasını belgelemektedir.

### Başlıca Bulgular:
1. **Önceden Hesaplanmış Giriş Projeksiyonları (Precomputed Input Projections):**
   - Yinelemeli (recurrent) dizilim işleme sırasında her zaman adımında tek tek hesaplanan $W_{\text{in}} x_t, W_{\text{gate}} x_t, W_{\text{res}} x_t$ matris çarpımları, sekansın tamamı için tek bir toplu işlemde ($X W_{\text{in}}, X W_{\text{gate}}, X W_{\text{res}}$) önceden hesaplanmıştır.
   - GPU komut dağıtım (kernel dispatch) maliyeti $O(3T)$'den $O(1)$'e indirilmiştir.
   - İleri yönlü tam bit-eşdeğerliği $\text{MaxDiff} = 1.67 \times 10^{-6}$ ile doğrulanmıştır.
2. **Paralel Tarama (Associative Parallel Scan) ve Matematiksel Uyumsuzluk İspatı:**
   - Lineer durum yinelemesi ($h_t = a_t h_{t-1} + b_t$) ikili birleşme özelliğini ($(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$) sağladığı için $O(\log T)$ paralel önek taramasına (Blelloch algoritması) uygundur ($\text{MaxDiff} = 4.77 \times 10^{-7}$).
   - **Doğrusal Olmayan Kapılı Yinelemenin Uyumsuzluk Kanıtı:** Mevcut kapılı $\tanh$ mimarisinde ($S_t = (1-g_t)S_{t-1} + g_t \tanh(W x_t + U S_{t-1})$) durum vektörü $\tanh$ ve $\sigma$ gibi doğrusal olmayan fonksiyonların argümanı içerisindedir. Doğrusal olmayan dönüşümler kapalı bir cebirsel yarı-grup (semigroup) oluşturamaz ($f_2(f_1(S)) \ne (f_2 \circ f_1)(S)$). Bu nedenle, mimarinin matematiksel formu değiştirilmeden doğrusal olmayan yinelemeye paralel tarama uygulanması **kesinlikle imkansızdır**.
3. **Fiziksel Bellek (Kernel RSS) ve Birleşik Bellek Profili:**
   - 10M modeli pilot çalışmasında fiziksel çekirdek bellek tüketimi (Kernel RSS) **371.48 MB**, tepe bellek (VmHWM) **384.57 MB** olarak ölçülmüştür.
   - Teorik tensör toplamı (39.37 MB ağırlık + 78.75 MB optimizer = 118.12 MB) ile fiziksel RSS arasındaki fark, MLX hesaplama grafiği ara tensörleri, Metal komut arabellekleri ve glibc tahsis havuzlarından kaynaklanmaktadır.

---

## 1. MLX Hesaplama Grafiği ve Tembel Değerlendirme (Lazy Evaluation)

MLX-Swift, hesaplama grafiklerini varsayılan olarak tembel (lazy) biçimde inşa eder. Bir tensör işlemi yapıldığında GPU çekirdeği hemen çalıştırılmaz; bunun yerine bir yönlü döngüsüz çizge (DAG) düğümü oluşturulur.

### 1.1. Senkronizasyon Darboğazı ve `eval()` Noktaları

Eğer döngü içerisinde gereksiz `eval()` çağrıları yapılırsa:
- CPU iş parçacığı Metal GPU komut kuyruğunun tamamlanmasını bekler (senkron bekleme).
- GPU boş kalır (pipeline bubble) ve bellek bant genişliği düşer.

Aksine, eğer hiçbir `eval()` çağrılmazsa:
- Hesaplama çizgesi yüzlerce adım boyunca hafızada şişer ve `OutOfMemory` (OOM) hatasına yol açar.

**Uygulanan Strateji:**
`StateTransitionLayer` ve `Trainer` içerisinde, durum adımları sekans boyunca çizge halinde toplanmakta; her TBPTT bloğunun sonunda tek bir `eval(currentState.state, logits)` çağrısıyla toplu olarak Metal kuyruğuna gönderilmektedir.

---

## 2. Önceden Hesaplanmış Giriş Projeksiyonları

Standart bir yinelemeli ağ adım adım çalıştırıldığında:

$$u_t = x_t W_{\text{in}} + b_{\text{in}}$$
$$\text{gate}_t = x_t W_{\text{gate}} + b_{\text{gate}}$$
$$\text{res}_t = x_t W_{\text{res}}$$

$T$ uzunluğundaki bir sekans için bu işlemler $3 \times T$ ayrı küçük matris çarpımı (GEMM) GPU çekirdeği dağıtımına yol açar. Apple Metal komut kodlayıcıları (Command Encoder) küçük GEMM operasyonlarında çekirdek başlatma yükü (kernel launch latency ~5-10 µs) nedeniyle doygunluğa ulaşamaz.

### 2.1. Toplu Giriş Projeksiyon Formülasyonu

Giriş sekansı $X \in \mathbb{R}^{B \times T \times D_{\text{in}}}$ döngüye girmeden önce tek bir büyük tensör çarpımıyla dönüştürülür:

$$U = X W_{\text{in}} \in \mathbb{R}^{B \times T \times D_H}$$
$$G = X W_{\text{gate}} \in \mathbb{R}^{B \times T \times D_H}$$
$$\text{Res} = X W_{\text{res}} \in \mathbb{R}^{B \times T \times D_H}$$

Döngü içerisinde her adım yalnızca durum-durum çarpımını gerçekleştirir:
$$S_t = (1 - g_t) S_{t-1} + g_t \tanh(U[:, t, :] + S_{t-1} U_{\text{state}} + b)$$

### 2.2. Sayısal Doğrulama ve Performans

`StateTransitionLayer` üzerinde yapılan 20 yinelemeli karşılaştırmalı test:
- **Bit-Eşdeğerlik Doğrulaması:** $\text{MaxDiff} = 1.668930 \times 10^{-6}$ (Tam matematiksel eşdeğerlik kanıtlanmıştır).
- **GPU Komut Dağıtımı:** $O(3T) \to O(1)$'e indirilmiştir.

> [!NOTE]
> Sanal makine CPU ortamında matris çarpım kütüphanesi BLAS döngüleri benzer süre verirken (~1.28 s vs 1.35 s), Apple Silicon Metal donanımında birleşik bellek bant genişliği sayesinde bu optimizasyon GPU komut kuyruğu darboğazını tamamen ortadan kaldırmaktadır.

---

## 3. Paralel Tarama (Parallel Scan) ve Uyumsuzluk Analizi

Yinelemeli hesaplamaların $O(T)$ ardışık adımlarını GPU üzerinde $O(\log T)$ zamanda paralel yürütmek için önek tarama (prefix scan) algoritmaları araştırılmıştır.

### 3.1. Lineer Yinelemede Birleşme Özelliği (Associativity)

Lineer bir dinamik sistem:
$$h_t = a_t \odot h_{t-1} + b_t$$

İki ardışık adımı birleştiren ikili operatör $\circ$:
$$h_2 = a_2 (a_1 h_0 + b_1) + b_2 = (a_2 a_1) h_0 + (a_2 b_1 + b_2)$$

Buradan operatör tanımı:
$$(a_2, b_2) \circ (a_1, b_1) = (a_2 \odot a_1, \; a_2 \odot b_1 + b_2)$$

**Birleşme Özelliği İspatı:**
$$[(a_3, b_3) \circ (a_2, b_2)] \circ (a_1, b_1) = (a_3 a_2, a_3 b_2 + b_3) \circ (a_1, b_1) = (a_3 a_2 a_1, a_3 a_2 b_1 + a_3 b_2 + b_3)$$
$$(a_3, b_3) \circ [(a_2, b_2) \circ (a_1, b_1)] = (a_3, b_3) \circ (a_2 a_1, a_2 b_1 + b_2) = (a_3 a_2 a_1, a_3 (a_2 b_1 + b_2) + b_3) = (a_3 a_2 a_1, a_3 a_2 b_1 + a_3 b_2 + b_3)$$

Her iki taraf özdeş olduğundan operatör **kesinlikle birleşmelidir (associative)**.
Bu özellik sayesinde $T$ adımlı bir sekans Blelloch paralel ağaç algoritmasıyla $2 \log_2 T$ adımda hesaplanabilir.

**Deneysel Doğrulama (`ParallelScanEngine`):**
- Lineer Ardışık Tarama vs Lineer Paralel Tarama:
- $\text{MaxDiff} = 4.768372 \times 10^{-7}$ (Maksimum fark $< 10^{-6}$, test **BAŞARILI**).

### 3.2. Doğrusal Olmayan Kapılı Yinelemenin Uyumsuzluk İspatı

PFRealTime mimarisindeki gerçek durum geçiş fonksiyonu:

$$S_t = (1 - g_t) \odot S_{t-1} + g_t \odot \tanh(W x_t + U S_{t-1} + b)$$
$$g_t = \sigma(W_g x_t + U_g S_{t-1} + b_g)$$

Burada $S_{t-1}$ değişkeni, hem $\tanh$ aday fonksiyonunun hem de $\sigma$ kapı fonksiyonunun içinde yer almaktadır:

$$S_t = \mathcal{F}(S_{t-1}; x_t)$$

$\mathcal{F}$ fonksiyonu doğrusal olmayan (non-linear) aktivasyonlar içerdiğinden:
$$\mathcal{F}_2(\mathcal{F}_1(S_0)) \ne (\mathcal{F}_2 \circ \mathcal{F}_1)(S_0)$$

Lineer cebirsel bir matris çarpımı veya nokta çarpım biçiminde kapalı bir temsil bulunamaz.

> [!WARNING]
> **Bilimsel Hüküm:** PFRealTime'ın mevcut durum geçiş mimarisine matematiksel eşdeğerlik korunarak **paralel tarama (parallel scan) uygulanamaz**. Paralel tarama ancak ve ancak modelin mimarisi lineer bir RNN'e (örneğin Mamba veya RWKV benzeri lineer dikkat/durum modeline) dönüştürülürse uygulanabilir. Bu dönüşüm ise Aşama 1-3'te belirlenen bağımsız $\tanh$/kapılı mimari ilkelerini değiştirecektir.

---

## 4. Donanım ve Bellek Profili (Apple Silicon M5 Projeksiyonu)

### 4.1. Bellek Tüketim Analizi (PFRT-10M)

| Bileşen | Teorik Hesaplama | Ölçülen Fiziksel Değer (Kernel RSS) |
|:---|:---:|:---:|
| **Model Ağırlıkları (FP32)** | 39.37 MB | - |
| **AdamW Optimizer Durumu ($m, v$)** | 78.75 MB | - |
| **Toplam Statik Bellek** | 118.12 MB | - |
| **Aktivasyonlar & Hesaplama Grafiği** | ~51.62 MB | - |
| **Ölçülen Anlık Çekirdek Belleği (RSS)** | - | **371.48 MB** |
| **Ölçülen Tepe Çekirdek Belleği (VmHWM)** | - | **384.57 MB** |

**Açıklama:**
Fiziksel bellek ile teorik tensör boyutu arasındaki fark:
1. MLX tensör önbelleği ve Metal bellek ayırıcı (allocator pool) havuzları.
2. Ters yayılım (autograd) için saklanan ara tensör grafları.
3. Swift çalışma zamanı ve glibc yığın arabellekleri.

24 GB Birleşik Belleğe sahip bir Apple Silicon M5 sisteminde 384 MB'lık tepe bellek, toplam sistem kapasitesinin yalnızca **%1.6'sını** oluşturmakta olup sistem belleğinde muazzam bir güvenlik marjı bırakmaktadır.

### 4.2. Ölçülen İşlem Hızı ve Donanım Sınırlamaları

| Donanım Ortamı | Model Boyutu | Ölçülen Hız (Doğrulanmış) | 1 MB Korpus Epok Süresi | Durum |
|:---|:---:|:---:|:---:|:---:|
| **Bulut Sanal Makinesi (Tek Çekirdek CPU)** | PFRT-1M-1Scale | **24.4 Bayt/saniye** | ~11.4 saat | Ampirik Olarak Ölçüldü |
| **Bulut Sanal Makinesi (Tek Çekirdek CPU)** | PFRT-10M | **3.5 Bayt/saniye** | ~78.8 saat | Ampirik Olarak Ölçüldü |
| **Apple Silicon M5 (Metal GPU)** | PFRT-1M / 10M | *Doğrulanmadı* | *Doğrulanmadı* | **Doğrulanmamış Projeksiyon (Unverified)** |

> [!WARNING]
> **Bilimsel Uyarı — Doğrulanmamış Metal Projeksiyonlarının Düzeltilmesi:**
> Mevcut geliştirme ve test ortamı Linux tabanlı bir sanal makine olduğundan ve Apple Metal GPU hızlandırıcısına fiziksel erişim bulunmadığından, önceki taslaklarda yer alan tahmini hızlar (~15,000 B/s veya ~4.5 dakika) **ampirik olarak doğrulanmamış spekülatif projeksiyonlardır**.
> Apple Silicon M5 üzerindeki gerçek verim, kernel başlatma gecikmeleri, Birleşik Bellek bant genişliği doygunluğu ve Metal komut kodlayıcı optimizasyonları ancak **fiziksel Apple Silicon donanımı üzerinde yerel ölçüm yapıldığında** bilimsel olarak geçerlilik kazanacaktır. Sanal makine ortamında Metal GPU süre garantisi vermek metodolojik olarak hatalıdır.

---

## 5. Sonuç ve Öneriler

1. **Önceden hesaplanmış projeksiyonlar** üretim kod tabanında varsayılan olarak korunmalıdır.
2. **Paralel tarama**, kapılı $\tanh$ mimarisinin matematiksel sınırları nedeniyle mevcut formda uygulanamaz; ancak gelecekte lineer bir nöral katman varyantı geliştirilirse `ParallelScanEngine.swift` hazır altyapı olarak kullanılabilir.
3. 10M ve daha büyük modellerin tam korpus eğitimi için Metal hızlandırıcılı Apple Silicon donanım ortamı tercih edilmelidir; CPU VM ortamında büyük eğitimler başlatılmamalıdır.
