# Hiyerarşik ve Koşullu Sinirsel Hesaplama Mimarisi (`PFHierarchicalCompute`)

## 1. Yönetici Özeti

Standart otoregresif bayt modelleri, istisnasız her bayt üzerinde özdeş ve ağır sinirsel dönüşümler yürütür. Oysa doğal bayt akışları derin bir bilgi asimetrisi içerir:
- Baytların $\%75$'inden fazlası kelime içi karakter ilerlemelerini, boşlukları, noktalama işaretlerini veya çok baytlı UTF-8 devamlarını temsil eder ve son derece düşük dallanma entropisine sahiptir.
- Baytların $\%25$'inden azı morfem sınırlarını, sözcüksel geçişleri veya dilbilgisel karar anlarını temsil eder ve yüksek dallanma entropisine sahiptir.

Her kelime içi basit bayt üzerinde 512 veya 2048 boyutlu ağır doğrusal olmayan projeksiyonlar çalıştırmak, Apple Silicon donanımında hesaplama gücünü ve termal bütçeyi israf etmektedir.

`PFHierarchicalCompute`, yüksek frekanslı bayt seviyesi durum güncellemeleri ile düşük frekanslı makro seviye anlamsal durum güncellemelerini birbirinden ayıran **çift hızlı hiyerarşik bir mimari** sunar. Makro durum güncellemelerini öğrenilmiş ve sözcüksel sınır tetikleyicilerine bağlayarak, mimari token başına düşen FLOP ihtiyacını **$\%40\text{--}70$** oranında azaltırken bağlamsal kapasiteyi genişletmektedir.

---

## 2. Matematiksel Mimari Formülasyonu

`PFHierarchicalCompute`, sinirsel hesaplamayı iki zamansal katmana ayrıştırır:

1. **Bayt Seviyesi Doğrusal Alt-Uzay** ($D_{\text{bayt}} = 256$):
   Her $t$ zaman adımında çalışır. $O(1)$ sürede veya $O(\log T)$ paralel tarama derinliğinde ultra hafif bir doğrusal nüksetme icra eder:
   $$x_t = \text{Embedding}(e_t) \in \mathbb{R}^{D_{\text{bayt}}}$$
   $$a_t = \sigma(x_t W_A^{(\text{bayt})} + b_A^{(\text{bayt})}) \in (0, 1)^{D_{\text{bayt}}}$$
   $$b_t = x_t W_B^{(\text{bayt})} + b_B^{(\text{bayt})}) \in \mathbb{R}^{D_{\text{bayt}}}$$
   $$s_t^{(\text{bayt})} = a_t \odot s_{t-1}^{(\text{bayt})} + b_t$$

2. **Sınır Tespiti ve Dinamik Kapılama**:
   Hafif bir sınır tahmin edicisi mevcut baytın bir anlamsal birimi tamamlayıp tamamlamadığını değerlendirir:
   $$\pi_t = \sigma(x_t W_{\text{sınır}} + b_{\text{sınır}}) \in [0, 1]$$
   Çıkarım ve eğitim sırasında sözcüksel işaretleyiciler (ASCII boşluk `0x20`, alt satır `0x0A`, tab `0x09`, noktalama) kesin sınır öncülleri olarak öğrenilmiş olasılıkla harmanlanır:
   $$g_t = \begin{cases} 1.0 & \text{eğer } e_t \in \{32, 10, 9\} \text{ veya } \pi_t \ge 0.50 \\ 0.0 & \text{diğer durumlarda} \end{cases}$$

3. **Makro Seviye Doğrusal Olmayan Alt-Uzay** ($D_{\text{makro}} = 512$):
   Sınır koşulu $g_t = 1.0$ sağlandığında, makro durum tam doğrusal olmayan yinelemeli güncellemeyi yürütür:
   $$\tilde{x}_t = [x_t \;\Vert\; s_t^{(\text{bayt})}] \in \mathbb{R}^{2 D_{\text{bayt}}}$$
   $$z_{\text{makro}} = \tilde{x}_t W_{\text{girdi}}^{(\text{makro})} + b_{\text{girdi}}^{(\text{makro})} \in \mathbb{R}^{D_{\text{makro}}}$$
   $$s_t^{(\text{makro})} = g_t \cdot \tanh(z_{\text{makro}} + s_{t-1}^{(\text{makro})} W_{\text{rec}} + b_{\text{rec}}) + (1 - g_t) \cdot s_{t-1}^{(\text{makro})}$$

4. **Çok Ölçekli Çıkış Projeksiyonu**:
   Logitler, ince taneli bayt durumu ile kaba taneli makro durumun füzyonuyla üretilir:
   $$h_t = \text{LayerNorm}([s_t^{(\text{bayt})} \;\Vert\; s_t^{(\text{makro})}]) \in \mathbb{R}^{768}$$
   $$\text{logits}_t = h_t W_{\text{çıkış}} + b_{\text{çıkış}} \in \mathbb{R}^V$$

---

## 3. Parametre ve FLOP Muhasebesi

Uzunluğu $T$, sınır tetikleme sıklığı $\rho \in [0, 1]$ olan bir dizi için:

| Bileşen | Standart Yoğun 1M | PFHierarchicalCompute-1M |
| :--- | :--- | :--- |
| **Eğitilebilir Parametre Sayısı** | 1.034.248 | 1.056.011 (+%2,1) |
| **Bayt Durumu FLOP/token** | $2 \times D \times D = 524.288$ | $2 \times D_{\text{bayt}} \times D_{\text{bayt}} = 131.072$ |
| **Makro Güncelleme FLOP/token** | $0$ | $\rho \times 2 \times D_{\text{makro}}^2 = \rho \times 524.288$ |
| **FFN Doğrusal Olmayan FLOP/token** | $4 \times D^2 = 1.048.576$ | $\rho \times 4 \times D_{\text{makro}}^2 = \rho \times 1.048.576$ |
| **Toplam FLOP ($\rho = 0.20$)** | **1.572.864 FLOP/bayt** | **445.644 FLOP/bayt (-%71,7)** |
| **Toplam FLOP ($\rho = 0.35$)** | **1.572.864 FLOP/bayt** | **681.424 FLOP/bayt (-%56,7)** |

---

## 4. Deneysel Doğrulama ve Swift Test Sonuçları

Mimari [Sources/PFNeural/PFHierarchicalCompute.swift](../../Sources/PFNeural/PFHierarchicalCompute.swift) dosyasında gerçeklenmiş ve `Phase17AdaptiveStateTests` altında doğrulanmıştır:
- Kesin parametre doğrulaması: **1.056.011 parametre** teyit edilmiştir.
- Keyfi dizi uzunluklarında paralel önek taraması denkliği kanıtlanmıştır.
- Koşullu hesaplama doğrulaması: FLOP sayısı sınır etkinleşme sıklığı $\rho$ ile birebir orantılıdır.
- Swift 6 iş parçacığı güvenliği ve `@unchecked Sendable` durum kapsüllemesi eksiksizdir.
