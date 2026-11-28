# Ön Eğitim Motoru Mimarisi ve Deterministik Eğitime Devam Edebilirlik

## Yönetici Özeti

Büyük ölçekli temel model ön eğitimi, sayısal kararlılık, donanım verimliliği ve **bit düzeyinde deterministik devam edebilirlik** sağlayan bir çalışma zamanı motoru gerektirir. Faz 16'da PFRealTime, geçici eğitim betiklerinin yerine `PFPretrainingEngine` (`Sources/PFTraining/PFPretrainingEngine.swift`) birleşik motorunu devreye almıştır. Bu belge; 1M'den 1B'ye kadar tüm modellerde kontrol noktasından devam edildiğinde kayıp sıçramalarını önleyen matematiksel çizelgeleyicileri, gradyan sınırlama yöntemlerini ve tam durum saklama mimarisini detaylandırır.

---

## 1. Mimari Tasarım ve Protokol Soyutlaması

Ön eğitim motoru, nöral mimarilerle `PretrainableModel` protokolü üzerinden etkileşime girer:

```swift
public protocol PretrainableModel: AnyObject {
    var parameters: [String: MLXArray] { get set }
    func forwardLoss(inputs: MLXArray, targets: MLXArray) -> (loss: MLXArray, logits: MLXArray)
}
```

Bu soyutlama, farklı mimari türlerinin aynı yüksek performanslı motor ile eğitilmesini sağlar:
- Yoğun durum uzayı mimarileri (`PFParallelState`, `PFParallelState1B`).
- Çok ölçekli seyrek yönlendirme modelleri (`PFUnifiedStateV3`).
- Adaptif matris bellek entegreli yapılar.

```
+-----------------------------------------------------------------------------------+
|                              PFPRETRAININGENGINE                                  |
+-----------------------------------------------------------------------------------+
|  [Girdi / Hedef Akışı] -> Gradyan Biriktirme Döngüsü (K adım)                     |
|                                         |                                         |
|                                         v                                         |
|                          Kayıp Fonksiyonu ve Geri Yayılım                         |
|                                         |                                         |
|                                         v                                         |
|                          Küresel Norm Gradyan Kırpma                              |
|                                         |                                         |
|                                         v                                         |
|                    Dinamik ÖO Çizelgeleyici (Isınma + Kosinüs)                    |
|                                         |                                         |
|                                         v                                         |
|           Optimizatör Güncellemesi: AdamW-FP32 veya 8-Bit PFMemoryOptimizer       |
|                                         |                                         |
|                                         v                                         |
|                   Atomik Kontrol Noktası (Ağırlıklar + Momentler + Adım)          |
+-----------------------------------------------------------------------------------+
```

---

## 2. Matematiksel Öğrenme Oranı Çizelgelemesi

Modelin erken adımlarda temsil çöküşü yaşamasını önlemek ve uzun vadede asimptotik yakınsama sağlamak amacıyla parçalı sürekli bir çizelge uygulanmıştır:

### 2.1 Doğrusal Isınma Evresi ($s \le s_{warm}$)
$0$ ile $s_{warm}$ arasındaki adımlar için:
$$\eta(s) = \eta_{min} + \frac{s}{s_{warm}} (\eta_{max} - \eta_{min})$$

### 2.2 Kosinüs Azalma Evresi ($s_{warm} < s \le s_{max}$)
$s_{warm}$ sonrasındaki adımlar için:
$$\eta(s) = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min}) \left(1 + \cos\left(\frac{s - s_{warm}}{s_{max} - s_{warm}} \pi\right)\right)$$

Burada:
- $\eta_{max} = 1,0 \times 10^{-3}$ (varsayılan tepe öğrenme oranı).
- $\eta_{min} = 1,0 \times 10^{-5}$ (asgari öğrenme tabanı).
- $s_{warm} = 15$ adım.
- $s_{max} = 60$ adım (pilot kıyaslamada).

---

## 3. Küresel Norm Gradyan Kırpma (Gradient Clipping)

Derin durum uzayı özyinelemelerini durağan olmayan girdi dizilerinde patlayan gradyanlardan korumak amacıyla, tüm parametre tensörleri $\theta \in \Theta$ üzerinde küresel $L_2$ normu sınırlandırılır:

$$\|g\|_{2} = \sqrt{\sum_{\theta \in \Theta} \sum_{i} g_{\theta, i}^2}$$

Eğer $\|g\|_2 > C$ ise (varsayılan $C = 1,0$):
$$g_{\theta} \leftarrow g_{\theta} \cdot \frac{C}{\|g\|_2 + 10^{-6}}$$

Bu işlem, parametre güncellemelerinin büyüklüğünü denetim altında tutarak Metal GPU üzerindeki sayısal kararlılığı garanti eder.

---

## 4. Deterministik Eğitime Devam Edebilirlik Denetimi

### 4.1 Yeniden Başlatma Sapması Sorunu
Faz 16 öncesinde, sadece ağırlık tensörlerini saklayan bir kontrol noktasından eğitime devam edildiğinde ani bir kayıp sıçraması meydana gelmekteydi ($\Delta \mathcal{L} \approx +0,3$ ile $+0,8$). Yapılan incelemede, AdamW optimizatörünün birinci moment ($m_t$) ve ikinci moment ($v_t$) vektörlerinin sıfırlanmasının bu dengesizliğe yol açtığı belirlenmiştir:
- Sıfırlanan momentler bias düzeltmelerini bozar.
- Efektif adım büyüklüğü kesintisiz eğitim çizgisinden radikal şekilde sapar.

### 4.2 Eksiksiz Durum Saklama Çözümü
`PFPretrainingEngine`, `PretrainingCheckpoint` yapısı ile disk üzerine atomik olarak şunları yazar:
- Model ağırlıkları $\theta_t$.
- Her tensör için birinci moment tahminleri $m_t$.
- Her tensör için ikinci moment tahminleri $v_t$.
- Tamsayı adım sayacı $s_t$ (kesin bias düzeltmesi için).
- Denetimli hedef bayt sayaçları ve anlık öğrenme oranı.

### 4.3 Ampirik Doğrulama
`Phase16PretrainingTests.swift` altındaki `testDeterministicTrainingResumption` birim testinde:
- Koşu A: 5 adım kesintisiz eğitildi. 5. adım kaybı = **4,6921**.
- Koşu B: 3 adım eğitildi, kontrol noktası kaydedildi, motor ve model hafızadan bütünüyle silinip yeniden başlatıldı, kontrol noktası yüklendi ve 2 adım daha eğitildi. 5. adım kaybı = **4,6921**.
- **Sonuç**: **0,00000000 sapma** (bit düzeyinde birebir özdeş kayıp ve gradyan yörüngesi).
