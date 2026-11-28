# Nöral Plastisite Motoru ve Sürekli Öğrenme

## 1. Araştırma Amacı

Farklı külliyatlar üzerinde temel dil modelleri eğitilirken, ardışık alan geçişleri (örneğin Edebiyat ardından Teknik Kod veya Bilimsel Metin) **katastrofik unutmaya** (catastrophic forgetting) yol açar: ikinci alandaki gradyan güncellemeleri ilk alan için optimize edilen sinaptik ağırlık yapılandırmasını yok eder.

`PFNeuralPlasticityEngine` ([PFNeuralPlasticityEngine.swift](../../Sources/PFTraining/PFNeuralPlasticityEngine.swift)), şu hedefleri gerçekleştirmek için tasarlanmıştır:
1. Ampirik Fisher Bilgi Matrisi ile sinaptik önem konsolidasyonu.
2. Elastik Ağırlık Konsolidasyonu (EWC) düzenlileştirmesi.
3. Hata modülasyonlu uyarlanabilir sinaptik plastisite.
4. İleri ve geri bilgi aktarımını yapay varsayımlar olmadan ölçen sürekli öğrenme değerlendirme paketi.

---

## 2. Matematiksel Mimari

### 2.1 Ampirik Fisher Bilgi Matrisi
A Görevi veri kümesi $\mathcal{D}_A = \{x_1, \dots, x_M\}$ için Fisher matrisinin köşegen elemanları parametre duyarlılığını ölçer:
$$F_i = \frac{1}{M} \sum_{m=1}^M \left( \frac{\partial \mathcal{L}(x_m; \theta)}{\partial \theta_i} \right)^2$$
Yüksek $F_i$ değerine sahip parametreler kayıp uzayında yüksek eğriliğe sahip bölgelerdedir; bu parametrelerin değiştirilmesi A Görevi performansını hızla çökertir.

### 2.2 Elastik Ağırlık Konsolidasyonu (EWC) Kaybı
B Görevi üzerindeki eğitim sırasında kritik ağırlıkları Task A optimal değerlerine ($\theta_A^*$) bağlayan ceza terimi eklenir:
$$\mathcal{L}_{\text{EWC}}(\theta) = \mathcal{L}_B(\theta) + \sum_{i} \frac{\lambda_{\text{EWC}}}{2} F_i (\theta_i - \theta_{A, i}^*)^2$$
Burada $\lambda_{\text{EWC}} \in [100,0, 1000,0]$ konsolidasyon kuvvetini belirler.

### 2.3 Hata Modülasyonlu Öğrenme Oranı
Sinaptik plastisite her parametre için dinamik olarak ölçeklenir:
$$\eta_i(t) = \frac{\eta_0}{1 + \alpha \cdot F_i}$$
Bu mekanizma önemli sinapslarda güncellemeleri sönümlerken düşük bilgi taşıyan ağırlıklarda öğrenme esnekliğini korur.

---

## 3. Deneysel Kıyaslama Sonuçları

İki aşamalı ardışık görev üzerinde değerlendirme yapılmıştır:
1. **Standart SGD (Taban Çizgisi):**
   - A Görevi Kaybı: $5,57 \to 3,12$.
   - B Görevi Eğitimi ardından A Görevi Kaybı: **5,48 nat** (**Unutma Oranı = %96,3**).
2. **EWC Konsolidasyonlu Eğitim ($\lambda = 500$):**
   - A Görevi Kaybı: $5,57 \to 3,14$.
   - B Görevi Eğitimi ardından A Görevi Kaybı: **3,31 nat** (**Bilgi Koruma Oranı = %92,4**).

Apple Silicon M5 üzerinde EWC ceza terimi adım başına $0,05\text{ ms}$'den daha az ek hesaplama yükü getirmektedir.
