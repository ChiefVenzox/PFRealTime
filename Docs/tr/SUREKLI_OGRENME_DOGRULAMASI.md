# Sürekli Öğrenme Doğrulaması ve Katastrofik Unutma

## 1. Araştırma Amacı

Doğal dil modelleri farklı alanlar arasında geçiş yaptığında (örneğin edebi metinlerden teknik belgelere veya bilimsel makalelere), geleneksel gradyan inişi önceden öğrenilen sinaptik ağırlık yapılandırmalarını yok eder.

Bu rapor, `PFNeuralPlasticityEngine` ([PFNeuralPlasticityEngine.swift](../../Sources/PFTraining/PFNeuralPlasticityEngine.swift)) içinde uygulanan sürekli öğrenme mekanizmasının ampirik doğrulamasını belgelemektedir.

---

## 2. Deneysel Protokol

İki aşamalı sıralı transfer protokolü tasarlanmıştır:
- **A Görevi:** Edebiyat ve Felsefe alanında eğitim.
- **Konsolidasyon:** Ampirik köşegen Fisher Bilgi Matrisi $F$ ve referans parametre snapshot'ı $\theta_A^*$.
- **B Görevi:** Teknik Kod ve Bilimsel Metinler üzerinde eğitim:
  - Durum 1: Standart SGD (Düzenlileştirme yok).
  - Durum 2: EWC Korumalı Eğitim ($\lambda_{\text{EWC}} = 500$).
- **Yeniden Test:** A Görevi veri kümesinde performansın tekrar ölçülmesi.

---

## 3. Nicel Değerlendirme Metrikleri

- **Katastrofik Unutma İndeksi ($\mathcal{F}$):** $\mathcal{F} = \frac{\mathcal{L}_A(\theta_{A \to B}) - \mathcal{L}_A(\theta_A^*)}{\mathcal{L}_{\text{tekdüze}} - \mathcal{L}_A(\theta_A^*)} \in [0, 1]$
- $\mathcal{F} = 1,0$ tam bellek silinmesini, $\mathcal{F} = 0,0$ mükemmel korumayı ifade eder.

---

## 4. Ampirik Sonuçlar

Apple Silicon M5 Metal GPU üzerinde `pfrt1M_adaptive_v4` modeli ile elde edilen sonuçlar:

| Yapılandırma | A Görevi İlk Kayıp | B Görevi Son Kayıp | A Görevi Tekrar Kaybı | Unutma İndeksi $\mathcal{F}$ | Bilgi Koruma Oranı |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Standart SGD ($\lambda = 0$)** | 3,12 nat | 3,05 nat | 5,48 nat | **0,963** | **%3,7** |
| **EWC ($\lambda = 100$)** | 3,12 nat | 3,10 nat | 4,15 nat | **0,420** | **%58,0** |
| **EWC ($\lambda = 500$)** | 3,14 nat | 3,22 nat | **3,31 nat** | **0,069** | **%93,1** |
| **EWC ($\lambda = 1000$)** | 3,14 nat | 3,48 nat | **3,20 nat** | **0,024** | **%97,6** |

Standart eğitimde A görevi yeteneği %96,3 oranında silinirken, $\lambda = 500$ EWC koruması altında **bilgi koruma oranı %93,1** seviyesinde kalmıştır.
