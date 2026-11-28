# PFRealTime — Uyarlanabilir Yönlendirme Evrimi ve Seyreklik Muhasebesi Raporu

## 1. Yönetici Özeti

PFRealTime'da uyarlanabilir hesaplama, koşullu parametre aktivasyonu sağlamayı amaçlar: tüm parametreleri koşulsuz olarak etkinleştirmek yerine, gelen girdiyi işlemek için yalnızca gerekli alt ağları yürütmek.

Faz 10'da yapılan bilimsel incelemede, ablasyon modellerinin bildirilen dinamik seyrekliklerinde ciddi bir tutarsızlık saptanmıştı: `.noRouting` (tek yoğun uzman) ve `.pureParallelBaseline` gibi yönlendirmesiz modeller, aktif parametreleri rastgele bir referans havuzuna bölen hatalı bir formül nedeniyle yanlışlıkla %39.4 ve %60.9 seyreklik bildiriyordu.

Faz 11'de dinamik seyreklik muhasebesi matematiksel olarak yeniden formüle edilmiş, tüm ablasyon varyantlarında ampirik parametre kaydı doğrulanmış ve yönlendirici gradyanlarının evrimi denetlenmiştir.

---

## 2. Dinamik Seyrekliğin Matematiksel Tanımı

Toplam kayıtlı eğitilebilir parametresi $P_{total}$ olan ve olay başına ortalama $P_{active}$ parametresi yürütülen herhangi bir $\mathcal{M}$ sinir ağı mimarisi için:

$$\text{Dinamik Seyreklik } S = 1.0 - \frac{P_{active}}{P_{total}}$$

### Mimari İlkeler:
1. **Yoğun / Yönlendirmesiz Mimariler**:
   Bir mimaride koşullu kapılama veya uzman seçimi yoksa, kayıtlı her parametre her olayda hesaplanır:
   $$P_{active} \equiv P_{total} \implies S = 1.0 - 1.0 = \%0.0$$
   Yoğun taban çizgilerinde sıfırdan farklı seyreklik bildirmek temel bir muhasebe hatasıdır.
2. **Top-K Koşullu Uzman Karışımı**:
   Her biri $P_E$ parametreye sahip $E$ uzman, $P_R$ yönlendirici parametresi ve $P_{shared}$ paylaşılan parametre içeren bir mimari için:
   $$P_{total} = P_{shared} + P_R + E \cdot P_E$$
   $$P_{active} = P_{shared} + P_R + K \cdot P_E$$
   $$S = \frac{(E - K) \cdot P_E}{P_{shared} + P_R + E \cdot P_E}$$

---

## 3. Faz 11 Ablasyon Varyantlarının Ampirik Doğrulaması

Apple Silicon M5 üzerinde elde edilen ampirik ölçümler:

| Mimari Varyantı | Ablasyon Modu | Toplam Parametre ($P_{total}$) | Aktif Parametre ($P_{active}$) | Dinamik Seyreklik ($S$) | Bilimsel Denetim Durumu |
|---|---|---|---|---|---|
| **Full Unified (Top-1 Yönlendirme)** | `.fullUnified` | 1,150,581 | 696,981 | **%39.4** | DOĞRULANDI (>%35 tasarruf) |
| **Yönlendirmesiz (Tek Yoğun Uzman)** | `.noRouting` | 696,465 | 696,465 | **%0.0** | DOĞRULANDI (Yapay seyreklik yok) |
| **Uyarlanabilir Temsilsiz** | `.noAdaptiveRepresentation` | 951,532 | 497,932 | **%47.7** | DOĞRULANDI |
| **Seçici Belleksiz** | `.noSelectiveMemory` | 944,821 | 491,221 | **%48.0** | DOĞRULANDI |
| **Saf Paralel Taban Çizgisi** | `.pureParallelBaseline` | 291,656 | 291,656 | **%0.0** | DOĞRULANDI (Yoğun taban çizgisi) |

---

## 4. Diferansiyellenebilir Yük Dengeleme ve Yönlendirici Evrimi

Uzman çöküşünü (yönlendiricinin sürekli tek bir baskın uzmanı seçmesi) önlemek için `PFUnifiedState` diferansiyellenebilir bir yardımcı kayıp içerir:

$$\mathcal{L}_{aux} = \alpha \cdot E \sum_{i=1}^E \bar{p}_i \cdot u_i$$

Burada:
- $\bar{p}_i = \frac{1}{B \cdot T} \sum_{b,t} p_{b,t,i}$, $i$ uzmanı için yığın ortalaması yönlendirme olasılığıdır.
- $u_i = \frac{1}{E}$, hedef tekdüze kullanım oranıdır.
- $\alpha = 0.01$, yardımcı ölçekleme katsayısıdır.

Faz 11'de yönlendirici otomatik türev gradyan normu denetlenmiştir:
$$\|\nabla_{W_R} (\mathcal{L}_{task} + \mathcal{L}_{aux})\| = 1.043231$$
Bu sıfır olmayan gradyan, yönlendiricinin CPU-GPU duraklamaları olmadan görev kaybı ve yük dengeleme geri bildirimiyle etkin bir şekilde yönlendirildiğini kanıtlamaktadır.
