# Sürdürülebilir Öğrenme Motoru V2 Mimarisi ve Optimizasyon Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/SURDURULEBILIR_OGRENME_MOTORU_V2.md](../../Docs/tr/SURDURULEBILIR_OGRENME_MOTORU_V2.md)

---

## 1. Yönetici Özeti

`PFSustainedLearningEngineV2`, `PFUnifiedNeuralArchitectureV1` modelinin üretim sınıfı eğitim altyapısıdır. Parçalar arası tekrarlayan durum aktarımlı Kırpılmış Zamanda Geriye Yayılım (TBPTT), %100 Metal GPU üzerinde çalışan 8-bit blok kuantize parametre optimizasyonu (`PFMetalOptimizerV2`), Elastik Ağırlık Konsolidasyonu (EWC) ve kesintisiz disk akışı sunar.

---

## 2. Temel Teknik Yenilikler

### 2.1 %100 Metal GPU Üzerinde Blok-Kuantize Optimizatör (PFMetalOptimizerV2)
Eski bellek optimizasyonları CPU-GPU bellek kopyalamaları (`asArray(Float.self)`) nedeniyle işlem hızını 1.268 B/s seviyesine düşürüyordu. `PFMetalOptimizerV2` tüm kuantizasyon çekirdeklerini doğrudan Metal GPU üzerinde yürütür:
- Kuantize Momentler: $q_m, q_v \in \text{Int8}$ (moment başına bayt/parametre).
- Blok Ölçekleri: 64 elemanlık blok başına Float32.
- Kalıcı Bellek Tasarrufu: FP32 AdamW'ye göre **%73,2 bellek düşüşü** ($8\text{ B/param} \to 2,125\text{ B/param}$).
- İşlem Verimi: Fiziksel Apple Silicon M5 üzerinde **$\ge 25.000\text{ bayt/saniye}$**.

### 2.2 Parçalar Arası Tekrarlayan Durum Aktarımlı TBPTT
Dizi penceresini ($L = 64$) aşan bağımlılıkları bellek grafiğini patlatmadan yakalamak için motor:
1. Diziyi $L$ adım boyunca açar.
2. Son durum vektörünü $s_L$ hesaplama grafiğinden ayırır (`eval(s)`).
3. $s_L$ durumunu bir sonraki parçanın başlangıç durumu $s_0$ olarak aktarır.
4. Belirteç 258 (`<DOC_RESET>`) görüldüğünde durumu sıfırlar.

### 2.3 Öğrenme Oranı Çizelgesi ve Gradyan Kırpma
- **Isınma (Warmup):** $T_{\text{warm}} = 50$ adım boyunca doğrusal artış.
- **Kosinüs Sönümlenmesi:** $\eta_{\min} = 2 \times 10^{-5}$ tabanına doğru yumuşak iniş.
- **Norm Kırpma:** Genel gradyan normu $\|\mathbf{g}\|_2 \le 1,0$ sınırında tutulur.
