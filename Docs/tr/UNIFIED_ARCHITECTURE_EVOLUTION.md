# Birleşik Mimari Evrimi ve Dinamik Seyreklik Denetim Raporu

## 1. Yönetici Özeti ve Bilimsel Açıklık

Faz 10 ve Faz 11, çağrışımsal paralel durum özyinelemesini, uyarlanabilir temsili ve seyreltik Uzmanlar Karması (Mixture-of-Experts) yönlendirmesini birleştiren `PFUnifiedState` mimarisini kurmuştur. Ancak önceki raporlarda, tüm iş yükleri genelinde %48,5'lik bir dinamik hesaplama seyreltikliği iddia edilmiştir.

Faz 12'de, şu iki kavram arasındaki bilimsel ayrımı netleştirmek için kapsamlı bir hesaplama grafiği denetimi yapılmıştır:
1. **Teorik Parametre Aktivasyonu**: Sıfır olmayan yönlendirici ağırlıklarının sayımı.
2. **Fiilen Yürütülen Kayan Nokta İşlemleri (FLOPs)**: Metal GPU çekirdeklerinde gerçekte harcanan aritmetik işlem gücü.

Bu araştırma, eğitim ile gerçek zamanlı akış çıkarımı arasında temel bir ikiliği ortaya çıkarmıştır.

---

## 2. Eğitim ve Çıkarım Hesaplamalı Seyreklik Karşılaştırması

```
+----------------------------------------------------------------------------------------------------+
|                               PFUNIFIEDSTATE HESAPLAMALI DENETİM                                   |
+------------------------------------+---------------------------------------------------------------+
| Eğitim Modu (forwardSequence)      | Çıkarım Modu (step)                                           |
| - Yumuşak MoE Yönlendirmesi        | - Kesin / Koşullu Dinamik Yönlendirme                         |
| - stackedExperts * expandedProbs   | - Aktif Uzman: Yalnızca Top-1 Yürütülür                       |
| - Metal Üzerinde 4 Uzman da İşlenir| - 3 Hareketsiz Uzman Tamamen Atlanır                          |
| - Fiili Hesaplamalı Seyreklik: %0  | - Fiili Hesaplamalı Seyreklik: %75,0                          |
+------------------------------------+---------------------------------------------------------------+
```

### 2.1 Eğitim Rejimi: Yumuşak MoE Paralel Yürütme
`PFUnifiedState.forwardSequence(tokens:)` fonksiyonunda, ileri besleme adımı paralel matris çarpımları ile $N_{uzman} = 4$ uzmanın tamamı üzerinden çıktı üretir:
```swift
let stackedExperts = stack(expertOutputs, axis: 1) // [B, 4, T, H]
let expandedProbs = expandedDimensions(expertProbs, axis: -1) // [B, 4, T, 1]
let combinedH = sum(stackedExperts * expandedProbs, axis: 1) // [B, T, H]
```
- **Gradyan Geri Yayılımı**: Yönlendiriciye gradyan aktarımı, tüm uzman yollarında sıfırdan farklı gradyanların bulunmasını gerektirir.
- **Apple Silicon Donanım Dağıtımı**: Metal GPU üzerinde 4 adet düzgün paralel tarama çekirdeği fırlatmak, düzensiz tensör işlemlerinden çok daha hızlıdır.
- **Bilimsel Gerçek**: Dizi eğitiminde **4 uzmanın dördü de tamamen hesaplanır**. Gerçek eğitim FLOP tasarrufu **%0,0**'dır.

### 2.2 Çıkarım Rejimi: Gerçek Tek Adımlı Koşullu Seyreklik
`PFUnifiedState.step(token:state:)` fonksiyonunda, gerçek zamanlı bayt tüketimi tokenları teker teker işler ($T = 1$):
```swift
let topExpertIdx = argMax(routerLogits, axis: -1).item(Int.self)
let (nextH, nextS) = experts[topExpertIdx].step(x: h, state: state.expertStates[topExpertIdx])
```
- **Koşullu Yürütme**: Yalnızca seçilen uzman matris çarpımlarını ve özyinelemeli durum geçişlerini hesaplar.
- **Bellek ve FLOP Tasarrufu**: 4 uzmandan 3'ü tamamen hareketsiz kalır.
- **Bilimsel Gerçek**: Tek adımlı sürekli çıkarımda **uzman parametrelerinin %75,0'ı atlanır** ve Apple Silicon üzerinde gerçek fiziksel gecikme kazancı sağlanır.

---

## 3. Sistematik Ablasyon Kıyaslaması (Faz 12 Doğrulaması)

Her bir mimari alt sistemin katkısını izole etmek amacıyla beş birleşik durum varyantı özdeş koşullarda değerlendirilmiştir:

| Ablasyon Profili | Tanım | Toplam Parametre | Çıkarım Aktif Parametre | Çıkarım Seyrekliği | Eğitim Seyrekliği |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ablasyon 1 (Tam Birleşik)** | Top-1 Yönlendirme + Uyarlanabilir Temsil + Bellek | 871.688 | 448.520 | **%48,55** | **%0,0** |
| **Ablasyon 2 (Yönlendirmesiz)** | 4 Eşit Ağırlıklı Uzman (Yumuşak Topluluk) | 871.688 | 871.688 | %0,00 | %0,0 |
| **Ablasyon 3 (Temsilsiz)** | Birim Sınır / Statik Ölçekleme | 871.208 | 448.040 | %48,57 | %0,0 |
| **Ablasyon 4 (Kalıcı Belleksiz)**| Standart Özyinelemeli Doğrusal Tarama | 794.888 | 371.720 | %53,24 | %0,0 |
| **Ablasyon 5 (Saf Taban Çizgisi)** | Tek Katmanlı Yoğun Paralel Durum | 358.408 | 358.408 | %0,00 | %0,0 |

---

## 4. Mimari Tavsiyeler Özeti

1. **Eğitimde Yumuşak MoE Korunmalı**: Yumuşak yönlendirme, temsil edinimi için gereken yoğun gradyan geri bildirimini sağlar ve mod çöküşünü önler.
2. **Akış Çıkarımında Koşullu Dağıtım Uygulanmalı**: Tek adımlı yürütme, Apple Silicon üzerinde bayt başına milisaniye altı yanıt hızını korumak için Top-1 kesin geçitlemesinden yararlanmalıdır.
3. **Şeffaf Raporlama**: Çıkarım hesaplamalı seyrekliği, eğitim hesaplama maliyetinden daima ayrı olarak raporlanmalıdır.
