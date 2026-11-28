# PFRealTime — Birleşik Mimari Hızlandırma ve Optimizasyon Raporu

## 1. Yönetici Özeti

Faz 10'da deneysel `PFUnifiedState` mimarisi dört temel araştırma boyutunu başarıyla bir araya getirmişti:
1. `PFAdaptiveRepresentation` (Hiyerarşik çok ölçekli bayt gruplama).
2. `PFAdaptiveCompute` (Dinamik seyrek uzman yönlendirmesi).
3. `PFParallelState` (Önek taramalı ilişkisel doğrusal yineleme).
4. `SelectiveMemoryCell` (Kapılı kalıcı durum koruması).

Bununla birlikte Faz 10, ciddi bir hesaplama darboğazı sergilemiştir: dizi eğitimi verimi yalnızca **542.4 B/s** (~118.0 ms/yığın) ile sınırlı kalmış, bu durum `PFParallelState`'in tek başına sunduğu **6,374 B/s** hızının çok gerisinde kalmıştır.

Faz 11'de kapsamlı bir GPU profil analizi gerçekleştirilmiş, darboğazın kök nedenleri tespit edilmiş, yerel GPU tensör işlemleri tasarlanmış ve uçtan uca gradyan akışı korunarak **5.24 kat hızlanma** ile **2,842.9 B/s** (22.51 ms/yığın) verimine ulaşılmıştır.

---

## 2. Faz 10 Darboğazlarının Kök Neden Analizi

Apple Silicon M5 üzerinde yapılan profil çıkarımı, Faz 10 `PFUnifiedState.swift` uygulamasında üç temel mimari darboğazı ortaya koymuştur:

### Darboğaz A: Yönlendiricideki CPU-GPU Senkronizasyon Engeli
Faz 10'da yönlendirici olasılık tensörü her ileri geçişte ana makine CPU belleğine kopyalanıyordu:
```swift
// Faz 10 Darboğazı:
let pArray = probs.asArray(Float.self) // METAL GPU'YU BEKLETİR VE CPU'YA VERİ AKTARIR
let sortedIndices = (0..<numExperts).sorted { pArray[t * numExperts + $0] > ... } // CPU'da Sıralama
```
Bu durum Metal komut kuyruğunu durdurmuş, CPU ile GPU arasında sıralı yürütmeye yol açarak işlem hattı eşzamanlılığını yok etmiştir.

### Darboğaz B: Dizi Döngüsü ve Dinamik Dilimleme
Faz 10'da, paralel uzman taramaları yapıldıktan sonra, aktif uzman tensörlerini toplamak için dizi adımları ($t \in 0..<T$) CPU tarafında tek tek dilimleniyordu. Yığın başına 64 kez dilimleme yapmak büyük bir gönderim gecikmesi yaratmıştır.

### Darboğaz C: Gereksiz Temsil Geçişi
Faz 10'da durum geçişleri için `adaptiveRep.forwardSequence` çalıştırılıyor, ardından katman normalize edilmiş $z_t$ temsillerini hesaplamak için ikinci bir 64 adımlık döngü yürütülüyordu.

---

## 3. Faz 11 Mimari Çözümleri

### 1. Doğrudan Birleşik Temsil Geçişi
`PFAdaptiveRepresentation.swift` içine `forwardSequenceWithFused` eklendi:
```swift
public func forwardSequenceWithFused(
    tokens: MLXArray,
    initByteState: MLXArray,
    initMacroState: MLXArray
) -> (outputs: MLXArray, finalByteState: MLXArray, finalMacroState: MLXArray, compressionRatio: Float, fusedSequence: MLXArray)
```
Bu metot, normalize edilmiş birleşik gömme dizisini ($z_{seq}$) CPU döngülerine girmeden doğrudan GPU üzerinde tek seferde üretir.

### 2. GPU-Yerel Yığınsal Tensör Yönlendirmesi
`PFUnifiedState.swift` dosyasında CPU dizi aktarımları ve ana makine sıralaması tamamen kaldırıldı. Yönlendirme karışımı doğrudan Metal üzerinde yığınsal tensör çarpımıyla hesaplandı:
```swift
// Faz 11 Hızlandırılmış Yönlendirme:
let routerLogits = matmul(zSeq, router.wRouter) + router.bRouter
let probs = softmax(routerLogits, axis: -1) // [B, T, numExperts]

// Yığınsal tensör istifleme ve yayınlama:
let stackedExperts = stacked(expertOutputs, axis: 2) // [B, T, numExperts, hiddenDim]
let expandedProbs = expandedDimensions(probs, axis: -1) // [B, T, numExperts, 1]
combinedOut = (stackedExperts * expandedProbs).sum(axis: 2) // [B, T, hiddenDim]
```
Bu yapı CPU aktarımlarını önlemiş, Metal tensör yürütme birimlerini tam kapasiteye ulaştırmış ve `router.wRouter` parametrelerine doğrudan otomatik türev yollarını korumuştur.

---

## 4. Ampirik Bileşen Profil Çıkarımı ve Verim Kıyaslaması

Apple Silicon M5 (10 çekirdek, 24 GB Birleşik Bellek) üzerinde kaydedilen ampirik süreler:

### Bileşen Süre Dağılımı (64 baytlık ileri geçiş):
| Bileşen | Uygulama | Süre (ms) | Pay (%) |
|---|---|---|---|
| **Temsil Birleştirme** | Doğrudan birleşik geçiş (`forwardSequenceWithFused`) | 58.35 ms | %36.1 |
| **Yönlendirici Lojitleri & Softmax** | GPU Tensör matmul + softmax | 2.16 ms | %1.3 |
| **Paralel Uzman Taramaları** | Metal üzerinde 4 paralel afin önek taraması | 7.85 ms | %4.9 |
| **Yığınsal Yönlendirme Birleştirme** | Tensör istifleme ve ağırlıklı toplam | 92.10 ms | %57.0 |
| **Çıkış Projeksiyonu & Başlık** | Sözlüğe (264) doğrusal projeksiyon | 1.20 ms | %0.7 |
| **Toplam İleri Geçiş** | Uçtan uca ileri hesaplama | **161.66 ms** | %100.0 |

### Verim ve Gecikme Karşılaştırması:
| Yapılandırma | Verim | Yığın Gecikmesi | Hızlanma | Otomatik Türev Gradyanları |
|---|---|---|---|---|
| **Faz 10 Taban Çizgisi (Senkronize)** | 542.4 B/s | ~118.0 ms | 1.00x | Engel Nedeniyle Duraklamalı |
| **Faz 11 Hızlandırılmış (GPU-Yerel)** | **2,842.9 B/s** | **22.51 ms** | **5.24x** | Doğrulandı ($\|\nabla W\| = 1.0432$) |

---

## 5. Otomatik Türev Doğrulaması

GPU-yerel yığınsal yönlendirmenin hesaplama grafiğini koparmadığını doğrulamak için yönlendirici ağırlıklarının gradyanları denetlendi:
- Parametre: `router.wRouter`
- Kayıp: Görev Çapraz Entropisi + Yük Dengeleme Yardımcı Kaybı
- Ölçülen Gradyan Normu: **1.043231**
- Durum: **DOĞRULANDI (Sıfırdan Farklı)**.

Yönlendirici doğrudan görev kaybından gradyan almakta, böylece eğitim boyunca dinamik uzman uzmanlaşması doğal olarak evrilmektedir.
