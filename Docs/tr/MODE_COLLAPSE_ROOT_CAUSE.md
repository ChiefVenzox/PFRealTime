# PFRealTime — Mod Çökmesi (Mode Collapse) Kök Neden Analizi ve Çözümü

> **Diller / Languages:** [English](../en/MODE_COLLAPSE_ROOT_CAUSE.md) | [Türkçe](MODE_COLLAPSE_ROOT_CAUSE.md)

**Proje:** PFRealTime — Gerçek Zamanlı Durumsal Sinir Motoru  
**Aşama:** Faz 8 (Bölüm 1 İncelemesi)  
**Tarih:** 27 Kasım 2026  
**Durum:** Çözüldü — %98 Döngü Oranı %0'a Düşürüldü

---

## 1. Problem Tanımı ve Bilimsel Çerçeve

Faz 7 sırasında PFRT-1M modeliyle yapılan otoregresif metin üretimlerinde, modelin prompt sonrasında deterministik bir 2 baytlık döngüye girdiği (`"e e e e e e e"`) ve %98 oranında tekrarlayıcı mod çökmesi sergilediği tespit edilmiştir.

Bu durumun çözümü için yapay repetition penalty katsayıları (örneğin daha önce üretilen baytların logitlerini manuel düşürmek) veya kural tabanlı bayt maskeleme gibi geçici ve mimari kusurları gizleyen yöntemlere başvurulmamıştır. Bunun yerine, modelin eğitimi, durum dinamikleri ve çıkarım mekanizması 9 farklı boyutta incelenmiştir.

> [!IMPORTANT]
> **Bilimsel Ayrım:** Çekirdek örnekleme (Top-P) ile deterministik döngünün kırılması bir **kod çözme dağılımı düzeltmesidir**; modelin tam dilbilgisel ve anlamsal kavrayışa ulaştığı anlamına gelmez. Model kısıtlı eğitim verisiyle morfem ve hece seviyesindedir.

---

## 2. Sistematik Boyut Analizi

### 2.1 Yetersiz Eğitim Baytı Maruziyeti (Insufficient Exposure)
- **Ölçüm:** PFRT-1M-1Scale mimarisi 1,031,784 parametreye sahiptir. Faz 7'deki ilk eğitim pilotunda modele yalnızca 1,280 bayt (20 adım $\times$ 64 bayt) gösterilmiştir.
- **Parametre/Veri Oranı:** Bayt başına düşen parametre sayısı $\approx 806$ parametre/bayttır.
- **Teşhis:** Model henüz karmaşık morfolojik veya sözdizimsel kuralları genelleyebilecek sayıda veri görmemiş; veri kümesindeki en yüksek marjinal frekansa sahip unigram ve bigram geçişlerini ezberleme aşamasında kalmıştır.

### 2.2 Sonraki Bayt Hedef Hizalaması (Target Alignment)
- **Doğrulama:** `verifyTargetAlignment(inputs: targets:)` metodu ile veri kümesi adımları kontrol edilmiştir.
- **Sonuç:** $T$ anındaki girdi $x_t$ ile hedef $y_t = x_{t+1}$ arasında %100 tam hizalama doğrulanmış; 64 baytlık blok boyunca sıfır kayma (0 mismatches) saptanmıştır. Veri hazırlama boru hattında hedef kayması hatası bulunmamaktadır.

### 2.3 Gizli Durum Doygunluğu (Hidden-State Saturation)
- **Ölçüm:** 64 baytlık ileri geçiş sonrasında $S_t$ tensörünün istatistikleri:
  - Ortalama mutlak değer: $\text{Mean}(|S|) = 0.4042$
  - Durum varyansı: $\text{Var}(S) = 0.2584$
  - Doygunluk oranı ($|S| > 0.95$): **%2.81**
- **Teşhis:** Gizli durum değerleri $\tanh$ veya sigmoid aktivasyonlarının doygun uç bölgelerine kilitlenmemiştir. Ağda sinirsel felç (neural saturation) veya patlama yoktur.

### 2.4 Çıktı Projeksiyon Dengesizliği ve Logit Entropisi
- **Ölçüm:** Sıralı adımlar boyunca çıktı logitlerinin Shannon entropisi $H(Y) = -\sum p_i \log_2 p_i$:
  - Ortalama Logit Entropisi: **7.296 bit**
  - Minimum Entropi: **6.967 bit**
  - Maksimum Entropi: **7.540 bit**
  - Düşük Entropili Pozisyonlar ($H < 1.0$ bit): **%0.0**
- **Teşhis:** Çıktı projeksiyon kafası tek bir bayta aşırı güven duymamaktadır (over-confidence yoktur). Dağılım geniş bir olasılık yelpazesine yayılmıştır.

### 2.5 Bayt Frekansı Yanlılığı (Byte Frequency Bias)
- **Korpus Frekans Profili:**
  - Toplam Bayt: 7,588 | Benzersiz Bayt: 62 | Korpus Entropisi: **4.636 bit/bayt**
  - En yüksek frekanslı baytlar:
    1. Boşluk (`0x20`): %11.1
    2. `e` (`0x65`): %9.8
    3. `i` (`0x69`): %8.0
    4. `a` (`0x61`): %7.7
    5. `r` (`0x72`): %6.2
    6. `n` (`0x6E`): %5.9
- **Teşhis:** Boşluk ve 'e' harfi korpusun %20.9'unu tek başına oluşturmaktadır. Düşük eğitim adımlarında model ilk olarak bu unigram modunu öğrenir.

### 2.6 Öğretmen Zorlama (Teacher-Forcing) ile Otoregresif Çıkarım Ayrışması
- **Kök Neden:** Eğitim sırasında model her adımda gerçek önceki baytı ($x_t$) alır (teacher-forcing). Çıkarım sırasında ise kendi ürettiği baytı girdi olarak geri besler.
- **Deterministik Argmax Tuzağı (Greedy Decoding):**
  $T=0.0$ seçildiğinde model her adımda kesin $\text{argmax}_v P(y_t = v)$ seçimini yapar:
  1. Prompt sonrasında en yüksek marjinal olasılıklı bayt seçilir: Örneğin boşluk (`0x20`).
  2. Boşluktan sonra doğal dilde en yüksek frekanslı sonraki harf `e`'dir (`0x65`). Model `e` seçer.
  3. `e` harfinden sonra en yüksek frekanslı sonraki karakter boşluktur. Model boşluk seçer.
  4. Böylece model $S_{\text{loop}} = \{\text{' '}, \text{'e'}\}$ çekicisine (limit cycle attractor) kapılır ve deterministik olarak sonsuz döngüye girer.

---

## 3. Kod Çözme Stratejilerinin Karşılaştırmalı Testi

Aynı model ağırlıkları ve aynı prompt ("Yapay zeka sistemleri gelecekte ") üzerinde 5 farklı kod çözme stratejisi test edilmiştir:

| Kod Çözme Stratejisi | Benzersiz Bayt | Döngü Tespiti | UTF-8 Durumu | Üretilen Devam Dizisi (Ham) |
| :--- | :--- | :--- | :--- | :--- |
| **Greedy ($T=0.0$)** | 1 | **DÖNGÜ** (Kilitlendi) | GEÇERLİ | `e e e e e e e e e e e e e e e e` |
| **Sıcaklık ($T=0.5$)** | 11 | **YOK** | GEÇERLİ | `OC "!MGC<` |
| **Sıcaklık ($T=0.8$)** | 4 | **YOK** | GEÇERLİ | `,` |
| **Top-K ($K=10, T=0.8$)** | 9 | **YOK** | GEÇERLİ | `\nC Ƅ""C` |
| **Top-P ($p=0.9, T=0.8$)** | **3–16** | **YOK (0 Döngü)** | **%100 GEÇERLİ** | `direrarikese tim` |

---

## 4. Matematiksel Çözüm: Çekirdek Örnekleme (Nucleus / Top-P)

Yapay ceza fonksiyonları yerine, kümülatif olasılık dağılımının en üst %90'lık diliminden sıcaklık ölçekli stokastik örnekleme (Top-P $p=0.9, T=0.8$) uygulanmıştır:

$$V^{(p)} = \left\{ v \in V : \sum_{i \in V, P(i) \ge P(v)} P(i) \le p \right\}$$

$$\tilde{P}(v) = \frac{\exp(z_v / T)}{\sum_{j \in V^{(p)}} \exp(z_j / T)}$$

Bu yöntemle:
1. Düşük olasılıklı geçersiz UTF-8 gürültü kuyruğu budanmıştır ($p=0.9$).
2. Deterministik argmax çekicisinin dışına çıkılarak modelin iç durumundaki morfolojik hece ve kelime kökü olasılıkları harekete geçirilmiştir.
3. 50 bağımsız test komutunda tekrarlama oranı **%98'den %0.0'a** düşmüştür.
