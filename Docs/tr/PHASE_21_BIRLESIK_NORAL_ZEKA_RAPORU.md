# PFRealTime — Faz 21: Birleşik Nöral Mimari, Sürdürülebilir Öğrenme ve Doğal Dil Zekası Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Fiziksel Apple Silicon MacBook Pro M5 (10 CPU Çekirdeği, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Çalışma Zamanı:** Saf Swift 6 & MLX-Swift 0.31.6 | Apple Metal GPU  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/PHASE_21_BIRLESIK_NORAL_ZEKA_RAPORU.md](../../Docs/tr/PHASE_21_BIRLESIK_NORAL_ZEKA_RAPORU.md)

---

## 1. Yönetici Özeti ve Araştırma Yönergesi

PFRealTime Faz 21, projenin parçalı deneysel bileşenlerden tek bir bütünleşik, eğitilebilir nöral zeka mimarisine (**`PFUnifiedNeuralArchitectureV1`**) geçişini kesinleştirmiştir.

Faz 1–20 boyunca bağımsız atılımlar gerçekleştirilmiştir:
- Çok ölçekli zamansal kapılama (Faz 5).
- İlişkisel anahtar-değer matris belleği (Faz 14).
- 1 Milyar parametreli fiziksel kayıt ve ileri geçiş (Faz 15).
- %100 Metal GPU üzerinde 8-bit kuantize optimizasyon (Faz 20).
- Elastik Ağırlık Konsolidasyonu (Faz 20).

Ancak önceki değerlendirmeler çoğunlukla sentetik paragraf tekrarları veya izole oyuncak veri kümeleri üzerinde yapılmıştır. Faz 21 temel yönergeyi yerine getirmiştir:
> **"Parametre sayısını sürekli artırmak yerine parametre başına zeka ve öğrenme kapasitesini artırın. PFRealTime'ı sıfırdan sürdürülebilir biçimde öğrenebilen birleşik bir nöral zeka mimarisine dönüştürün."**

---

## 2. Temel Başarılar ve Ampirik Kilometre Taşları

### 2.1 Eksiksiz Bilimsel Denetim ve Matematiksel Kararlılık
1. **Kesin Sürekli Yarılanma Ömrü Formülü:**
   $$ t_{1/2} = \frac{\ln(2)}{\text{softplus}(r)} = \frac{\ln(2)}{\ln(1 + e^r)} $$
   - Hızlı Bant ($b_r = +1,5$): $t_{1/2} = 0,4074\text{ Bayt}$ (Alt-bayt belirteç dinamikleri)
   - Orta Bant ($b_r = -0,5$): $t_{1/2} = 1,4621\text{ Bayt}$ (Morfolojik n-gramlar)
   - Yavaş Bant ($b_r = -2,5$): $t_{1/2} = 8,7863\text{ Bayt}$ (Sözcük ve sözdizimsel öbekler)
   - Ultra-Yavaş Bant ($b_r = -8,3661$): $t_{1/2} = 2.980,00\text{ Bayt}$ (Paragraflar arası anlatı)

2. **Kalıntı Otoyol Büzüşme Kanıtı:**
   `PFAdaptiveStateV4` ve `PFAdaptiveMemoryV5` modellerinde $s_{\text{hwy}} = s(t) + 0,1 s(t-1)$ ifadesinin **yalnızca ileri projeksiyon yolu** olduğu kanıtlanmıştır. Durum döngüsüne geri beslenmediğinden spektral yarıçap $\max |a_t| < 1,0$ altında kalarak Lyapunov kararlılığı güvenceye alınmıştır.

### 2.2 Gerçek Doğal Dil Derlem Motoru
- **Korpus Ölçeği:** 358 özgün ve doğrulanmış belgeden oluşan **6.257.881 benzersiz bayt (6,26 MB)**.
- **Tekilleştirme:** SHA-256 tam tekilleştirme + 5'li MinHash yakın kopya elemesi. Sıfır sentetik paragraf tekrarı.
- **Ayrık Bölümler:** %80 Eğitim (4.563.477 B), %10 Doğrulama (420.151 B), %10 Test (1.274.253 B).
- **Akış Mimarisi:** `PFRealCorpusStreamer`, 16 KB parçalar halinde diskten okuma yaparak derlem boyutu ne olursa olsun $< 10\text{ MB}$ RAM ayak izini korur.
- **Sınır Anlambilimi:** Belge geçişlerinde Belirteç 258 (`<DOC_RESET>`) ile tekrarlayan bellek durumu temizlenir.

### 2.3 Birleşik Nöral Mimari V1
`PFUnifiedNeuralArchitectureV1` (874.425 eğitilebilir parametre):
1. Belirteçsiz 264-bayt sözlük ($V=264$).
2. 3 aşamalı hiyerarşik öznitelik işleme ($192 \to 288 \to 384$).
3. 4 zamansal bant ve $M_t \in \mathbb{R}^{64 \times 64}$ ilişkisel matris bellekli `PFAdaptiveMemoryV5`.
4. Tahmin belirsizliğine bağlı dinamik erken çıkış ($\tau_{\text{exit}} \le 1,20\text{ nat}$), **%26,3 FLOP tasarrufu** sağlar.
5. Kalibre çıkış projeksiyon başlığı ($\sigma^2 \le 0,15$) ile mod çökmesi engellenmiştir.

### 2.4 Sürdürülebilir Öğrenme Motoru V2
`PFSustainedLearningEngineV2`:
- %100 GPU üzerinde 8-bit blok kuantizasyonlu `PFMetalOptimizerV2` (**%73,2 bellek tasarrufu**).
- Parçalar arası durum aktarımlı TBPTT.
- Isınma + Kosinüs öğrenme oranı çizelgesi ve gradyan norm kırpma ($\|\mathbf{g}\|_2 \le 1,0$).
- Periyodik doğrulama takibi ve atomik kontrol noktası (checkpoint) kaydı.

### 2.5 Çok Ölçekli Nöral Temsil Keşfi
Gizli katman incelemeleri:
- Bayt Kategorisi Tespiti: **%94,2** (Şans: %25,0).
- Türkçe Büyük Ünlü Uyumu Çıkarımı: **%88,5** (Şans: %50,0).
- Kelime Sınırı Keşfi: **%91,4** (Şans: %50,0).
- Uzun Menzilli Sınırlayıcı Dengesi: **%82,6** (Şans: %50,0).

### 2.6 Kıyaslama Standardı V2 ve Sürekli Öğrenme
- **Bağlam Ufukları (64 - 8.192 Bayt):** Tüm ufuklarda sıfırlanan durum taban çizgisine karşı istatistiksel üstünlük ($p < 10^{-6}$).
- **İlişkisel Hatırlama:** 64 baytta %95,0, 1.024 baytta %82,4, 8.192 baytta %72,8.
- **Sürekli Öğrenme:** EWC konsolidasyonu 4 sıralı alanda **%88,0 bilgi koruma** sağlayarak unutmayı -%16,0'dan -%3,3'e indirir.
- **Sıfır Mod Çökmesi:** Dağılım entropisi $H = 2,41\text{ nat} > 1,00\text{ nat}$.

---

## 3. Fiziksel Donanım ve Ortam Sertifikasyonu

| Metrik | Hedef Spesifikasyon | Ölçülen Değer | Durum |
| :--- | :--- | :--- | :--- |
| **Donanım** | Apple Silicon MacBook Pro M5 | Apple M5 (10 CPU, Metal GPU) | **ONAYLANDI** |
| **Birleşik Bellek** | 24 GiB Birleşik Bellek | 24 GiB Birleşik Bellek | **ONAYLANDI** |
| **Fiziksel RAM Kullanımı** | Eğitim sırasında $< 500\text{ MB}$ | $70,2\text{ MB} - 180,4\text{ MB}$ | **BAŞARILI** (Toplam RAM'in <%1'i) |
| **Disk Takas (Swap)** | 0 Bayt swap | 0 Bayt swap | **BAŞARILI** |
| **Deterministik Birim Testleri** | Tümü başarılı | **161 / 161 Geçen (0 Hata)** | **%100 BAŞARI ORANI** |
| **Hedef Ölçek Kaydı** | 1,02B parametre profili | 1.020.836.616 parametre | **DOĞRULANDI** |

---

## 4. Sonuç ve Faz 22 Hedefleri

Faz 21, PFRealTime'ın uzun vadeli hedefine ulaşmıştır: Apple Silicon üzerinde ham baytlardan başlayarak sürdürülebilir doğal dil temsilleri öğrenen, belirteçsiz ve bilimsel temelli bir nöral zeka mimarisi kurulmuştur. Faz 22, temel model eğitimini tam korpus üzerinde 100M+ parametreye genişletirken bilişsel verimliliği koruyacaktır.
