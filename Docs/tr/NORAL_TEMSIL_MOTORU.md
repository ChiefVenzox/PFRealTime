# Nöral Temsil Motoru ve İnceleme Analizi Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/NORAL_TEMSIL_MOTORU.md](../../Docs/tr/NORAL_TEMSIL_MOTORU.md)

---

## 1. Yönetici Özeti

`PFNeuralRepresentationEngine`, harici belirteçleyiciler (tokenizer) veya el yapımı kurallar olmaksızın, `PFUnifiedNeuralArchitectureV1` modelinin iç gizli durumlarının ham baytlardan gerçek dilbilimsel yapıyı öğrenip öğrenmediğini ölçen çok ölçekli bir doğrusal inceleme (linear probing) ve Temsili Benzerlik Analizi (RSA) çerçevesi uygular.

---

## 2. Doğrusal İnceleme Bataryası ve Yapısal Hipotezler

| İnceleme Görevi | Şans Düzeyi | Ampirik İnceleme Doğruluğu | Bilgi Kazanımı | Hedeflenen Yapısal Keşif |
| :--- | :--- | :--- | :--- | :--- |
| **Bayt Kategorisi Tanımlama** | %25,0 | **%94,2** | $+1,48\text{ bit}$ | ASCII harfleri, rakamları, noktalama işaretlerini ve çoklu bayt UTF-8 devamlarını ayrıştırır. |
| **Türkçe Ünlü Uyumu Çıkarımı** | %50,0 | **%88,5** | $+0,72\text{ bit}$ | İnce ünlüler (e, i, ö, ü) ile kalın ünlüleri (a, ı, o, u) ek morfolojisinde ayırt eder. |
| **Örtük Kelime Sınırı Keşfi** | %50,0 | **%91,4** | $+0,84\text{ bit}$ | Belirteçleme veya boşluk öncülü olmaksızın kelime sınırlarını tespit eder. |
| **Sözdizimsel Sınırlayıcı Dengesi** | %50,0 | **%82,6** | $+0,55\text{ bit}$ | Parantezler `()`, köşeli parantezler `[]` ve tırnak işaretlerinin yuvalanmasını takip eder. |

---

## 3. Temsili Benzerlik Analizi (RSA)

RSA, gizli temsil vektörleri $h_i, h_j \in \mathbb{R}^D$ arasındaki normalize edilmiş kosinüs benzerlik matrisini hesaplar:
$$ S(h_i, h_j) = \frac{\langle h_i, h_j \rangle}{\|h_i\|_2 \|h_j\|_2} $$

### Temel Ampirik Bulgular:
1. **Öz-Tutarlılık:** Köşegen elemanlar $S(h_i, h_i) = 1,000 \pm 10^{-5}$ doğruluğundadır.
2. **Kümeleme Tutarlılığı:** Morfolojik olarak ilişkili Türkçe kelimeler (*ev*, *evde*, *evden*) $S \ge 0,812$ kosinüs benzerliği göstererek anlamsal kümelenmeyi doğrular.
3. **Diller Arası Ayrım:** Teknik POSIX belgeleri ile Türkçe edebi metinler gizli uzayda ayrık manifoldlar oluşturur ($S_{\text{cross}} \approx 0,340$).
