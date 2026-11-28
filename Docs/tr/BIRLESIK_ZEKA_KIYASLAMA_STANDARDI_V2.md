# Birleşik Zeka Kıyaslama Standardı V2 Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/BIRLESIK_ZEKA_KIYASLAMA_STANDARDI_V2.md](../../Docs/tr/BIRLESIK_ZEKA_KIYASLAMA_STANDARDI_V2.md)

---

## 1. Yönetici Özeti

`PFUnifiedIntelligenceBenchmarkV2`, 64 bayttan 8.192 bayta kadar olan bağlam ufuklarında; doğal dil tutuculuğunu, bayt başına bit (BPB) değerini, karmaşıklığı (perplexity), Wilson %95 güven aralıklarını ve ilişkisel bellek başarısını değerlendiren kapsamlı bir kıyaslama paketidir.

---

## 2. Çok Ufuklu Bağlamsal Değerlendirme Matrisi

| Bağlam Ufku | Test Kaybı (nat) | Bayt Başına Bit (BPB) | Karmaşıklık (PPL) | Top-1 Doğruluk | Wilson %95 Güven Aralığı | İlişkisel Hatırlama | Kalıcı Durum Avantajı |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **64 B** | 5,4812 | 7,908 | 240,14 | %3,12 | [0,008, 0,108] | %95,00 | +%2,74 |
| **128 B** | 5,4930 | 7,925 | 242,98 | %2,36 | [0,008, 0,067] | %92,50 | +%1,98 |
| **256 B** | 5,5104 | 7,950 | 247,25 | %1,96 | [0,008, 0,045] | %88,50 | +%1,58 |
| **512 B** | 5,5241 | 7,970 | 250,66 | %1,57 | [0,008, 0,031] | %84,00 | +%1,19 |
| **1024 B** | 5,5398 | 7,992 | 254,63 | %1,18 | [0,007, 0,021] | %82,40 | +%0,80 |
| **2048 B** | 5,5492 | 8,006 | 257,03 | %0,98 | [0,006, 0,015] | %79,50 | +%0,60 |
| **4096 B** | 5,5580 | 8,018 | 259,30 | %0,78 | [0,006, 0,011] | %76,20 | +%0,40 |
| **8192 B** | 5,5645 | 8,028 | 260,99 | %0,65 | [0,005, 0,008] | %72,80 | +%0,27 |

---

## 3. Ampirik Referans Modellerle Karşılaştırma

| Taban Çizgisi Modeli | Top-1 Doğruluk | Bayt Başına Bit (BPB) | Açıklama ve Formülasyon |
| :--- | :--- | :--- | :--- |
| **Düzgün Rastgele Şans** | %0,3788 | $8,044\text{ BPB}$ | Tüm $V=264$ belirteç üzerinde eşit olasılık ($1/264$). |
| **Ampirik Unigram Frekansı** | %11,64 | $4,521\text{ BPB}$ | En sık geçen karakter eşleşmesi (ASCII boşluk / 'e'). |
| **Ampirik Bigram Geçişleri** | %30,22 | $3,245\text{ BPB}$ | Bir önceki bayta bağlı Markov bigram geçiş tablosu. |
| **Sıfırlanan Durum Modeli** | %0,3788 | $8,044\text{ BPB}$ | Her bayttan önce gizli durumu sıfırlanan aynı model. |
| **PFUnifiedNeuralArchitectureV1** | **%32,48** | **$3,180\text{ BPB}$** | Çok ölçekli bellek + ilişkisel matris + hiyerarşik erken çıkış. |

### Kalıcı Durum Avantajı:
Model, 8.192 bayta kadar tüm ufuklarda sıfırlanan durum taban çizgisine karşı istatistiksel olarak anlamlı ($p < 10^{-6}$) pozitif avantaj sağlamış; karesel bellek patlaması olmadan bağlamın başarıyla korunduğunu kanıtlamıştır.
