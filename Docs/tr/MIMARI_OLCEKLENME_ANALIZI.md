# Mimari Ölçeklenme ve Parametre Verimliliği Analiz Raporu

**Yazar:** PFRealTime Otonom Araştırma Çekirdeği  
**Ortam:** Apple Silicon MacBook Pro M5 (10 Çekirdek, 24 GiB Birleşik Bellek, macOS Darwin 25.6.0)  
**Doğrulama Tarihi:** 28 Kasım 2026  
**Belge Bağlantısı:** [Docs/tr/MIMARI_OLCEKLENME_ANALIZI.md](../../Docs/tr/MIMARI_OLCEKLENME_ANALIZI.md)

---

## 1. Yönetici Özeti

Faz 21, 24 GiB Birleşik Belleğe sahip fiziksel Apple Silicon M5 üzerinde 1M parametreden 1,02B parametreye uzanan birleşik bir ölçeklenme rotası tesis etmiştir. Model büyümesi kaba kuvvetle parametre artırmak yerine, **Parametre Başına Zeka (IPP)** yasalarıyla (bilgi kazanımı, bellek ufku ve adaptif hesaplama verimliliği) yönetilmektedir.

---

## 2. Parametre Ölçeklenme Hiyerarşisi

| Mimari Profil | Yapılandırma Kimliği | Toplam Eğitilebilir Parametre | Katman Sayısı | Gizli Durum Boyutu | Zirve Bellek (FP32 / 8-Bit) | Hedeflenen Yetenek |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PFUnified-1M** | `pfrt1M_unified_v1` | **874.425** | 3 Aşama + Bel | $192 \to 288 \to 384$ | $3,5\text{ MB} / 0,9\text{ MB}$ | Gerçek zamanlı bayt zekası, düşük gecikme |
| **PFRT-10M** | `pfrt10M_parallel_single` | **9.470.728** | 1 Katman | 1.792 | $37,9\text{ MB} / 10,1\text{ MB}$ | Yüksek verimli uç cihaz çıkarımı |
| **PFRT-50M** | `pfrt50M_parallel_single` | **46.803.208** | 1 Katman | 4.096 | $187,2\text{ MB} / 49,7\text{ MB}$ | Sözdizimsel ve morfolojik akıcılık |
| **PFRT-124M** | `pfrt124M_parallel` | **126.499.080** | 12 Katman | 1.792 | $506,0\text{ MB} / 134,4\text{ MB}$ | Diller arası çok paragraflı bağlam |
| **PFRT-500M** | `pfrt500M_parallel` | **510.778.632** | 24 Katman | 3.456 | $2,04\text{ GB} / 0,54\text{ GB}$ | Karmaşık akıl yürütme ve kod üretimi |
| **PFRT-1B Hedef** | `pfrt1B_parallel_dense` | **1.020.836.616** | 27 Katman | 4.608 | $4,08\text{ GB} / 1,08\text{ GB}$ | Temel model ölçeğinde zeka |

---

## 3. Fiziksel Apple Silicon M5 Bellek Bütçesi Analizi

24 GiB Birleşik Belleğe sahip M5 MacBook Pro üzerinde:
- **İşletim Sistemi ve Çerçeve Tabanı:** ~4,2 GiB.
- **Kullanılabilir Bellek:** ~19,8 GiB.
- **1B Model Parametreleri (FP16/BF16):** $1,021 \times 10^9 \times 2\text{ bayt} \approx 2,04\text{ GiB}$.
- **Optimizatör Durumları (PFMetalOptimizerV2 8-bit):** $\approx 2,17\text{ GiB}$ (FP32 AdamW $8,17\text{ GiB}$ yerine).
- **Aktivasyon Tamponları (Yığın 1, Parça 64):** $\approx 0,35\text{ GiB}$.
- **Net Eğitim Ayak İzi:** $\approx 4,56\text{ GiB}$ ($>15\text{ GiB}$ boş alan bırakarak diske takas/swap yapılmasını tamamen engeller).
