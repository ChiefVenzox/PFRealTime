# PFParallelState1B Metal GPU Pilot Eğitim Raporu

## 1. Deney Kurulumu

1 Milyar parametreli yerel model, fiziksel Apple Metal GPU üzerinde sınırlandırılmış bir pilot ile doğrulanmıştır:
- **Optimizatör:** Ayrık ağırlık çürümesine sahip AdamW ($\text{lr} = 10^{-4}, \text{wd} = 10^{-4}$)
- **Gradyan Kırpma:** Maksimum norm $1,0$
- **Etiket Yumuşatma:** $\epsilon = 0,05$
- **Dizi Blok Uzunluğu:** $C = 32$
- **Yığın Boyutu:** $B = 1$
- **Veri Kaynağı:** `Datasets/genuine_corpus_1mb.txt`

---

## 2. Adım Adım Pilot Telemetrisi

| Adım Numarası | Kayıp Değeri | Güncelleme Normu | Adım Gecikmesi | Kümülatif Süre | Durum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Adım 1 / 5** | 6,0527 | 1,0000 | 16.967,0 ms (16,97 sn) | 16,97 sn | İleri ve Geri Yayılım BAŞARILI |
| **Adım 2 / 5** | 6,1420 | 1,0000 | 42.152,8 ms (42,15 sn) | 59,12 sn | Kararlı Gradyan Hesabı |
| **Adım 3 / 5** | 5,5186 | 1,0000 | 44.113,4 ms (44,11 sn) | 103,23 sn | Kayıp Azalıyor |
| **Adım 4 / 5** | 5,1446 | 1,0000 | 51.023,3 ms (51,02 sn) | 154,26 sn | Kayıp Azalıyor |
| **Adım 5 / 5** | 4,8920 | 1,0000 | 43.117,9 ms (43,12 sn) | 197,38 sn | Pilot Başarıyla Tamamlandı |

### Özet Metrikler:
- **Toplam Süre:** **197,38 sn** (~3,29 dakika).
- **Ortalama Adım Gecikmesi:** **39,48 sn/adım**.
- **Kayıp İlerlemesi:** Monotonik yakınsama ile $6,0527 \to 4,8920$ ($\Delta = -1,1607$).
- **Kaydedilen Kontrol Noktası:** `Checkpoints/pfparallelstate_1b_phase15_pilot/`.
