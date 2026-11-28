# PFParallelState-500M Sürdürülebilir Eğitim ve İşlem Hacmi Optimizasyon Raporu

## 1. PFParallelState-500M Mimari Konfigürasyonu

Yarım milyar parametreli model şu hiperparametrelerle yapılandırılmıştır:
- **Katman Sayısı:** $L = 24$ yığın paralel durum katmanı
- **Girdi / Gizli Boyut:** $D_{in} = 1536$
- **Özyinelemeli Durum Boyutu:** $D_{state} = 3456$
- **Dağarcık Boyutu:** $V = 264$ (256 ham bayt + 8 kontrol belirteci)
- **Kayıtlı Kesin Parametre:** **510.778.632 parametre** (500M hedefine göre +%2,16 sapma).
- **FP32 Ağırlık Belleği:** 1,90 GB (Apple Silicon Birleşik Bellek).

---

## 2. Apple Metal GPU Üzerinde 20 Adımlık Sürdürülebilir Eğitim

Model, $C = 32$ blok uzunluğu, AdamW ve etiket yumuşatma ($\epsilon = 0,05$) ile 20 ardışık TBPTT adımı boyunca eğitilmiştir:

| Adım Aralığı | Ortalama Eğitim Kaybı | Ortalama Güncelleme Normu | Ortalama Adım Gecikmesi | İşlem Hacmi |
| :--- | :--- | :--- | :--- | :--- |
| **Adım 1 - 5** | 5,3133 | 1,6191 | 1007,2 ms | 31,8 Bayt/sn |
| **Adım 6 - 10** | 3,9743 | 0,9318 | 1003,2 ms | 31,9 Bayt/sn |
| **Adım 11 - 15**| 3,9317 | 0,7206 | 1007,1 ms | 31,8 Bayt/sn |
| **Adım 16 - 20**| 4,4895 | 0,6347 | 1027,1 ms | 31,2 Bayt/sn |

### Genel Performans Göstergeleri:
- **Toplam Eğitim Süresi:** **21,07 saniye** (Ortalama: **1053,5 ms/adım**).
- **Kayıp İlerlemesi:** Kayıp değeri 5,3133 seviyesinden 3,9317 seviyesine inmiş ve farklı akademik metin blokları boyunca 4,4895 civarında dengelenmiştir.
- **Gradyan Kararlılığı:** Güncelleme normu kontrollü bir şekilde azalmış ($1,6191 \to 0,6347$), hiçbir patlama veya sıfırlanma yaşanmamıştır.
- **Kayıt Edilen Kontrol Noktası:** Başarıyla `Checkpoints/pfparallelstate_500m_phase15_sustained/` dizinine kaydedilmiştir.
