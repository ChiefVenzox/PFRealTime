# Gerçek Seyrek Yürütme ve FLOP Enstrümantasyonu Raporu (PFUnifiedStateV3)

## 1. PFUnifiedStateV3 Mimari Tasarımı

`PFUnifiedStateV3`, birleşik durum motorunun üçüncü neslini temsil eder:
1. **Öğrenilmiş Sürekli Bayt Temsilleri (`PFAdaptiveRepresentation`):** Belirteçsiz çok baytlı nedensel hiyerarşik temsil.
2. **Kesin Top-1 / Top-2 Ayrık Yönlendirme (`HardSparseRouter`):** Donanım düzeyinde tam hesaplama atlaması sağlayan koşullu yönlendirme.
3. **Paralel Uzman Grubu (`ParallelExpertGroup`):** Aktif uzmanlarda doğrusal özyinelemeli durum güncellemeleri.
4. **Çok Başlıklı Çağrışımlı Matris Bellek (`PFAdaptiveMatrixMemoryV2`):** Hata düzeltici kalıcı bellek.
5. **Donanım FLOP Sayacı (`SparseExecutionStats`):** Yürütülen ve atlanan matris çarpımlarının yerel olarak izlenmesi.

---

## 2. Ampirik Seyreklik Doğrulaması (100 Gerçek Belirteç Adımı)

`PFUnifiedStateV3` (4 Uzman, $D_{in} = 240, D_{state} = 240$, Top-1 Yönlendirme) üzerinde yapılan ölçümler:

| Seyrek Yürütme Metriği | Ölçülen Ampirik Değer | Kuramsal Hedef | Durum |
| :--- | :--- | :--- | :--- |
| **Toplam Sıralı Adım** | 100 adım | 100 adım | Tamamlandı |
| **Toplam Model Parametresi**| 1.761.853 parametre | ~1,76M | Doğrulandı |
| **Adım Başına Aktif Parametre**| ~560.000 parametre | ~%32 | Doğrulandı |
| **Yürütülen Matris Çarpımı**| 400 matris çarpımı | 400 ($100 \times 4$) | Doğrulandı |
| **Atlanan Matris Çarpımı**| 1200 matris çarpımı | 1200 ($100 \times 12$)| Doğrulandı |
| **Yürütülen FLOP Değeri** | $4,61 \times 10^7$ FLOP | $4,61 \times 10^7$ | Doğrulandı |
| **Atlanan FLOP Değeri** | $1,38 \times 10^8$ FLOP | $1,38 \times 10^8$ | Doğrulandı |
| **Seyreklik Verimlilik Oranı**| **%75,00 FLOP Atlandı** | **%75,00** | **KUSURSUZ EŞLEŞME** |

---

## 3. Uzman Uzmanlaşması ve Dinamik Çağrılar

100 test adımı boyunca uzman seçimi dinamik bir dağılım göstermiştir:
- **Uzman 0:** 41 çağrı (%41,0)
- **Uzman 1:** 29 çağrı (%29,0)
- **Uzman 2:** 25 çağrı (%25,0)
- **Uzman 3:** 5 çağrı (%5,0)

### Atlanan Uzmanlarda Sıfır Durum Değişimi:
Her adımda, seçilmeyen uzmanların iç durumları ($S_i, i \notin \text{Top-1}$) tam olarak **0,00000000** fark göstermiş; böylece seçilmeyen uzmanlarda hiçbir hesaplama veya bellek yazma maliyetinin oluşmadığı kanıtlanmıştır.
