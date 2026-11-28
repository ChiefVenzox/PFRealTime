# `PFUnifiedNeuralArchitectureV2-10M` ve Birleşik Ölçeklendirme Yol Haritası

[`PFUnifiedNeuralArchitectureV2_10M.swift`](../../Sources/PFNeural/PFUnifiedNeuralArchitectureV2_10M.swift) içerisinde **10.130.329 eğitilebilir parametre** (hedef aralık: `9,5M–10,5M`) ile gerçek birleşik mimari olarak inşa edilmiştir:

- **Gömme Katmanı**: `[264, 512]` (`135.168` parametre).
- **`PFAdaptiveMemoryV6` (`2.956.161` parametre)**: 5 zaman ölçekli bant (Hızlı `0,41B`, Orta `1,46B`, yeni **Sözdizimsel İfade Bandı `24,0B`**, Yavaş `8,79B+`, Ultra-Yavaş `2.980B`) + `128x256` ilişkisel anahtar-değer matris belleği $M_t$.
- **Bağlam-Modülasyonlu Hiyerarşik Aşamalar (`768 -> 1152 -> 1536`, `5.782.272` parametre)**: Bellek çıktısı her üç aşamayı aktif olarak koşullandırır.
- **1,02 Milyar Parametreli Hedefin Korunması**: `PFRT-1B-Parallel-Dense-27L` (**1.020.836.616** parametre) korunmuş; `PFUnifiedScalingRoadmap` içinde uygulanan birleşik modeller (`874K V1`, `10,13M V2`) ile planlanan birleşik ölçekler (`50M`, `124M`, `250M`, `500M`, `1,02B`) açıkça ayrıştırılmıştır.
