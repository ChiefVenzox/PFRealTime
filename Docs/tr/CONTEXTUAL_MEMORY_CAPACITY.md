# Bağlamsal İlişki Öğrenimi, Ufuk Ölçekleme ve Bellek Kapasitesi

**Uygulama:** `PFPhase28BenchmarksAndReasoningEngine` (`Sources/PFTraining/PFPhase28BenchmarksAndReasoning.swift`)  
**Toplam İstatistiksel Değerlendirme:** **`3,000` ayrık test değerlendirmesi (mimari başına `1,000` deneme x `3` tohum)**

---

## 1. Eşleştirilmiş Çok Tohumlu `1,000` Denemelik Bağlamsal İlişki Çalışması (`Bölüm 14`)

`V2-10M` ve `V3-10M-Delta`, birebir aynı `Adım 176,382` başlangıç omurgası, aynı `PFFP32MetalAdamW` eniyileyicisi, aynı `240` adım (`lr = 4.0e-4`, `B = 8`) ve aynı `[101, 202, 303]` tohumlarıyla eğitilerek `1,000` ayrık test sorusunda karşılaştırılmıştır:

| Görev Ailesi (`200` Test / Tohum) | `V2-10M` Ort ± Std | `V3-10M-Delta` Ort ± Std | Eşleştirilmiş Fark (`V3 - V2`) |
| :--- | :---: | :---: | :---: |
| `1_kv_and_multi_association` | `%8.33 ± %1.31` | **`%10.50 ± %2.94`** | **`+%2.17`** |
| `2_delayed_and_distractor_resistance` | `%7.17 ± %2.05` | **`%7.17 ± %0.24`** | `%0.00` (`8.6x` daha düşük varyans) |
| `3_substitution_and_multihop` | `%12.17 ± %4.73` | **`%13.33 ± %3.70`** | **`+%1.17`** |
| `4_implication_and_role_reversal` | `%36.00 ± %1.22` | **`%39.83 ± %1.65`** | **`+%3.83`** |
| `5_arithmetic_and_compositional` | `%1.00 ± %0.71` | **`%1.67 ± %1.03`** | **`+%0.67`** |
| **Genel Ortalama (`1,000` Test)** | `%12.93 ± %1.47` | **`%14.50 ± %1.35`** | **`+%1.57`** |

---

## 2. Çoklu İlişki Kapasitesi (`1..32` Eşzamanlı Çift, `Bölüm 15`)
- **`V3-Delta` Top-1 Geri Çağırma**: `1, 2, 4, 8, 16, 32` eşzamanlı çiftin **tamamında `%100.0`**.
- **`V2-Seçici Silme` Top-1 Geri Çağırma**: `1..4` çiftte `%100.0`, `8` çiftte **`%56.25`**, `16` çiftte **`%6.25`**, `32` çiftte **`%0.00`**.

---

## 3. Dengelenmiş Bağlam Ufku Taraması (`16B..4096B`)
Sözcüksel sıklık yanlılığını ortadan kaldıran simetrik çiftlerle `Durum Sıfırlama Kontrolü` tam **`%50.0`** şans düzeyinde sabitlenmiş; her iki model `16..256 B` eğitim penceresinde `%62.5–%75.0` başarı göstermiş, ancak `<= 288 B` parçalarla eğitildiklerinde `>= 1,024 B` mesafede `%50.0` şans düzeyine gerilemiştir. Uzun menzilli uçtan uca geri çağırma için sürdürülebilir eğitimde `>= 1,024 B` parça uzunluğu gereklidir.
