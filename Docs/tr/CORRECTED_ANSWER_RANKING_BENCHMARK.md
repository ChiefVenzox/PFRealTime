# Faz 27 Konuşma Yanıt Sıralama Paradoksunun Adli Çözümü (`Bölüm 18`)

**Uygulama:** `Sources/PFTraining/PFPhase28BenchmarksAndReasoning.swift` içinde `evaluateHistoricalAndCorrectedRanking`  
**Koruma Politikası:** Tarihsel Faz 27 kıyaslama ölçütleri değiştirilmeden korunmuş ve düzeltilmiş uzunluk kontrollü ölçütlerle yan yana raporlanmıştır.

---

## 1. Tarihsel Sıralama Düşüşünün Matematiksel Nedeni

Faz 27'de diyalog pekiştirmesi yanıt NLL değerini iyileştirirken (`1.8118 -> 1.6065`) tarihsel `104` soruluk Rank-1 başarısını `%68.27`'den `%29.81`'e düşürmüştü. Adli inceleme bunun iki birleşik ölçüm yanlılığından kaynaklandığını kanıtlamıştır:
1. **Çeldirici Uzunluk Dengesizliği ve `<EOS=257>` Etkisi**: Faz 26 modeli `<EOS=257>` üretmediğinden (`%0.0`), kısa çeldiricilerde yüksek `<EOS>` cezası ortalama NLL'yi şişirerek referans yanıtı yapay biçimde öne çıkarıyordu. Diyalog eğitimi `<EOS=257>` olasılığını öğrettiğinde kısa genel çeldiriciler düşük NLL'li `<EOS>` sembolünden orantısız biçimde avantaj sağladı.
2. **Ham Toplam Log-Olabilirlik Yanlılığı**: Normalize edilmemiş toplam NLL (`%12.50–%16.35`) her zaman en kısa bayt dizisini seçer.

---

## 2. Tarihsel ve Düzeltilmiş Uzunluk Kontrollü Sonuçlar (`104` Soru)

| Model Kontrol Noktası | Tarihsel Faz 27 Rank-1 (Korunan) | Düzeltilmiş Uzunluk Kontrollü Rank-1 (`%33.3` Şans) | `<EOS>` Öncesi Salt İçerik Rank-1 | Ham Toplam Log-Lik Rank-1 | Ortalama Yanıt NLL | `<EOS>` Sonlandırma |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Faz 26 V2 Latest (Adım 176,382)` | `%68.27` | `%47.12` | `%43.27` | `%16.35` | `1.8118` | `%0.00` |
| `Faz 27 V2 Diyalog Pekiştirmeli` | `%29.81` | `%45.19` | **`%44.23`** | `%12.50` | **`1.6065`** | **`%24.04`** |
| `Faz 28 V3-10M-Delta Adayı` | `%37.50` | `%44.23` | `%43.27` | `%13.46` | `1.7134` | `%20.19` |

Çeldirici uzunlukları dengelendiğinde ve `<EOS>` etkisi ayrıştırıldığında (`Pre-EOS Rank-1`), görünürdeki `-%38.46` çöküş tamamen ortadan kalkmakta (`%43.27` vs `%44.23` vs `%43.27`) ve üç model de `%33.33` şans düzeyinin `+10..11` puan üzerinde yer almaktadır.
