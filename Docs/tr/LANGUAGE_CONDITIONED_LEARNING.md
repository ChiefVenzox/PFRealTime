# Faz 26 — Dil Koşullu Sinirsel Öğrenme (`<SYSTEM_CONTEXT>`)

## 1. Yerel 264 Sembollü Sözlük İçinde Matematiksel Mekanizma
Sözlük boyutunu (`vocabSize = 264`) değiştirmeden ve çıktı baytlarına sabit karakter filtresi uygulamadan İngilizce/Türkçe dil karışmasını azaltmak amacıyla `PFLanguageConditioningEngine`, mevcut `263` (`<SYSTEM_CONTEXT>`) kontrol sembolünü kullanan 9 sembollü bir önek uygular:
- İngilizce öneki: `[263] + UTF8("LANG=EN\n")` (`lossMask = 0.0`)
- Türkçe öneki: `[263] + UTF8("LANG=TR\n")` (`lossMask = 0.0`)

## 2. Eşit Maruziyetli Kontrollü Ablasyon (60 Adım, `120.020` Gözetimli Bayt)
Aynı `Checkpoints/phase25_unified_10m/best_validation` başlangıç ağırlıklarından:

| Ölçüt | Koşulsuz (`p = 0,0`) | Dil Koşullu (`p = 0,85`) | Aşama 6 Üretim Sonrası (`+2.779` adım) |
|---|---:|---:|---:|
| Birleşik Doğrulama NLL | `2,3255` | `2,3276` | **`1,9878`** |
| İngilizce Doğrulama NLL | `2,0883` | `2,1053` | **`1,9365`** |
| Türkçe Doğrulama NLL | `2,5627` | `2,5498` | **`2,0391`** |
| Dil Tutarlı İstem Sayısı (`/ 24`) | `16 / 24` | `15 / 24` | **`18 / 24` koşulsuz / `17 / 24` koşullu** |
| Dizi İçi Dil Geçiş Sayısı (24 istem toplamı) | `36` | `36` | **`8` koşulsuz / `9` koşullu** |

## 3. Bilimsel Değerlendirme
1. **60 Adımlık Kısa Ablasyon**: Yalnızca `60` adımda (`120 KB`) yeni etkinleştirilen `embedding[263]` vektörü Türkçe doğrulama kaybını hafifçe iyileştirmiş (`2,5627 -> 2,5498`), ancak kod geçiş sayısını tek başına değiştirmemiştir (`36 vs 36`).
2. **`+2.779` Adım (`5,55 MB` Yeni Maruziyet) Sonrası**: 24 zorunlu istemdeki toplam dizi-içi dil geçişi **`36`'dan `8–9` seviyesine (`4x` azalma)** düşmüş; Doğrusal Sonda V2 Dil Kimliği ayrımı `%85,8`'den **`%93,5`** seviyesine (`2` baytlık yüzey taban çizgisinin `+39,2` puan üzerine) yükselmiştir.
3. **Kalan Sınır**: `"nedir?"` ile biten kısa Türkçe soru istemlerinde (`#15`, `#20`, `#21`) İngilizce ansiklopedik devam eğilimi sürmektedir; `LANG=TR` durum çekicisinin tam ayrışması için 8 saatlik uzun süreli eğitim gereklidir.

Sınıflandırma: **Kısmen doğrulandı**.
