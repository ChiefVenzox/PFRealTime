# Özlü İki Dilli Diyalog Pekiştirmesi ve 220 Soruluk Değerlendirme (`Bölüm 12, 19, 22`)

**Veri Kümesi Dizini:** `Datasets/dialogue_phase28/conversations_phase28.json`  
**Değerlendirme Motoru:** `PFPhase28BenchmarksAndReasoningEngine` (`Sources/PFTraining/PFPhase28BenchmarksAndReasoning.swift`)

---

## 1. Özlü İnsan Yazımı Diyalog Derlemi Denetimi (`Bölüm 12`)
- **Doğrulanmış İnsan Diyaloğu Ağaçları**: **`2,350`** (`2,200` İngilizce / `150` Türkçe; `synthetic = false`).
- **Ayrı Bayt Muhasebesi**: **`421,244 B` denetimli asistan yanıt baytı** vs **`204,859 B` kullanıcı bağlam baytı** (`626,103 B` toplam).
- **Yanıt Uzunluğu Dağılımı**: Min `10 B`, Ortanca (`P50`) **`143 B`**, `P90` **`268 B`**, Maks **`358 B`** (`%100.0 <= 360 B`), **`%100.0` eksiksiz `<EOS=257>` sonlandırmalı tur** ve doğrulanmış kaydırılmış kayıp maskesi (`shiftedLossMaskVerified = true`).

---

## 2. 220 Soruluk İki Dilli Bağımsız Değerlendirme Süiti (`110 EN + 110 TR`, `Bölüm 19`)

| Model | Yanıt NLL (Genel / EN / TR) | Uzunluk Kontrollü Rank-1 | Eşdeğer Yanıt İsabeti | Tam Eşleşme | Dil Tutarlılığı | `<EOS>` Sonlandırma | Bilinmeyen Soruda Uydurma Oranı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Faz 26 V2 (Adım 176,382)` | `1.8086` (`1.8011 / 1.8161`) | **`%67.73`** | `%0.00` | `%0.00` | `%98.64` | `%0.00` | `%100.0` |
| **`Faz 28 V3-10M-Delta`** | **`1.6905` (`1.6761 / 1.7050`)** | `%63.18` | **`%1.36`** | `%0.00` | **`%99.09`** | **`%17.73`** | `%100.0` |

---

## 3. Zorunlu Düzenlenmemiş Gerçek Üretim Örnekleri (`Bölüm 22`)
Tüm ham bayt dizileri (`greedyRawBytes` ve `temp065RawBytes`) hiçbir filtreleme yapılmaksızın `Evidence/phase28/PHASE_28_MASTER_EVIDENCE.json` içinde saklanmıştır:
- `"Merhaba, nasılsın?"` -> `V3-Delta (T=0.0)`: `"Taşıyan bir yaşarı bulunmamaktadır."` (`EOS=true`)
- `"Yapay zeka nedir?"` -> `V3-Delta (T=0.65)`: `"Örneğin sadeceyle bir tanıma gerekirdir."` (`EOS=true`)
- `"Türkiye'nin başkenti neresidir?"` -> `V3-Delta (T=0.65)`: `"Astronomi olarak güzelir."` (`EOS=true`)
- `"İnsanlar nasıl öğrenir?"` -> `V3-Delta (T=0.0)`: `"Temel önerilmez. Ayrıca bir kısmı yazılır."` (`EOS=true`)
- `"Hello, how are you?"` -> `V3-Delta (T=0.65)`: `"Construction of the constant is a full family of the lows of a the assingly of models..."` (`EOS=false`)

**Dürüst Bilimsel Değerlendirme**: `V3-10M-Delta`, Türkçe yanıtlarda `<EOS=257>` cümle sonlandırmasını ve `%99.09` dil tutarlılığını kazanmış, ancak `0.56 MB` kısa müfredat maruziyeti sonrasında açık uçlu dünya bilgisi sorularında doğru olgusal yanıt üretememekte ve açgözlü İngilizce üretimde tekrar döngüleri sergilemektedir.
