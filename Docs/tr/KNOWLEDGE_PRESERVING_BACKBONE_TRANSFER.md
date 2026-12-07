# Bilgi Koruyucu Omurga Aktarımı (`V2 Adım 176,382 -> V3-10M-Delta`)

**Kaynak Kontrol Noktası:** `Checkpoints/phase26_production_10m/latest/` (`Adım 176,382`, `264,045,372` denetimli bayt, SHA-256 `4a2bbaa70ecb72827fd63eb6077fcf787326c9d84a911325a38b4a0a5e199e4e`)  
**Uygulama:** `PFUnifiedNeuralArchitectureV3_10M_Delta.swift` ve `PFPhase28TrainingAndCurriculumEngine.swift`

---

## 1. Omurga Aktarımı Sırasında Elde Edilen Adli Bulgu

Tanı Koşusu #1 sırasında `ctxBottleneckDim = 128` kullanılması, `V2-10M` modelindeki `ctxBottleneckDim = 96` tensörlerinin (`wMemCtxBottleneck [1280, 96]` ve `wCtxToStage3 [96, 1536]`, toplam `270,336` öğrenilmiş parametre) aktarılmasını engellemiş ve `t = 0` doğrulama NLL değerini `2.1518`'e yükseltmişti. `ctxBottleneckDim = 96`, `mem_` önekleri ve ReLU aktivasyonları hizalandığında **`10,064,665 / 10,130,713` (`%99.35`)** uyumlu parametre birebir aktarılmış, yalnızca **`66,048` (`%0.65`)** yeni Delta parametresi başlatılmıştır.

---

## 2. Yol İnterpolasyonu ve Sıfırıncı Adım Varyans Kalibrasyonu

| İnterpolasyon Ölçeği ($\alpha$) | `0.00` (Sadece 5 Bant) | `0.08` | `0.22` | `0.50` | `1.00` (Kalibresiz) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sıfırıncı Adım Genel Doğrulama NLL | `1.8481` | `1.8440` | **`1.8387`** | `1.8394` | `1.8951` |

$\alpha = 0.00$ noktasında dahi doğrulama NLL değerinin `1.8481` (`V2`'de `1.6610`) olması, `Adım 176,382`'deki seçici silme matrisinin tek başına **`0.1871` nats** dil modelleme bilgisi taşıdığını kanıtlar. Bu nedenle bellek dinamiği değiştiğinde `t = 0` anında tam sıfır kayıp iddia edilmemeli, ortak adaptasyon uygulanmalıdır.

---

## 3. Dört Koşullu Aktarım Karşılaştırması

| Koşul | Aktarılan Parametre | Adaptasyon Adımı | Genel Val NLL | EN Val NLL | TR Val NLL | JSD (nats) | Bağıl Logit Hatası |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. Orijinal V2 Üretim (Adım 176,382)` | `10,130,329` (`%100`) | `0` | **`1.6610`** | `1.6588` | `1.6688` | `0.0000` | `0.0000` |
| `2. Rastgele Başlatılmış V3` | `0` (`%0`) | `0` | `5.6597` | `5.6633` | `5.6414` | `0.6185` | `1.0005` |
| `3. Omurgası Aktarılmış V3 (t = 0)` | **`10,064,665` (`%99.35`)** | `0` | **`1.8440`** | **`1.7871`** | **`1.8718`** | **`0.0535`** | **`0.0762`** |
| `4. V3 + Aşama A Bellek Isınması` | `10,064,665` | `120` (`7.01 sn`) | `2.1824` | `1.8373` | `2.2681` | `0.1195` | `0.1157` |
| `5. V3 + Aşama B–D Ortak Adaptasyon` | `10,064,665` | `500` (`35.73 sn`) | **`1.7712`** | **`1.7109`** | **`1.7475`** | — | — |

Omurga aktarımı rastgele başlatmaya kıyasla `t = 0` anında **`3.8157` nats** (`5.6597 -> 1.8440`) kazanç sağlamış, `Aşama B–D` ortak adaptasyonu ise doğrulama NLL değerini **`1.7712`** (`P26` bağımsız testte `1.6364`) seviyesine indirmiştir.
