# Diyalog Eğitimi Sonrası Bilgi Korunumu ve Yıkıcı Unutmanın Önlenmesi

**Kaynak Gerçeklemeler:** `PFDialogueConsolidationEngine.swift`, `Phase27Runner.swift`

---

## 1. Diyalog Pekiştirme Öncesi ve Sonrası Bağımsız Genel Dil Modelleme (Bölüm 20)

| Bağımsız Test Ölçütü (`corpus_phase26/test`) | Kaynak `phase26_best_validation` (`Adım 109.579`) | Referans `phase26_latest` (`Adım 176.382`) | **Pekiştirme Sonrası `phase27_best_combined_validation` (`Adım 110.099`)** | Kaynağa Göre Değişim |
|---|---:|---:|---:|---:|
| **Genel Test NLL (nats)** | `1,4974` | `1,4662` | **`1,4733`** | **`-0,0241` nats (İyileşti!)** |
| **Genel Test BPB** | `2,1604` | `2,1154` | **`2,1256`** | **`-0,0348` BPB (İyileşti!)** |
| **Test Perplexity** | `4,470` | `4,333` | **`4,364`** | **`-0,106` (İyileşti!)** |
| **Sonraki Bayt Top-1 / Top-5 Doğruluk** | `%56,67` / `%84,67` | `%57,60` / `%85,19` | **`%57,09` / `%84,77`** | **`+%0,42` / `+%0,10`** |
| **İngilizce Test NLL / BPB** | `1,4729` / `2,1250` | `1,4682` / `2,1182` | **`1,4354` / `2,0708`** | **`-0,0375` nats (`2,071` BPB!)** |
| **Türkçe Test NLL / BPB** | `1,4829` / `2,1394` | `1,4490` / `2,0904` | **`1,4675` / `2,1172`** | **`-0,0154` nats (`2,117` BPB!)** |
| **Genel Düzyazı Test NLL** | `1,4349` | `1,3914` | **`1,4108`** | **`-0,0241` nats (İyileşti!)** |
| **Yalnızca Diyalog Yanıtı Test NLL** | `1,3834` | `1,3277` | **`1,3527`** | **`-0,0307` nats (İyileşti!)** |

---

## 2. Tekrarsız Aşırı Uyum Deneyleriyle Karşılaştırma

- **`%100` Diyalog / `%0` Genel Tekrar (`phase27_supervised_learnability`)**: `160` örnekte `%96,9` ezberleme sağlasa da açık sorularda dil tutarlılığını `%98,1 → %79,8` düzeyine düşürmüş ve şablon çökmesine yol açmıştır.
- **`%90` Diyalog / `%10` Genel Tekrar (`lr=2e-4`, Tanısal Çalıştırma #1)**: Genel test NLL değerini `1,4662 → 1,6085` (`+0,1423` nats) bozarak yıkıcı unutmaya neden olmuştur.
- **`%30` Diyalog / `%70` Genel Tekrar + Çapa Düzenlileştirme (`λ=0,03`, Seçilen Üretim Ayarı)**: **Sıfır unutma** ile genel test NLL değerini `1,4974 → 1,4733` (`İngilizce 2,071` BPB, `Türkçe 2,117` BPB) düzeyine iyileştirirken diyalog yanıt NLL değerini düşürmüş ve `<EOS>` sonlandırmayı `%0 → %24,0` seviyesine çıkarmıştır.
