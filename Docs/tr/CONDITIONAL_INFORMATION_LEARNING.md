# Koşullu Bilgi Öğrenimi ve Soru-Koşullandırma Analizi

**Kaynak Gerçekleme:** `PFConditionalInformationEvaluator` (`Sources/PFTraining/PFPhase27SemanticAndReasoningBenchmarks.swift`)

---

## 1. Bilgi Kuramsal Ölçüt Tanımları (Bölüm 11)

Modelin yanıt belirsizliğini gerçekten sorunun içeriğini kullanarak azaltıp azaltmadığını ölçmek için `12` görülmemiş iki dilli soru (`6` EN + `6` TR) üzerinde **7 kontrollü bağlam koşulu** değerlendirilmiştir:

$$\mathrm{IG}_{\text{koşul}}(Q \to A) = \mathrm{NLL}(A \mid Q_{\text{ablasyon}}) - \mathrm{NLL}(A \mid Q_{\text{doğru}})$$

Pozitif $\mathrm{IG}_{\text{koşul}}$ değeri, doğru soru kaldırıldığında veya bozulduğunda gerçek yanıt üzerindeki şaşkınlığın arttığını kanıtlar. Ayrıca ilk yanıt baytı Jensen-Shannon Iraksaması (`JSD`), 4 seçenekli Rank-1 doğruluğu ve yeniden ifade edilmiş sorular arasındaki gizli durum kosinüs benzerliği ölçülmüştür.

---

## 2. Ölçülen 7 Koşullu Ablasyon Matrisi

| Koşul / Ölçüt | `phase26_best_validation` (`Adım 109.579`) | `phase26_latest` (`Adım 176.382`) | `phase27_best_combined_validation` | `phase27_supervised_learnability` |
|---|---:|---:|---:|---:|
| **`correct_question` Ortalama Yanıt NLL** | `1,9495` | `1,9740` | **`1,7479`** | **`1,1250`** |
| **`empty_question` NLL (`IG` nats)** | `2,1469` (`+0,1973`) | `2,1749` (`+0,2009`) | `1,8778` (`+0,1299`) | `1,7517` (**`+0,6267`**) |
| **`random_question` NLL (`IG` nats)** | `2,2259` (`+0,2764`) | `2,3254` (`+0,3514`) | `1,9604` (`+0,2126`) | `2,0320` (**`+0,9070`**) |
| **`unrelated_question` NLL (`IG` nats)** | `2,0591` (`+0,1096`) | `2,0440` (`+0,0700`) | `1,8209` (`+0,0730`) | `1,5771` (**`+0,4521`**) |
| **`contradictory_question` NLL (`IG` nats)** | `1,9613` (`+0,0118`) | `1,9805` (`+0,0065`) | `1,7562` (`+0,0084`) | `1,1945` (**`+0,0695`**) |
| **`shuffled_question_bytes` NLL (`IG` nats)** | `1,9454` (`-0,0041`) | `1,9674` (`-0,0066`) | `1,7416` (`-0,0063`) | `1,2455` (**`+0,1205`**) |
| **`paraphrased_question` NLL (`IG` nats)** | `1,9420` (`-0,0075`) | `1,9855` (`+0,0115`) | `1,7490` (`+0,0011`) | `1,1921` (`+0,0671`) |
| **İlk Sembol JSD (`doğru` vs `boş`)** | `0,0853` nats | `0,0827` nats | `0,0600` nats | **`0,5730` nats** |
| **4 Seçenekli Aday Yanıt Rank-1 Doğruluğu** | `%25,00` | **`%33,33`** | **`%33,33`** | **`%50,00`** |
| **Yeniden İfade Temsil Kosinüsü** | `0,9904` | `0,9787` | `0,9864` | `0,5341` |
| **Açgözlü Görülmemiş Tam Eşleşme** | `%0,00` | `%0,00` | `%0,00` | **`%25,00`** |

---

## 3. Bilimsel Sonuçlar

1. **Bayt Sırası Duyarlılığı (`shuffled_question_bytes`)**: Hem Faz 26 kontrol noktalarında hem de kısa süreli `phase27_best_combined_validation` modelinde karıştırılmış soru baytları ile doğru soru arasındaki NLL farkı sıfıra yakındır (`~ -0,006` nats). Bu bulgu, `PFAdaptiveMemoryV6` yavaş bantlarının (`sSlow`, `sUltra`) sorudaki sözcük dağarcığı örtüşmesini yakaladığını (`boş soruya` göre `+0,13..+0,20` nats kazanç), ancak yoğun gözetimli soru-cevap eğitimi (`phase27_supervised_learnability`, karıştırılmış baytlarda **`+0,1205` nats** kayıp artışı ve **`0,5730` nats** ilk-bayt JSD) uygulanmadıkça ince dizisel sıra bilgisini zayıf tuttuğunu kanıtlamaktadır.
2. **Yeniden İfade Değişmezliği**: `phase27_best_combined_validation`, `paraphrased_question` koşulunda doğru soruyla neredeyse aynı NLL değerini (`1,7490` vs `1,7479`) korurken genel yanıt NLL değerini `-0,2261` nats iyileştirmiştir.
