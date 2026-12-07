# Dondurulmuş 5 Bölümlü Olgusal Genelleme ve Anlamsal Temsil Kıyaslaması

**Dondurulmuş Kıyaslama Dosyası:** `Datasets/knowledge_phase28/frozen_eval_5partitions.json` (`150` soru: bölüm başına `30` soru, `%50 EN / %50 TR`)  
**Uygulama:** `PFPhase28FrozenFactualBenchmark` ve `PFPhase28BenchmarksAndReasoningEngine`

---

## 1. Beş Bağımsız Değerlendirme Bölümünde Olgusal Genelleme Sonuçları (`Bölüm 11`)

| Dondurulmuş Bölüm (`N = 30`, `15 EN + 15 TR`) | `V2` Üretim İsabeti | `V3-Delta` Üretim İsabeti | `V2` Uzunluk Eşleşmeli Rank-1 (`%33.3` Şans) | `V3-Delta` Uzunluk Eşleşmeli Rank-1 | `V2` Yanıt NLL | `V3-Delta` Yanıt NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_seen_fact_unseen_wording` (Görülmemiş İfade) | `%0.00` | `%0.00` | `%43.33` | **`%53.33` (`+%10.0`)** | `1.5134` | **`1.4646`** |
| `2_seen_entity_unseen_relation` (Görülmemiş İlişki) | `%0.00` | `%0.00` | `%33.33` | `%33.33` | `1.6298` | **`1.5142`** |
| `3_unseen_combination_learned_relations` (Görülmemiş Bileşim) | `%0.00` | **`%6.67`** | `%30.00` | `%23.33` | `2.3217` | **`2.0165`** |
| `4_completely_withheld_closed_book` (Tamamen Saklı Olgu) | `%3.33` | `%3.33` | `%16.67` | `%33.33` (şans) | `2.0765` | **`1.8895`** |
| `5_in_context_supplied_fact` (Bağlamda Verilen Olgu) | `%0.00` | `%0.00` | `%10.00` | `%10.00` | `2.6301` | **`2.2267`** |

`V3-10M-Delta`, eğitimde görülen olguların görülmemiş soru ifadelerinde (`Bölüm 1`) 3 seçenekli uzunluk dengeli sıralama başarısını **`%43.33 -> %53.33`** düzeyine çıkarmış ve **beş bölümün tamamında** hedef yanıt NLL değerini düşürmüştür. Tamamen saklı kapalı kitap olgularda (`Bölüm 4`) `%33.33` şans seviyesinde kalması sıfır sızıntıyı doğrular.

---

## 2. Dokuz Boyutlu Anlamsal Temsil ve Üretim Eşleşmesi (`Bölüm 16`)
Parafraz değişmezliğinde en yakın komşu başarısı `%62.5` (`%12.5` şans ve `%50.0` 3-gram kontrolünün üzerinde) ölçülmüştür; ancak eşleştirilmiş açık uçlu kavram üretim doğruluğu kısa maruziyet altında `%0.0` kaldığından doğrusal sonda ayrışabilirliği tek başına anlamsal anlama kanıtı sayılmamıştır.
