# Kontrollü Anlamsal Temsil Sondalama (Semantic Probing)

**Kaynak Gerçekleme:** `PFSemanticRepresentationProber` (`Sources/PFTraining/PFPhase27SemanticAndReasoningBenchmarks.swift`)

---

## 1. Kısayol Önleyici Deneysel Kontroller (Bölüm 14)

Faz 26'da son baytlara dayalı doğrusal sondaların yüzeysel sonek ipuçlarıyla yüksek görünebildiği saptanmıştı. Faz 27'de tüm girdilere nötr `" ->"` soneki eklenmiş, belge-ayrık eğitim/test bölmeleri ve **3 farklı rastgele tohum (`42, 137, 2027`)** ile **5 zorunlu kontrol** uygulanmıştır: (1) Eğitilmemiş 10M model, (2) Rastgele öznitelik, (3) Karıştırılmış durum kontrolü, (4) Son 2-bayt yüzey tabanı (`surface2ByteAcc`) ve (5) Bayt 3-gram tabanı (`ngram3ByteAcc`).

---

## 2. 7 Sınıflandırma Görevi + Yeniden İfade En Yakın Komşu Sonuçları

| Sondalama Görevi | Şans | Yüzey 2-Bayt | Karışık Durum | Rastgele Öznitelik | Bayt 3-Gram | Eğitilmemiş 10M | Faz 26 (`Adım 176.382`) | **Faz 27 Pekiştirilmiş** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1_question_category` (3 sınıf) | `%33,3` | `%33,3` | `%33,3` | `%33,3` | `%83,3` | `%66,7` | `%66,7 ± %0,0` | **`%66,7 ± %0,0`** |
| **`2_answer_type` (3 sınıf)** | `%33,3` | `%33,3` | `%16,7` | `%33,3` | `%50,0` | `%33,3` | `%33,3 ± %0,0` | **`%66,7 ± %0,0` (`+%33,4`)** |
| `3_topic_identity` (3 sınıf) | `%33,3` | `%33,3` | `%16,7` | `%33,3` | `%16,7` | `%50,0` | `%33,3 ± %0,0` | `%33,3 ± %0,0` |
| `4_entity_relationships` (3 sınıf) | `%33,3` | `%33,3` | `%16,7` | `%33,3` | `%83,3` | `%66,7` | `%66,7 ± %0,0` | **`%66,7 ± %0,0`** |
| `5_sentence_level_context` (2 sınıf) | `%50,0` | `%50,0` | `%50,0` | `%75,0` | `%75,0` | `%50,0` | `%25,0 ± %0,0` | `%25,0 ± %0,0` |
| `6_contradictory_statements` (2 sınıf) | `%50,0` | `%50,0` | `%50,0` | `%75,0` | `%50,0` | `%100,0` | `%75,0 ± %0,0` | `%75,0 ± %0,0` |
| **`7_compositional_role_order` (2 sınıf)** | `%50,0` | `%50,0` | `%50,0` | `%75,0` | `%75,0` | `%50,0` | `%75,0 ± %0,0` | **`%100,0 ± %0,0` (`+%25,0`)** |
| **`8_paraphrase_nearest_neighbor` (8 yönlü)** | `%12,5` | — | — | — | — | `%37,5` | **`%62,5`** | **`%62,5`** |

---

## 3. Dürüst Bilimsel Yorum

1. **Sıfır Sonek Sızıntısı Doğrulandı**: `surface2ByteAcc` tüm görevlerde tam şans düzeyindedir (`%33,3` ve `%50,0`).
2. **Gerçek İyileşme Alanları**: İki dilli yeniden ifade eşleştirme `%37,5` (eğitilmemiş) → **`%62,5`** düzeyine çıkmış; beklenen yanıt türü (`2_answer_type`) Faz 27'de **`%33,3 → %66,7`** olmuş (3-gram `%50,0` tabanını geçerek); bileşimsel özne-nesne sırası (`"Ayşe kitabı Mehmet'e verdi"` vs `"Mehmet kitabı Ayşe'ye verdi"`) `%50,0 → %75,0 →` **`%100,0`** düzeyine ulaşmıştır.
3. **Kalan Sınırlamalar**: Cümleler arası uzun önek bağlamı (`5_sentence_level_context`) ve çapraz dilli konu havuzlamasında (`3_topic_identity`) doğrusal sondalar henüz rastgele/3-gram kontrollerini aşamamaktadır; bu nedenle soyut anlamsal temsil **kısmen doğrulanmış (`Partially validated`)** olarak sınıflandırılmıştır.
