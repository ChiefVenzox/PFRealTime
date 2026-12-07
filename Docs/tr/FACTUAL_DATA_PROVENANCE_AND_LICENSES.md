# Olgusal Veri Kökeni (Provenans) ve Lisans Denetimi

**Kayıt Kaynağı:** `Datasets/knowledge_phase28/manifest_knowledge_phase28.json` (`sourceAudits` ve `bytesByLicense`)  
**Politika Uyumu:** Dış büyük dil modeli (LLM) tarafından üretilmiş yanıt yoktur (`synthetic=false`); her kayıt için kaynak URL ve lisans atfı korunmuştur.

---

## 1. Kaynak Bazlı Köken ve Lisans Tablosu

| Kaynak Kimliği | Kaynak Adı | Kategori | Lisans | Kabul Edilen Öğe | EN Bayt | TR Bayt | Toplam Benzersiz Bayt |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `wikidata_cc0_structured` | Wikidata Yapılandırılmış Bilgi Grafı (`query.wikidata.org`) | `3_türetilmiş_qa` | `CC0-1.0` | `4,235` | `302,910` | `179,819` | `482,729` |
| `stanford_squad_v2_cc_by_sa` | Stanford SQuAD v2.0 (`rajpurkar.github.io` + Vikipedi cümleleri) | `3_türetilmiş_qa` | `CC-BY-SA-4.0` | `24,873` | `5,000,899` | `0` | `5,000,899` |
| `turkish_wikipedia_cc_by_sa_derived_qa` | Türkçe Vikipedi Deterministik Tanım ve Alt Başlık Soru-Cevapları | `3_türetilmiş_qa` | `CC-BY-SA-4.0` | `21,360` | `0` | `5,100,690` | `5,100,690` |
| `phase25_cleaned_foundation_derived_qa` | Faz 25 Doğrulanmış İki Dilli Ansiklopedik/Teknik Temel | `3_türetilmiş_qa` | `CC-BY-SA-4.0` | `4,487` | `494,873` | `519,131` | `1,014,004` |
| `pfrealtime_disjoint_contextual_curriculum_derived_qa` | Ayrık Bağlamsal Belge Çıkarımı | `3_türetilmiş_qa` | `CC-BY-SA-4.0` | `1` | `0` | `147` | `147` |
| `pf28_verified_reference_anchors` | Kontrollü Referans Üçlüleri (`Bölüm 1/2` eğitim çekirdekleri) | `4_manuel_deney` | `CC0-1.0` | `52` | `2,156` | `2,163` | `4,319` |
| `pf28_controlled_math_rel` | Deterministik Aritmetik ve Birim Dönüşümleri | `5_mat_ilişkisel` | `CC0-1.0` | `1,069` | `30,418` | `33,898` | `64,316` |
| `openassistant_oasst1_oasst2_concise_dialogue28` | OpenAssistant İnsan Yazımı Özlü Diyaloglar (`oasst1 + oasst2`) | `2_insan_diyaloğu` | `Apache-2.0` | `2,350` | `585,811` | `40,292` | `626,103` |

---

## 2. Toplam Lisans Bayt Dağılımı
- **`CC-BY-SA-4.0`**: **`11,115,740 B`** (`%90.42`, yerel `Datasets/knowledge_phase28/` dizininde tam atıfla saklanır).
- **`Apache-2.0`**: **`626,103 B`** (`%5.09`, `Datasets/dialogue_phase28/` içindeki insan yazımı OpenAssistant konuşmaları).
- **`CC0-1.0`**: **`551,364 B`** (`%4.49`, kamu malı Wikidata üçlüleri ve deterministik matematik/birim verileri).
