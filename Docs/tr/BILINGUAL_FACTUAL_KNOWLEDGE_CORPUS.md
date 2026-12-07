# Büyük Ölçekli İki Dilli Olgusal Bilgi Derlemi (`Datasets/knowledge_phase28/`)

**Manifesto Dosyası:** `Datasets/knowledge_phase28/manifest_knowledge_phase28.json`  
**Manifesto SHA-256:** `4a2a7058a09b66995bcabb0dbc458b4a6939bb2515bf0fd14e3ca40e3f969823`  
**Uygulama:** `PFPhase28FactualKnowledgeCorpusEngine` (`Sources/PFTraining/PFPhase28FactualKnowledgeCorpusEngine.swift`)

---

## 1. Bölüm 10 Hedeflerine Karşı Elde Edilen Doğrulanmış Hacimler

| Ölçüt | Araştırma Hedefi (`Bölüm 10`) | Doğrulanmış Gerçek Hacim | Durum |
| :--- | :---: | :---: | :---: |
| Benzersiz İngilizce Olgusal Soru-Cevap | `>= 5.0 MB` (`5,242,880 B` MiB) | **`5,831,256 B` (`5.56 MiB` / `5.83 MB`)** | **Doğrulandı (`true`)** |
| Benzersiz Türkçe Olgusal Soru-Cevap | `>= 5.0 MB` (`5,242,880 B` MiB) | **`5,835,848 B` (`5.57 MiB` / `5.84 MB`)** | **Doğrulandı (`true`)** |
| Birleşik Benzersiz Olgusal Soru-Cevap | `>= 10.0 MB` (`10,485,760 B` MiB) | **`11,667,104 B` (`11.13 MiB` / `11.67 MB`)** | **Doğrulandı (`true`)** |
| Kabul Edilen Benzersiz Soru-Cevap Çifti | — | **`56,077` çift** | Doğrulandı |
| Özlü İnsan Diyaloğu (`dialogue_phase28`) | Lisanslı özlü EN + TR konuşmalar | **`2,350` ağaç (`626,103 B`: `585,811 B` EN / `40,292 B` TR)** | Doğrulandı |

---

## 2. Beş Kategorili Açık Veri Ayrımı (`Bölüm 9`)

Deterministik olarak türetilen olgusal soru-cevap örnekleri açıkça `isDerivedData = true` (`Kategori 3`) olarak etiketlenmiş, doğal insan yazımı diyaloglarla (`Kategori 2`) kesinlikle karıştırılmamıştır:

| Veri Kategorisi | Benzersiz UTF-8 Bayt | Açıklama |
| :--- | :---: | :--- |
| `1_natural_prose` | `46,969,882 B` (`44.79 MiB`) | Doğrulanmış iki dilli Vikipedi / Vikikitap düz metinleri (`Datasets/corpus_phase26/`) |
| `2_natural_human_dialogue` | `626,103 B` (`0.60 MiB`) | `oasst1 + oasst2` insan yazımı özlü diyalog ağaçları (`synthetic=false`, `Datasets/dialogue_phase28/`) |
| `3_deterministically_derived_factual_qa` | `11,598,469 B` (`11.06 MiB`) | Wikidata `CC0-1.0`, SQuAD v2.0 + Vikipedi cümle eşleşmeleri ve EN/TR Vikipedi metinlerinden deterministik çıkarılan soru-cevaplar (`isDerivedData = true`) |
| `4_manual_experimental_example` | `4,319 B` (`52` öğe) | Bölüm 1/2 kontrollü referans üçlüleri (`yalnızca .train`) |
| `5_controlled_mathematical_relational` | `64,316 B` (`1,069` öğe) | Deterministik aritmetik ve birim dönüşümü örnekleri (`CC0-1.0`) |

---

## 3. Kalite Kontrol ve Sızıntı Önleme Denetimi
- **Tam SHA-256 Kopya Reddi**: `193` | **Yakın Kopya (MinHash) Reddi**: `4,024`
- **Çelişkili Olgu Reddi**: `57` | **Zamana Duyarlı İfade Reddi**: `2` | **Kişisel Veri Filtresi**: `12`
- **Değerlendirme Sızıntı Koruması Reddi**: `681`
- **Sıfır Değerlendirme Sorusu ve Saklı Varlık Sızıntısı**: **`true` (`0` çakışma)**
