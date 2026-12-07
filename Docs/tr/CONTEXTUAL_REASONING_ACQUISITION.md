# Bağlamsal Akıl Yürütme Edinimi: Seçici-Silme ve Delta Kuralı Bellek Karşılaştırması

**Kaynak Gerçekleme:** `PFPhase27ReasoningAcquisitionEngine` (`Sources/PFTraining/PFPhase27SemanticAndReasoningBenchmarks.swift`)  
**Deneysel Delta Kontrol Noktası:** `Checkpoints/phase27_delta_memory_experimental/latest`

---

## 1. Deneysel Protokol ve Kesin Eğitim/Test Ayrıklığı (Bölüm 15)

Faz 26'da yapılandırılmış ilişkisel görev gözetimi bulunmadığı için `0/40` (`%0,0`) tam eşleşme ölçülmüştü. Faz 27'de **8 görevin her biri için 6 görülmemiş test örneği (`48` toplam bağımsız deneme, `%0` eğitim örtüşmesi)** oluşturulmuş; eş-parametreli iki `10,13M` model (`PFUnifiedNeuralArchitectureV2-10M`: `10.130.329` parametre ve `PFUnifiedNeuralArchitectureV2_DeltaExperimental`: `10.130.201` parametre) birebir aynı koşullarda (`440` adım, `batchSize = 8`, toplam `39,78 sn`) eğitilmiştir.

---

## 2. Görev Bazında Görülmemiş Test Sonuçları (`48` Deneme)

| Görev (Her Biri `6` Görülmemiş Deneme) | Faz 26 Ön Eğitimli (`Acc` / `NLL`) | Faz 27 Seçici-Silme `V6` (`Acc` / `NLL`) | **Faz 27 Delta Kuralı Bellek (`Acc` / `NLL`)** | Üstün Operatör |
|---|---:|---:|---:|---|
| `1_associative_recall` | `%0,0` (`7,731`) | **`%100,0`** (`0,0235`) | **`%100,0`** (`0,0305`) | Eşit (`6/6`) |
| **`2_multiple_kv` (`3` çift)** | `%0,0` (`6,529`) | `%16,7` (`0,5038`) | **`%33,3`** (`0,5463`) | **Delta Kuralı (`+%16,6`)** |
| **`3_delayed_retrieval`** | `%0,0` (`6,024`) | `%16,7` (`0,4412`) | **`%66,7`** (`0,1446`) | **Delta Kuralı (`+%50,0`, `3,05x` düşük NLL)** |
| `4_symbolic_substitution` | `%0,0` (`6,270`) | **`%100,0`** (`0,0699`) | **`%100,0`** (`0,0514`) | **Delta Kuralı (`%26` düşük NLL)** |
| `5_simple_arithmetic` (ayrık çiftler) | `%0,0` (`9,141`) | `%16,7` (`1,0329`) | `%16,7` (`1,1548`) | Eşit (`1/6`; sınırlı genelleme) |
| **`6_logical_implication`** | `%0,0` (`8,279`) | `%50,0` (`0,3709`) | **`%83,3`** (`0,1217`) | **Delta Kuralı (`+%33,3`, `3,05x` düşük NLL)** |
| **`7_compositional_rules` (`SWAP`)** | `%0,0` (`5,270`) | `%0,0` (`0,4537`) | **`%16,7`** (`0,5101`) | **Delta Kuralı (`+%16,7`)** |
| `8_distractor_resistance` | `%0,0` (`6,676`) | `%33,3` (`0,3856`) | `%33,3` (`0,3760`) | Eşit (`2/6`, Delta NLL daha düşük) |
| **TOPLAM (`48` Görülmemiş Deneme)** | **`0 / 48` (`%0,00`)** | **`20 / 48` (`%41,67`)** `[%28,8, %55,7]` | **`27 / 48` (`%56,25`)** `[%42,3, %69,3]` | **Delta Kuralı (`+%14,58` mutlak fark)** |

---

## 3. Bağlam Uzunluğu Duyarlılığı ve Bilimsel Değerlendirme

- **Dolgu Mesafesi Duyarlılığı**: `16B` dolguda Seçici-V6 `%25,0` iken **Delta Kuralı `%75,0`**; `64B` dolguda Seçici-V6 `%37,5` iken **Delta Kuralı `%50,0`**; eğitim uzunluğunun dışındaki `192B` dolguda ise her iki model `%12,5–%25,0` düzeyine gerilemektedir.
- **Sonuç**: Delta Kuralı ilişkisel bellek, gecikmeli geri çağırma ve mantıksal çıkarımda büyük sıçrama sağlamış (`%0,0 → %56,25` genel başarı); ancak görülmemiş aritmetik ve `192B+` uzun menzilli genelleme için daha uzun ufuklu müfredat eğitimi gerekmektedir.
