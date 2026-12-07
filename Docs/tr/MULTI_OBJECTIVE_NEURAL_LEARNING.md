# Çok Amaçlı Sinirsel Öğrenme ve Dört Aşamalı Müfredat Çalışması (`Bölüm 13, 20, 21`)

**Uygulama:** `PFPhase28TrainingAndCurriculumEngine` (`Sources/PFTraining/PFPhase28MigrationMultiObjectiveAndCurriculum.swift`)

---

## 1. Çok Amaçlı Gradyan Girişimi Denetimi (`Bölüm 13`)

Eşleştirilmiş `[2 x 256]` yığınlarda ölçülen düzleştirilmiş gradyan normları ve kosinüs benzerlikleri:
- **Gradyan Normları**: $\|g_{\text{LM}}\|_2 = \mathbf{12.8344}$, $\|g_{\text{QA}}\|_2 = \mathbf{9.2778}$, $\|g_{\text{context}}\|_2 = \mathbf{17.9826}$
- **Kosinüs Benzerlikleri**: $\cos(g_{\text{LM}}, g_{\text{QA}}) = \mathbf{+0.1217}$, $\cos(g_{\text{LM}}, g_{\text{context}}) = \mathbf{+0.0289}$, $\cos(g_{\text{QA}}, g_{\text{context}}) = \mathbf{-0.1040}$.

| Ablasyon Kolu | $(\lambda_{\text{LM}}, \lambda_{\text{QA}}, \lambda_{\text{ctx}}, \lambda_{\text{ret}})$ | Genel Val NLL | Olgusal QA Val NLL | Bağlamsal Val NLL | Birleşik Skor |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1_lm_only` | `(1.00, 0.00, 0.00, 0.00)` | `1.9227` | `2.0076` | `3.8729` | `2.3425` |
| `2_lm_plus_qa` | `(0.45, 0.55, 0.00, 0.00)` | **`1.8902`** | `1.8218` | `3.5647` | `2.2011` |
| **`3_lm_qa_context` (Seçilen)** | **`(0.35, 0.40, 0.25, 0.00)`** | `1.8922` | `1.8035` | **`2.5933`** | **`2.0014`** |
| `4_lm_qa_context_retention` | `(0.35, 0.40, 0.25, 0.04)` | `1.9098` | **`1.7780`** | `2.7323` | `2.0281` |

---

## 2. Dört Aşamalı Müfredat ve Eşzamanlı Karma Amaç Karşılaştırması (`Bölüm 20`)

| Aşama | Adım | Denetimli Bayt | Hız (`B/s`) | Genel Val NLL | EN / TR Val BPB | Olgusal Val NLL | Diyalog Val NLL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Aşama A — Delta Bellek Adaptasyonu` | `120` | `96,000` | **`13,693.6`** | `2.1824` | `2.651 / 3.272` | `2.1318` | `1.5407` |
| `Aşama B — Olgusal İlişki Öğrenimi` | `120` | `107,686` | `12,385.2` | `1.8546` | `2.517 / 2.705` | `1.7890` | `1.4818` |
| `Aşama C — Bağlamsal Akıl Yürütme` | `120` | `88,581` | `9,503.9` | `1.8040` | `2.501 / 2.601` | `1.7462` | `1.4718` |
| **`Aşama D — Konuşma Pekiştirmesi`** | `140` | `123,293` | `11,515.5` | **`1.7712`** | **`2.468 / 2.521`** | `1.7244` | **`1.4605`** |
| `Eşzamanlı Karma Temel Çizgi` | `200` | `142,018` | `9,236.3` | `1.7922` | `2.513 / 2.553` | **`1.6969`** | `1.4640` |

Aşamalı müfredat (`Aşama A -> D`), eşzamanlı karma eğitime kıyasla daha iyi genel dil (`1.7712` vs `1.7922`) ve diyalog (`1.4605` vs `1.4640`) doğrulama kaybı üretmiştir. Bağımsız `Faz 26` testinde `V2` `1.5103` NLL (`2.179` BPB) ve `V3-10M-Delta` kısa adaptasyon sonrası `1.6364` NLL (`2.361` BPB, `Δ = +0.1261` nats) elde etmiştir.
