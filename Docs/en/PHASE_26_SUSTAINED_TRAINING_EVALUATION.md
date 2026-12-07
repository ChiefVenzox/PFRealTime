# Evaluation of Sustained Phase 26 Pretraining (`Step 49,579 → 176,382`)

**Source Checkpoints Audited:** `Checkpoints/phase26_production_10m/{best_validation,latest,graceful_shutdown}`  
**Immutable Backup Verified:** `backups/phase26_sustained_baseline/phase26_production_10m/`

---

## 1. Checkpoint Integrity & State Audit

All three sustained Phase 26 checkpoints were audited in `PFPhase27ForensicSuite.auditSustainedPhase26Baseline()` without modifying any weight or state file:

| Checkpoint Category | Global Step | `weights.bin` SHA-256 | Non-Finite Params | Cumulative Exposure | Unique Corpus Exposed | Learning Rate | Recurrent State L2 Norm | TR Dialogue Epochs |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `best_validation` | `109,579` | `065b66b152f30a9854950af66065e1a70f196cc14560f13a1a64140854bf75a4` | `0` | `130,750,868 B` | `47,572,487 B` (`99.59%`) | `2.4215e-4` | `228.59` | `22` |
| `latest` | `176,382` | `4a2bbaa70ecb72827fd63eb6077fcf787326c9d84a911325a38b4a0a5e199e4e` | `0` | `264,045,372 B` | `47,768,880 B` (`100.00%`) | `2.1622e-4` | `192.50` | `46` |
| `graceful_shutdown` | `176,382` | `4a2bbaa70ecb72827fd63eb6077fcf787326c9d84a911325a38b4a0a5e199e4e` | `0` | `264,045,372 B` | `47,768,880 B` (`100.00%`) | `2.1622e-4` | `192.50` | `46` |

- `backupWeightsSHA256MatchesSource`: **`true`**
- `preservedSourceCheckpointsUntouched`: **`true`** (re-verified at completion of Phase 27)
- `optimizer_8bit.bin`, `recurrent_state.bin`, `scheduler_state.json`, `shapes.json`, and `metadata.json`: **`true`** across all three bundles.

---

## 2. Independent Held-Out Test Comparison (`best_validation` vs `latest`)

Per Section 5, neither checkpoint was assumed superior without direct evaluation on the fixed held-out `Datasets/corpus_phase26/test` partition and historical `Datasets/corpus_phase25/test` partition:

| Metric | `best_validation` (`Step 109,579`) | `latest` (`Step 176,382`) | Delta (`latest - best_val`) |
|---|---:|---:|---:|
| **Phase 26 Held-Out Overall Test NLL (nats)** | `1.4974` | **`1.4662`** | **`-0.0312`** |
| **Phase 26 Held-Out Overall Test BPB** | `2.1604` | **`2.1154`** | **`-0.0450`** |
| **Phase 26 Held-Out Perplexity** | `4.470` | **`4.333`** | **`-0.137`** |
| **Phase 26 Held-Out Top-1 / Top-5 Accuracy** | `56.67%` / `84.67%` | **`57.60%` / `85.19%`** | **`+0.93%` / `+0.52%`** |
| **English Held-Out Test NLL / BPB** | `1.4729` / `2.1250` | **`1.4682` / `2.1182`** | **`-0.0047` / `-0.0068`** |
| **Turkish Held-Out Test NLL / BPB** | `1.4829` / `2.1394` | **`1.4490` / `2.0904`** | **`-0.0339` / `-0.0490`** |
| **General Prose Held-Out Test NLL** | `1.4349` | **`1.3914`** | **`-0.0435`** |
| **Dialogue Response-Only Held-Out Test NLL** | `1.3834` | **`1.3277`** | **`-0.0557`** |
| **Historical Phase 25 Test NLL / BPB** | `1.1256` / `1.6238` | **`1.0656` / `1.5374`** | **`-0.0600` / `-0.0864`** |
| **104-Question Conversational Rank-1 Accuracy** | `52.88%` | **`68.27%`** | **`+15.39%`** |

### Scientific Interpretation
Although online validation NLL on a small rolling sample dipped slightly lower at `Step 109,579` (`1.4190` vs `1.4462` at `Step 176,382`), comprehensive evaluation across `24,576` strided held-out test bytes proves that **continued sustained pretraining to `Step 176,382` (`264.05 MB` exposure) monotonically improved general English, general Turkish (`2.090` BPB), response-only dialogue NLL (`1.3277`), historical retention (`1.537` BPB), and candidate answer discrimination (`68.27%` Rank-1)**.

---

## 3. Controlled Reproduction of Manual Turkish Dialogue Failures

Evaluating the developer's 4 manual Turkish prompts (`T = 0.65`, `top-k = 40`, `top-p = 0.90`, `maxBytes = 256`) under both **isolated `<DOC_RESET>` state** and **legacy un-reset multi-turn state**:

| Turkish Prompt | `best_validation` (Isolated Clean State) | `best_validation` (Legacy Un-Reset State) | `latest` (`Step 176,382`, Isolated Clean State) |
|---|---|---|---|
| `"Merhaba, nasılsın?"` | `"Toplam karakteri bir yazılım ve antibaşların kullanılan bir taşıma alanlarının yanında eser veri bir birçok manyetik madde yapılabilir..."` (`EOS=false`) | Identical on Turn 1 (`EOS=false`) | `"Türkiye Tarihi ile ilgili alanları geliştirmek için gereklidir. Ayrıca kuruluşu alanlarda görülmeye yardımcı olmakla birlikte başlamıştır..."` (`EOS=false`) |
| `"Yapay zeka nedir?"` | `"Toplantısı olarak kullanılabilir.\n"` (`EOS=true`) | `"Toplam mekaniğin isimlerin kullanımının kesin bir tarihsel işletmesini incelenebilir..."` (`EOS=false`) | `"Bu sözcük bir örneğin konuları olan bir makine verilebilir ve sayıların bir başarısız olmayan grubun dağıtımlarını yapmak için bir algoritma..."` (`EOS=false`) |
| `"Türkiye'nin başkenti neresidir?"` | `"Türkiye'de bulunan bir temel olarak göre kozmolojik ölümünün olan bu değişim..."` (`EOS=false`) | `"Toplam teknolojisi algoritmaların bu yerindeki bir sayı teori bulunabilir..."` (`EOS=false`) | `"Türk Krallık'ta ilk geometrisi olan Afrika'ya gelmiştir. Bu merkezinin yaklaşık 13,2 milyar grubun..."` (`EOS=false`) |
| `"Su insanlar için neden önemlidir?"` | `"Topluluğu ve ilk derin ilk olarak adlandırılır. Önceki yıllarda bulunan bir yapı..."` (`EOS=false`) | `"Toplam teorisi olarak adlandırılan bir algoritmaların bir kuvvetin..."` (`EOS=false`) | `"Türkiye'nin kurucularının bir arada ve sesleri için gereklidi..."` (`EOS=false`) |

**Key Diagnostic Finding:** Legacy un-reset state pollution worsens Turn 2–4 drift (collapsing every response onset toward `"Toplam ..."`), **but encyclopedic drift persists even when `<DOC_RESET>` is cleanly applied before every prompt**. Thus CLI state contamination was a contributing factor rather than the sole cause.
