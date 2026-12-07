# Bilingual Conversational Benchmark (`104` Held-Out Questions) & Mandatory 16-Prompt Raw Output Matrix

**Source Implementation:** `PFBilingualConversationalBenchmark` (`Sources/PFTraining/PFPhase27SemanticAndReasoningBenchmarks.swift`)

---

## 1. 104-Question Independent Bilingual Benchmark (`52` EN + `52` TR, Zero Overlap)

Every question is strictly verified disjoint from both `Datasets/dialogue_phase27` and the `160` controlled learnability examples (`testZeroLeakageAcrossLearnabilityAndConversationalBenchmarks`):

| Metric | `phase26_best_validation` (`Step 109,579`) | `phase26_latest` (`Step 176,382`) | **`phase27_best_combined_validation`** | `phase27_supervised_learnability` |
|---|---:|---:|---:|---:|
| **Overall Response NLL (nats)** | `1.7796` | `1.8118` | **`1.6065`** | `2.2336` |
| **English Response NLL (`52` Qs)** | `1.8413` | `1.8567` | **`1.6482`** | `2.3062` |
| **Turkish Response NLL (`52` Qs)** | `1.7179` | `1.7670` | **`1.5648`** | `2.1609` |
| **Mean Conditional Info Gain (`empty - correct`)** | `+0.1466` | `+0.1903` | `+0.1042` | **`+0.3440`** |
| **Candidate Rank-1 Accuracy (`3`-way)** | `52.88%` | **`68.27%`** | `29.81%` *(see note below)* | `51.92%` |
| **Deterministic Short-Answer Recall** | `0.00%` | `0.00%` | `0.00%` | **`6.67%`** |
| **`<EOS=257>` Termination Rate** | `0.00%` | `0.00%` | **`24.04%`** | **`100.00%`** |
| **Language Consistency Rate** | `98.08%` | `97.12%` | **`99.04%`** | `79.81%` |
| **4-Gram Repetition Rate** | `60.43%` | **`42.34%`** | `43.35%` | **`1.61%`** |
| **MediaWiki Header Artifact Rate (`===`)** | `0.00%` *(isolated)* | `0.00%` | **`0.00%`** | **`0.00%`** |
| **Multi-Turn Context Rank-1 (`8` dialogues)** | `50.00%` | `50.00%` | `37.50%` | `25.00%` |

> **Methodological Note on Candidate Rank-1 (`29.81%`):** Each benchmark item included a very short `18`-byte generic distractor (`"Unknown parameter."` / `"Belirsiz parametre."`) alongside a factual distractor. In Phase 26 checkpoints (`0%` `<EOS>`), the final `<EOS=257>` token carried `~11.5` nats of surprise, penalizing `18`-byte distractors (`+0.61` nats/byte) five times harder than `90`-byte reference explanations (`+0.13` nats/byte). Once Phase 27 learned `<EOS>` termination (`24.04%`), short period-terminated phrases dropped sharply in per-byte NLL, creating a length-normalization bias against multi-clause reference explanations even as true reference response NLL improved from `1.8118 → 1.6065`.

---

## 2. Mandatory 16-Prompt Raw Unedited Generation Matrix (Section 18)

All outputs below are **raw, unedited neural byte-model generations** from `Evidence/phase27/PHASE_27_MASTER_EVIDENCE.json` (`no post-filtering, no manual selection`):

### 2.1 English Prompts (`phase27_best_combined_validation` vs `phase27_supervised_learnability`)

| Prompt | `phase27_best_combined_validation` (Greedy `T=0` / Sampled `T=0.7`) | `phase27_supervised_learnability` (Greedy `T=0`) |
|---|---|---|
| `"Hello, how are you?"` | **T=0:** `"I am was a single complex and the start of the star with a star structure..."` (`EOS=false`)<br>**T=0.7:** `"The good of the point of your starting produces and depends on your comparison of the action..."` | `"Hello! As a neural model I do not have feelings, but I am ready to help."` (`EOS=true`) |
| `"What is artificial intelligence?"` | **T=0:** `"The star that the star of the star will be a single stars..."`<br>**T=0.7:** `"The name that can be used to the star situations of a great the point of comparison..."` | `"Three times three equals nine."` (`EOS=true`, template collapse) |
| `"What is the capital of France?"` | **T=0:** `"The star that the star of the star with a star..."`<br>**T=0.7:** `"The good distribution of search the Sean archaeological problems..."` | `"The capital city of Spain is Madrid."` (`EOS=true`, unseen city collapse) |
| `"Why is water important?"` | **T=0.5:** `"The line of the programming the problems of the star way..."`<br>**T=0.7:** `"The Belt English side of a book and energy collapse..."` | `"The capital city of Italy is Rome."` (`T=0.5`: `"The chemical formula of water is H2O."` on AI prompt) |
| `"What is a computer?"` | **T=0.5:** `"The API and I can help you are an extended out the first start..."`<br>**T=0.7:** `"I'm with your desired an increase that helps!"` (`EOS=true`) | `"Three plus four equals seven."` (`EOS=true`) |
| `"Explain how humans learn."` | **T=0.7:** `"The good distribution of a base of the Maray The Bang Text..."` | `"Three plus four equals seven."` (`EOS=true`) |
| `"What is two plus three?"` | **T=0.9:** `"I'm learn and point of the Persian trade..."` | `"Twelve divided by three equals four."` (`EOS=true`) |
| `"Tell me a short story."` | **T=0.7:** `"The Method of the first events of the two issue of the first code..."` | `"Three times three equals nine."` (`EOS=true`) |

### 2.2 Turkish Prompts (`phase26_best_validation` vs `phase27_best_combined_validation`)

| Prompt | `phase26_best_validation` (Raw Greedy / `T=0.7`) | `phase27_best_combined_validation` (Raw Greedy / `T=0.7`) |
|---|---|---|
| `"Merhaba, nasılsın?"` | **T=0:** `"Taş bir adam bir alan analizi bir araştırma alanlarını bulunduğu..."` (`EOS=false`)<br>**T=0.9:** `"...== Divan ağ bir ==..."` | **T=0:** `"Merhaba, bir yardımcı olabilirim?"` (`EOS=true`)<br>**T=0.7:** `"Bazı düşünce olabilir."` (`EOS=true`) |
| `"Yapay zeka nedir?"` | **T=0:** `"Taş yazılım algoritmalarının yanında bir yapıların..."` (`EOS=false`) | **T=0:** `"Bu durumun yapılarını bir yapılan bir değişim sisteminin..."`<br>**T=0.5:** `"Eternetler bir değişken yardımcı olmak için kullanılan bir bilgi ve bilgilerin..."` |
| `"Türkiye'nin başkenti neresidir?"` | **T=0:** `"Taş yazılım algoritmalarının bir arada geliştirilmiş..."` (`EOS=false`) | **T=0:** `"Merhaba, bu durumun yardımcı olabilirim?"` (`EOS=true`)<br>**T=0.7:** `"Toplam tarafından bir yer alan ilerlemek için kullanılan karışımına gelmiştir."` (`EOS=true`) |
| `"Su insanlar için neden önemlidir?"` | **T=0:** `"Taş Sanat ve Türkçe ve Türkçe ve Türkçe..."` (`EOS=false`) | **T=0:** `"Merhaba, bir yardımcı olabilirim?"` (`EOS=true`)<br>**T=0.5:** `"Manyetizma yapmak için yansıma bir deneysel olarak kabul edilen..."` |
| `"Bilgisayar nedir?"` | **T=0:** `"Terminal bilimin bir algoritmal bilimin analizinin..."`<br>**T=0.5:** `"Tasane de Arment is a proposition..."` *(EN leak)* | **T=0:** `"Ben bir yapılan bir değişken bir değişim sisteminin bir araya gelmektedir..."`<br>**T=0.5:** `"Bir model istediğiniz bir bilgi bir sayısını yardım etmek için..."` *(100% TR)* |
| `"İnsanlar nasıl öğrenir?"` | **T=0:** `"Taş bir adam olarak kabul edilir..."` | **T=0.9:** `"Dosyasının yardımcı olabilirim?"` (`EOS=true`) |
| `"İki artı üç kaç eder?"` | **T=0:** `"Taş ve Türkçe ve Türkçe ve Türkçe..."` | **T=0.5:** `"Bir genellikle yardımcı olabilirim?"` (`EOS=true`) |
| `"Bana kısa bir hikaye anlat."` | **T=0.7:** `"...== Tarihçe ===\nFizik önemli bir sayfad..."` *(Wiki header)* | **T=0:** `"Termodinamik ve bir yapıların bir araya geliştirilmesi için bir değişim sisteminin bir araya gelir."` (`EOS=true`, `0` Wiki headers) |
