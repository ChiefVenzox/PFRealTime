# Faz 26 — Derlem Kaynak ve Lisans Denetimi

## 1. Yasal Doğrulama İlkeleri
`Datasets/corpus_phase26/` içindeki her kaynak (`source_registry_phase26.json` ve `license_registry_phase26.json`) lisans uyumluluğu, atıf gereksinimleri, hız sınırı politikaları ve yeniden dağıtım kısıtları açısından ayrı ayrı denetlenmiştir. Harici dil modeli (LLM) çıktısı, kişisel konuşma veya lisanssız içerik kullanılmamıştır.

## 2. Kaynak Düzeyinde Köken Tablosu

| Kaynak Kimliği | Kaynak Adı | Lisans | Durum | Belge | Temiz Özgün Bayt | Notlar ve Kısıtlar |
|---|---|---|---|---:|---:|---|
| `turkish_wikipedia_cc_by_sa` | Türkçe Vikipedi (`20231101.tr` & MediaWiki) | `CC-BY-SA-4.0` | Edindi | `3.850` | `24.728.001 B` | ShareAlike koşulu; Apache-2.0 Git ağacı dışında yerel tutulur |
| `english_wikipedia_cc_by_sa` | İngilizce Wikipedia (`20231101.en` & MediaWiki) | `CC-BY-SA-4.0` | Edindi | `791` | `19.100.357 B` | ShareAlike koşulu; yerel araştırma dizininde tutulur |
| `openassistant_oasst1` | OpenAssistant Konuşmaları (`oasst1`) | `Apache-2.0` | Edindi | `5.354` | `9.499.556 B` | Yalnızca `synthetic == false` ve `deleted == false` insan diyalogları |
| `phase25_cleaned_foundation` | Faz 25 Temiz İki Dilli Temel Derlem | `CC-BY-SA-4.0 / CC0 / BSD` | Edindi | `269` | `3.105.896 B` | Orijinal `train`/`val`/`test` bölümleri birebir korundu |
| `wikisource_wikibooks_open` | EN/TR Vikikaynak & Vikikitap | `Kamu Malı / CC-BY-SA-4.0` | Edindi | `9` | `42.800 B` | Kamu malı Türkçe edebiyat ve açık ders metinleri |
| `pfrealtime_manual_dialogue_seeds` | PFRealTime Deneysel Diyalog Tohumları | `Apache-2.0 / CC0-1.0` | Edindi | `4` | `1.979 B` | `manual_experimental_seed` etiketiyle doğal diyalogdan ayrıldı |
| `pfrealtime_disjoint_contextual_curriculum` | Ayrık Bağlamsal Bellek Müfredatı | `Apache-2.0 / CC0-1.0` | Edindi | `3` | `1.005 B` | 10 görevlik test kümesiyle sıfır sembol/sayı örtüşmesi |
| `project_gutenberg_pd` | Project Gutenberg Kitapları | `Kamu Malı` | Atlandı (`HTTP 503`) | `0` | `0 B` | `HTTP 503 Retry-After` yanıtına saygı gösterilerek atlandı |

## 3. Lisanslara Göre Bayt Dağılımı (`56.479.594` Özgün Bayt)
- **`CC-BY-SA-4.0` (Wikimedia / Wikipedia)**: `45.982.583 B` (`%81,41`)
- **`Apache-2.0` (OpenAssistant `oasst1` + PFRealTime)**: `9.502.540 B` (`%16,82`)
- **`BSD / POSIX / Kamu Malı / CC0-1.0`**: `994.471 B` (`%1,76`)

Tüm belgelerde `rawSHA256`, `cleanedSHA256`, `sourceURL`, `license` ve `attribution` alanları eksiksiz kayıtlıdır. Sonuç: **Doğrulandı**.
