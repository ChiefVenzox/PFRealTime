# Faz 26 — Yerel Büyük Ölçekli Derlem Edinme Motoru

## 1. Mimari Amaç
`PFLargeScaleCorpusAcquisitionEngine` (`Sources/PFTraining/PFLargeScaleCorpusAcquisitionEngine.swift`), Faz 25'teki `3,11 MB` bellek-içi derlem oluşturucusunun yerini alarak `Datasets/corpus_phase26/` altında disk tabanlı indirme, akışlı sıkıştırma açma, tekilleştirme ve $O(1)$ RAM'li parça (shard) indeksleme sağlar.

## 2. Uygulanan Temel Yetenekler
- **Kaldığı Yerden Devam Eden HTTP Range İndirme**: `URLSession` üzerinde `Range: bytes=<mevcut>-<sınır>` başlıklarını kullanarak kesintiye uğrayan indirmeleri sıfırdan başlamadan sürdürür.
- **Akışlı Yerel `zlib` Gunzip Açma**: `streamGzipLines(fileURL:onLine:)`, `inflateInit2_(&strm, 15 + 32, ...)` ile sıkıştırılmış çok turlu JSONL arşivlerini (`OpenAssistant/oasst1`) tüm arşivi belleğe açmadan satır satır işler.
- **4 MB İndeksli Disk Parçaları ($O(1)$ Konak Belleği)**: Temizlenmiş UTF-8 belgeler `train/`, `validation/` ve `test/` altında `4 MB` sınırına sahip parçalara, ham belgeler ise ayrı olarak `raw/` altına yazılır. `FileHandle.seek(toOffset:)` ile yalnızca gereken belge dilimi okunur.
- **Tam Kayıt ve İlerleme Kalıcılığı**: `manifest_phase26.json`, `records_phase26.json`, `source_registry_phase26.json`, `license_registry_phase26.json`, `quality_report_phase26.json`, `deduplication_report_phase26.json` ve `acquisition_progress.json` dosyalarını atomik olarak üretir.

## 3. Ölçülen Faz 26 Derlem Kilometre Taşları (`corpus_phase26_v2`)

| Ölçüt | Faz 25 Taban Çizgisi | Faz 26 Ölçümü (`corpus_phase26_v2`) | Sınıflandırma |
|---|---:|---:|---|
| İşlenen ham bayt | `3.190.693 B` | `56.746.223 B` (`54,12 MB`) | Doğrulandı |
| Korunan özgün temiz bayt | `3.114.547 B` (`2,97 MB`) | `56.479.594 B` (`53,86 MB`) | Doğrulandı (`>= 50 MB` eşiği) |
| Özgün belge sayısı | `269` | `10.280` | Doğrulandı |
| Eğitim bölümü (`8.759` belge) | `2.756.925 B` | `47.768.880 B` (`45,56 MB`) | Doğrulandı |
| Doğrulama bölümü (`758` belge) | `287.498 B` | `4.538.750 B` (`4,33 MB`) | Doğrulandı |
| Test bölümü (`763` belge) | `70.124 B` | `4.171.964 B` (`3,98 MB`) | Doğrulandı |
| Birleşik SHA-256 özeti | Korundu | `179be6b751ea4339b4f401447fd79a42dc3566a84bd558b5e80a3323c9f9932f` | Doğrulandı |

`Datasets/corpus_phase25/` dizinine dokunulmamıştır (`corpusPhase25PreservedUnmodified = true`). `100 MB`–`1 GB+` hedefleri aynı `4 MB` parça mimarisi üzerinde ileri aşama genişletmeler olarak hazırdır.
