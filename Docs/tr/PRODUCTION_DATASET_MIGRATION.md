# Faz 26 — Üretim Veri Kümesi Geçişi ve Kontrol Noktası Sürekliliği

## 1. Dört Modlu Kontrol Noktası Süreklilik Sınıflandırması
`PFSustainedLearningEngineV4`, `Phase26MigrationMode` altında dört geçiş türünü açıkça ayırır ve `metadata.json` (`schemaVersion = 26`) içine kaydeder:
1. **`1_exact_same_dataset_continuation`**: Aynı `datasetVersion` (`corpus_phase26_v2`) üzerinde ağırlıkları, 8-bit `PFMetalOptimizerV2` momentlerini, `trainBuckets` permütasyonları dahil tüm zamanlayıcı imleçlerini ve `recurrent_state.bin` durumunu eksiksiz geri yükler.
2. **`2_dataset_adaptation_weights_only`**: Yalnızca doğrulanmış ağırlıkları yükler; optimizatör ve özyinelemeli durumu sıfırlar.
3. **`3_full_state_compatible_optimizer_migration`**: `Checkpoints/phase25_unified_10m/best_validation` (`corpus_phase25`) -> `Checkpoints/phase26_production_10m/` (`corpus_phase26_v2`) geçişinde kullanılmıştır. `10.130.329` ağırlık, adım `46.800`, kümülatif `5.464.000 B` maruziyet ve uyumlu 8-bit optimizatör durumu korunmuş; uyumsuz Faz 25 belge imleçleri reddedilmiş ve `recurrentState` temiz biçimde sıfırlanmıştır.
4. **`4_fresh_random_initialization`**: Açık sıfırdan başlatma (`--resume` verildiğinde asla sessizce tetiklenmez).

## 2. Ölçülen Süreklilik ve Canlı `SIGINT` Doğrulama Sonuçları

| Doğrulama Deneyi | Ölçülen Sonuç | Durum |
|---|---|---|
| Kaynak Kontrol Noktalarının Korunması (`phase24`, `phase25_874k`, `phase25_10m`) | `4` kontrol noktasının tamamında birebir SHA-256 eşleşmesi (`nonFinite = 0`) | Doğrulandı |
| Faz 25 -> Faz 26 Veri Kümesi Geçişi (`adım 46.800`, `5.464.000 B`) | `3_full_state_compatible_optimizer_migration`; eski imleç reddedildi; durum sıfırlandı | Doğrulandı |
| Aynı Veri Kümesinde Kesintili (`4 + 4` adım) vs. Kesintisiz (`8` adım) Soğuk Devam | **`MaxWeightDiff = 2,98e-8`** (`0,00000003` float32 hassasiyeti!) | Doğrulandı |
| Yalnızca Ağırlıkla Yeniden Başlatma (`4 + 4` adım) | `MaxWeightDiff = 0,016500` (optimizatör sıfırlama sapması) | Doğrulandı |
| `pfcli train-sustained` Üzerinde Canlı POSIX `SIGINT` (`kill -INT`) | Aktif adımı tamamladı (`49.579 -> 49.589`), `graceful_shutdown/` ve `production_telemetry.jsonl` yazdı, **`0` koduyla** çıktı ve `--resume` ile `49.589 -> 49.627` devam etti | Doğrulandı |

Yeni üretim kontrol noktası SHA-256 (`Checkpoints/phase26_production_10m/best_validation/weights.bin`, Adım `49.579`):
`be1adc79f30e4e297cb92e9a8c4595a1569b21364a2d4cfddf87d7faf003a544`.
