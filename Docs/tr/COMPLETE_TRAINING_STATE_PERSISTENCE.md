# Eksiksiz Eğitim Durumu Kalıcılığı (Tam Kontrol Noktası)

[`PFGracefulShutdownController.swift`](../../Sources/PFTraining/PFGracefulShutdownController.swift) (`PFSustainedLearningEngineV3`), atomik dizin değişimiyle 4 ayrı kategoriyi (`latest/`, `best_validation/`, `historical/`, `graceful_shutdown/`) korur ve aşağıdaki tüm durumları kaydeder:
- Model ağırlıkları (`weights.bin` + SHA-256) ve şekilleri (`shapes.json`)
- 8-bit kuantize optimizör momentleri ve blok ölçekleri (`optimizer_8bit.bin`)
- `PFAdaptiveCorpusScheduler` tam durumu, `SplitMix64` RNG tohumu ve maruziyet sayaçları (`scheduler_state.json`)
- Özyineli sinirsel bellek durumu (`recurrent_state.bin`)

**Kesintili ve Kesintisiz Eğitim Eşdeğerliği (12 Adım, 6. Adımda Kesinti)**:
- Kesintisiz son kayıp: `4,1480498` nat \| Tam durum devam son kayıp: **`4,1480503` nat**
- Maksimum ağırlık farkı: **`0,00002546` (`2,5e-5`)** (yalnızca ağırlık yüklemede sapma: `0,030115` — `1.183` kat daha yüksek).
