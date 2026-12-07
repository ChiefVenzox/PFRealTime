# Faz 26 — Sekiz Saatlik Sürdürülebilir Üretim Eğitimi Protokolü

## 1. `PFUnifiedNeuralArchitectureV2-10M` İçin Doğrulanmış En İyi Yapılandırma
Fiziksel MacBook Pro M5 (`24 GB` birleşik bellek) üzerindeki 25 noktalı `(B, T)` kalibrasyonuna göre:
- **Mimari**: `PFUnifiedNeuralArchitectureV2-10M` (`10.130.329` eğitilebilir parametre)
- **Veri Kümesi**: `Datasets/corpus_phase26` (`corpus_phase26_v2`, `53,86 MB` özgün EN/TR + `9,07 MB` gerçek diyalog)
- **Yığın x Uzunluk**: `B = 2, T = 1024` (`10.856 B/s` efektif / `15.814 B/s` aktif GPU, `1.432 MB` MLX zirve) veya `B = 4, T = 512` (`10.643 B/s` efektif / `16.302 B/s` aktif GPU) — adım başına `2.048` bayt ile `8,0` saatte `~140.000+` adım ve `~290 MB` gözetimli maruziyet (`53,86 MB` derlem üzerinde `~5,4` tam devir).
- **Yürütme Modu**: `metal-parallel` (`PFMetalAssociativeScan` birleşik çekirdekleri).

*(Bölüm 26 gereği 8 saatlik oturum otomatik olarak başlatılmamıştır.)*

## 2. Doğrulanmış Gerçek CLI Komutları

### 1. Sekiz Saatlik Üretim Eğitimini Başlatma
```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase26 \
  --checkpoint-dir Checkpoints/phase26_production_10m \
  --resume \
  --duration-hours 8.0 \
  --batch-size 2 \
  --chunk-size 1024 \
  --optimizer metal-8bit \
  --learning-rate 0.0002 \
  --min-lr 0.00002 \
  --warmup-steps 200 \
  --validation-every-steps 250 \
  --checkpoint-interval-mins 15 \
  --curriculum-stage balanced \
  --execution-mode metal-parallel
```

### 2. Kesinti Sonrası Tam Durumla Kaldığı Yerden Devam Etme (`--resume`)
```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase26 \
  --checkpoint-dir Checkpoints/phase26_production_10m \
  --resume \
  --duration-hours 8.0 \
  --batch-size 2 \
  --chunk-size 1024 \
  --optimizer metal-8bit \
  --learning-rate 0.00018 \
  --min-lr 0.00002 \
  --execution-mode metal-parallel
```

### 3. Canlı Telemetri İzleme (İnsan Okunabilir ve JSONL)
```bash
tail -f Checkpoints/phase26_production_10m/production_training.log
tail -f Checkpoints/phase26_production_10m/production_telemetry.jsonl
```

### 4. Güvenli Sonlandırma (`graceful_shutdown/` Atomik Kaydı ve `0` Çıkış Kodu)
Eğitim terminalinde `Ctrl+C` tuşlayın veya `SIGINT` gönderin:
```bash
pkill -INT -f "pfcli train-sustained"
```

### 5. Etkileşimli İki Dilli Çıkarım (`pfcli chat`)
```bash
swift run -c release pfcli chat \
  --checkpoint-dir Checkpoints/phase26_production_10m/best_validation \
  --mode completion \
  --lang auto \
  --temp 0.65 \
  --topk 40 \
  --topp 0.90 \
  --max-bytes 160
```

### 6. Eğitim Sonrası Diyalog Doğrulaması
```bash
swift run -c release pfcli chat \
  --checkpoint-dir Checkpoints/phase26_production_10m/best_validation \
  --mode dialogue \
  --lang tr \
  --temp 0.65 \
  --seed 42 \
  --max-bytes 160 \
  --prompt "Bitkiler neden güneş ışığına ihtiyaç duyar?"
```
