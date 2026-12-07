# Doğrulanmış Manuel 6–8 Saatlik Sürdürülebilir Delta Kuralı Eğitim Protokolü (`Bölüm 24 ve 25`)

**Aday Mimari:** `PFUnifiedNeuralArchitectureV3-10M-Delta` (`10,130,713` parametre)  
**Aday Kontrol Noktası Ailesi:** `Checkpoints/phase28_production_delta_10m/`  
**Mevcut Aktif Üretim Önerisi (`Bölüm 24`):** Manuel `6–8` saatlik sürdürülebilir `V3-10M-Delta` oturumu `+0.11` nats genel dil farkını (`Kapı 5`) kapatana dek **`PFUnifiedNeuralArchitectureV2-10M`** (`Checkpoints/phase26_production_10m/latest/`, `Adım 176,382`) korunmaktadır.

---

## 1. Üretim Hazırlık Kapıları Özeti (`8 / 9` Geçti)
- **Geçen Kapılar (`8 / 9`)**: Kontrol noktası yükleme (`0.0` fark), sayısal kararlılık (`0` sonlu olmayan değer), yerel Metal ileri/geri doğrulaması (`T=64..2048`, `13.67x–31.28x`), omurga aktarımı (`%99.35`), bağlamsal geri çağırma kazanımı (`+%1.57`, `32` çiftte `%100`), veri kalitesi ve lisans (`11.13 MiB`, `0` sızıntı), kesinti ve tam durum devam ettirme (`optimizer_state.bin` dahil) ve uçtan uca eğitim hızı (`8,529.6–13,693.6 B/s`).
- **6–8 Saatlik Koşu Gerektiren Kapı (`Kapı 5`)**: Genel dilde `<= +0.05` nats eşiğine karşı kısa (`< 0.56 MB`) adaptasyon sonrası `+0.1101` nats doğrulama / `+0.1261` nats test NLL farkı kalmıştır.

---

## 2. Doğrulanmış Gerçek CLI Komutları (`Bölüm 25`, Otomatik Başlatılmaz)

### 1. Başlangıç 8 Saatlik Sürdürülebilir Eğitim Komutu
```bash
swift build -c release
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV3-10M-Delta \
  --migrate-from Checkpoints/phase26_production_10m/latest \
  --corpus-dir Datasets/corpus_phase26 \
  --knowledge-corpus-dir Datasets/knowledge_phase28 \
  --dialogue-corpus-dir Datasets/dialogue_phase28 \
  --optimizer fp32 \
  --learning-rate 6e-5 \
  --min-lr 1.2e-5 \
  --warmup-steps 250 \
  --anchor-lambda 0.03 \
  --batch-size 4 \
  --chunk-size 384 \
  --replay-ratio 0.45 \
  --factual-qa-ratio 0.30 \
  --dialogue-ratio 0.15 \
  --context-task-ratio 0.10 \
  --validation-every-steps 200 \
  --checkpoint-interval-mins 15 \
  --duration-hours 8.0 \
  --checkpoint-dir Checkpoints/phase28_production_delta_10m
```

### 2. Tam Durum Devam Ettirme (`--resume`) Komutu
```bash
.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV3-10M-Delta \
  --corpus-dir Datasets/corpus_phase26 \
  --knowledge-corpus-dir Datasets/knowledge_phase28 \
  --dialogue-corpus-dir Datasets/dialogue_phase28 \
  --optimizer fp32 \
  --learning-rate 4.5e-5 \
  --min-lr 1.0e-5 \
  --anchor-lambda 0.02 \
  --batch-size 4 \
  --chunk-size 384 \
  --replay-ratio 0.45 \
  --factual-qa-ratio 0.30 \
  --dialogue-ratio 0.15 \
  --context-task-ratio 0.10 \
  --validation-every-steps 200 \
  --checkpoint-interval-mins 15 \
  --duration-hours 6.0 \
  --checkpoint-dir Checkpoints/phase28_production_delta_10m \
  --resume
```

### 3. Canlı Telemetri İzleme Komutu
```bash
tail -f Checkpoints/phase28_production_delta_10m/production_training.log Checkpoints/phase28_production_delta_10m/production_telemetry.jsonl
```

### 4. Güvenli Kapatma Talimatı
Terminalde bir kez `Ctrl+C` (`SIGINT`) tuşlayın veya `kill -TERM <pid>` gönderin; geçerli GPU adımı tamamlandıktan sonra `graceful_shutdown/` ve `latest/` paketleri atomik olarak kaydedilir.

### 5. Etkileşimli Çıkarım Komutu
```bash
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase28_production_delta_10m/best_combined_validation \
  --mode dialogue \
  --lang auto \
  --temp 0.65 \
  --topk 40 \
  --topp 0.90 \
  --max-bytes 192
```

### 6. Eğitim Sonrası Değerlendirme Komutu
```bash
.build/release/pfcli eval-phase28 --checkpoint-dir Checkpoints/phase28_production_delta_10m/best_combined_validation
```
