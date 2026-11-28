# Sonraki Üretim Eğitimi Protokolü (Faz 25 Doğrulanmış)

**Önerilen Model**: Bilgi koruyucu genişletilmiş **`PFUnifiedNeuralArchitectureV2-10M`** (`10.130.329` parametre, [`Checkpoints/phase25_unified_10m`](../../Checkpoints/phase25_unified_10m)).

## Doğrulanmış Terminal Komutları (Manuel Çalıştırma İçin)

### 1. Sekiz Saatlik Sürdürülebilir 10M Üretim Ön Eğitimi
```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase25 \
  --duration-hours 8.0 \
  --batch-size 4 \
  --chunk-size 128 \
  --optimizer metal-8bit \
  --learning-rate 2e-4 \
  --checkpoint-interval-mins 15 \
  --checkpoint-dir Checkpoints/phase25_unified_10m_production \
  --initial-checkpoint Checkpoints/phase25_unified_10m \
  --resume
```

### 2. Canlı İzleme, Güvenli Durdurma ve Etkileşimli Çıkarım
```bash
# Canlı Telemetri İzleme:
tail -f Checkpoints/phase25_unified_10m_production/production_training.log

# Güvenli Durdurma: Terminalde Ctrl+C (veya kill -INT <pid> / kill -TERM <pid>)

# Etkileşimli Çıkarım:
swift run -c release pfcli chat --checkpoint-dir Checkpoints/phase25_unified_10m --mode completion --temp 0.65 --topk 40 --topp 0.90 --max-bytes 160
```
