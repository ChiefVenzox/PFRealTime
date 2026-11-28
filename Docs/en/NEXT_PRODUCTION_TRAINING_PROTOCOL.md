# Next Production Training Protocol (Phase 25 Verified)

## 1. Scientific Model Recommendation

**Recommended Next Production Model**: **`PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` parameters) initialized via Knowledge-Preserving Expansion (`Checkpoints/phase25_unified_10m`)**.
- Preserved 100% of V1's learned representations at $t=0$ (`JSD = 3.12e-7` nats) and surpassed both 874K V1 (`Test NLL 2.0864` vs. `2.1363`) and randomly initialized 10M (`2.2110`) within 300 steps while maintaining `~1.85 GB` peak RAM (`<8%` of M5's 24 GiB Unified Memory) at `~2,000–3,200 B/s`.

## 2. Validated Terminal Commands (Manual Execution Only)

### A. Recommended 8-Hour Sustained 10M Pretraining (Resuming Knowledge-Preserving Checkpoint)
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

### B. Knowledge-Preserving Expansion From Any V1 Checkpoint Into 10M
```bash
swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV2-10M \
  --corpus-dir Datasets/corpus_phase25 \
  --expand-from Checkpoints/phase25_improved_874k \
  --checkpoint-dir Checkpoints/phase25_unified_10m_expanded \
  --duration-hours 8.0
```

### C. Fresh 10M Training / Live Telemetry / Graceful Stop / Interactive Chat
```bash
# Fresh 10M Training (no --resume):
swift run -c release pfcli train-sustained --model PFUnifiedNeuralArchitectureV2-10M --corpus-dir Datasets/corpus_phase25 --checkpoint-dir Checkpoints/phase25_10m_fresh --duration-hours 8.0

# Live Telemetry Monitoring:
tail -f Checkpoints/phase25_unified_10m_production/production_training.log

# Graceful Interruption: Press Ctrl+C in terminal (or `kill -INT <pid>` / `kill -TERM <pid>`)

# Interactive Neural Inference:
swift run -c release pfcli chat --checkpoint-dir Checkpoints/phase25_unified_10m --mode completion --temp 0.65 --topk 40 --topp 0.90 --max-bytes 160
```
