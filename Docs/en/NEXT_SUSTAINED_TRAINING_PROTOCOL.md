# Phase 26 — Eight-Hour Production Sustained Training Protocol

## 1. Validated Optimal Configuration for `PFUnifiedNeuralArchitectureV2-10M`
Based on the 25-point `(B, T)` throughput & hardware grid and controlled ablations on the physical MacBook Pro M5 (`24 GB` unified memory):
- **Architecture**: `PFUnifiedNeuralArchitectureV2-10M` (`10,130,329` trainable parameters)
- **Dataset**: `Datasets/corpus_phase26` (`corpus_phase26_v2`, `53.86 MB` unique cleaned EN/TR + `9.07 MB` dialogue)
- **Batch x Chunk**: `B = 4, T = 512` (`10,643 B/s` effective / `16,302 B/s` active GPU, `1,433 MB` MLX peak) or `B = 2, T = 1024` (`10,856 B/s` effective / `15,814 B/s` active GPU, `1,432 MB` MLX peak) — both process `2,048` bytes/step (`~140,000+` optimizer steps and `~290 MB` supervised exposure over `8.0` hours, covering `~5.4` full epochs of the `53.86 MB` corpus!)
- **Execution Mode**: `metal-parallel` (`PFMetalAssociativeScan` fused kernels)
- **Optimizer & Schedule**: `metal-8bit` (`PFMetalOptimizerV2`), `lr = 2.0e-4` -> `min-lr = 2.0e-5`, `warmup-steps = 200`, cosine decay, `validation-every-steps = 250`, `checkpoint-interval-mins = 15`.

*(Per Section 26, the 8-hour session was **not** launched automatically.)*

## 2. Exact Verified CLI Commands

### 1. Launch Initial 8-Hour Production Training (Continuing From Verified Phase 26 Checkpoint)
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

### 2. Resume After Interruption (`SIGINT` / `SIGTERM` / Power Cycle)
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

### 3. Live Machine-Readable & Human-Readable Telemetry Monitoring
```bash
tail -f Checkpoints/phase26_production_10m/production_training.log
tail -f Checkpoints/phase26_production_10m/production_telemetry.jsonl
```

### 4. Graceful Termination (Saves `graceful_shutdown/` Atomically & Exits `0`)
Press `Ctrl+C` in the training terminal or send `SIGINT`:
```bash
pkill -INT -f "pfcli train-sustained"
```

### 5. Interactive Bilingual Inference (`pfcli chat`)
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

### 6. Post-Training Scientific Evaluation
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
