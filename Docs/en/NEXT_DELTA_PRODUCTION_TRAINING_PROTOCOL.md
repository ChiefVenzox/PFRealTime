# Validated Manual 6h–8h Sustained Delta-Rule Training Protocol (`Sections 24 & 25`)

**Candidate Architecture:** `PFUnifiedNeuralArchitectureV3-10M-Delta` (`10,130,713` parameters)  
**Candidate Checkpoint Family:** `Checkpoints/phase28_production_delta_10m/`  
**Current Active Production Recommendation (`Section 24`):** **`PFUnifiedNeuralArchitectureV2-10M`** (`Checkpoints/phase26_production_10m/latest/`, `Step 176,382`) until the manual `6h–8h` sustained `V3-10M-Delta` session closes the `+0.11` nats general-language adaptation gap (`Gate 5`).

---

## 1. Production Readiness Gate Summary (`8 / 9` Passed)

| Gate | Requirement | Measured Result | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1** | Checkpoint loading works | `0.00e+00` max reload weight diff across `10,130,713` scalars | **PASS** |
| **Gate 2** | Numerical stability (`0` non-finite) | `0` `NaN`/`Inf` across all checkpoints & `4,096`-step trajectories | **PASS** |
| **Gate 3** | Native Metal forward & backward validated | `T=64..2048`, `B=1..8`, `FwdDiff <= 8.34e-7`, `GradCos >= 0.9999999`, `13.67x–31.28x` | **PASS** |
| **Gate 4** | Backbone transfer reproducible | `10,064,665 / 10,130,713` (`99.35%`) transferred from `Step 176,382` | **PASS** |
| **Gate 5** | General-language degradation `<= +0.05` nats | `+0.1101` nats Val NLL / `+0.1261` nats Test NLL after `< 0.56 MB` short exposure | **NEEDS 6h–8h RUN** |
| **Gate 6** | Contextual retrieval benefits reproducible | `+1.57%` over `3,000` trials (`3` seeds) & `100%` vs `0%` at `32` simultaneous pairs | **PASS** |
| **Gate 7** | Corpus quality & licensing verified | `5.56 MiB` EN + `5.57 MiB` TR = `11.13 MiB` unique Q&A, `0` leakage | **PASS** |
| **Gate 8** | Interruption & full-state resumption verified | Verified via CLI smoke run (`Step 176,382 -> 176,384 -> 176,386` + `optimizer_state.bin`) | **PASS** |
| **Gate 9** | Actual supervised throughput measured | `8,529.6–13,693.6 B/s` (`1.33x–1.49x` end-to-end speedup over sequential) | **PASS** |

---

## 2. Exact Verified CLI Commands (`Section 25`, Do Not Launch Automatically)

All flags below were smoke-tested against `.build/release/pfcli` in Phase 28:

### 1. Initial 8-Hour Sustained Delta-Rule Training Command (Warm-Started from `Checkpoints/phase28_production_delta_10m/best_combined_validation` or Migrated from `Step 176,382`)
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

### 2. Exact Full-State Resumption Command (Restores Weights, `PFFP32MetalAdamW` `optimizer_state.bin`, Step & Exposure Counters)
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

### 3. Live Telemetry Monitoring Command
```bash
tail -f Checkpoints/phase28_production_delta_10m/production_training.log Checkpoints/phase28_production_delta_10m/production_telemetry.jsonl
```

### 4. Graceful Shutdown Instructions
Press `Ctrl+C` (`SIGINT`) once or send `kill -TERM <pid>`. `PFGracefulShutdownController` finishes the current Metal GPU step and atomically writes `Checkpoints/phase28_production_delta_10m/graceful_shutdown/` and `latest/` including `weights.bin`, `shapes.json`, `optimizer_state.bin`, `recurrent_state.bin`, and `metadata.json`.

### 5. Interactive Inference Command (`V3-10M-Delta` or Preserved `V2-10M`)
```bash
# Evaluate V3-10M-Delta candidate interactively:
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase28_production_delta_10m/best_combined_validation \
  --mode dialogue \
  --lang auto \
  --temp 0.65 \
  --topk 40 \
  --topp 0.90 \
  --max-bytes 192

# Or run preserved V2-10M production baseline:
.build/release/pfcli chat \
  --checkpoint-dir Checkpoints/phase26_production_10m/latest \
  --mode completion \
  --lang auto
```

### 6. Post-Training Evaluation Command
```bash
.build/release/pfcli eval-phase28 --checkpoint-dir Checkpoints/phase28_production_delta_10m/best_combined_validation
```
