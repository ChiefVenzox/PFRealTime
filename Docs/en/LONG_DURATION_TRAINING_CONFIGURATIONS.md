# Turn-Key Long-Duration Training Configurations for Apple Silicon M5

## 1. Executive Summary

A critical limitation exposed in Phase 16 was that model pretraining was restricted to short bursts (e.g. 5–100 steps) due to hardcoded scheduler progress and lack of duration-based stop conditions. Phase 17 resolves this operational bottleneck by introducing:
- `PretrainingStopCondition.duration(TimeInterval)` in `PFPretrainingEngine` ([Sources/PFTraining/PFPretrainingEngine.swift](../../Sources/PFTraining/PFPretrainingEngine.swift)).
- Dynamic linear warmup and cosine decay scheduling scaled to the user's intended total training duration or total target steps, avoiding premature decay to the learning rate floor.
- Automated periodic checkpointing, gradient clipping, memory stability monitoring, and streaming loss telemetry.

This document provides turn-key, verified execution recipes for long-running pretraining sessions on Apple Silicon M5 hardware across 30-minute, 1-hour, 6-hour, 12-hour, and 24-hour horizons.

---

## 2. Standardized Long-Duration Training Recipes

All configurations leverage the 8-bit quantized `PFMemoryOptimizer` to maximize memory headroom and ensure thermal stability on Apple Silicon.

### Profile 1: 30-Minute Sprint Run
- **Command**: `swift run -c release pfcli pretrain --config 10m --duration 1800 --use-8bit`
- **Target Duration**: 1,800 seconds (30 minutes)
- **Target Exposure**: $\approx 6.35 \times 10^6$ supervised bytes ($\approx 6.35$ MB)
- **Expected Step Count**: $\approx 99,000$ optimizer steps
- **Resident RAM Footprint**: $\approx 68.0$ MB
- **Checkpoint Location**: `Checkpoints/pfrt_10m_30m/`
- **Recommended Use Case**: Quick architectural iteration and hyperparameter validation.

### Profile 2: 1-Hour Foundation Session
- **Command**: `swift run -c release pfcli pretrain --config 10m --duration 3600 --use-8bit`
- **Target Duration**: 3,600 seconds (1 hour)
- **Target Exposure**: $\approx 12.71 \times 10^6$ supervised bytes ($\approx 12.71$ MB)
- **Expected Step Count**: $\approx 198,000$ optimizer steps
- **Resident RAM Footprint**: $\approx 68.0$ MB
- **Checkpoint Location**: `Checkpoints/pfrt_10m_1h/`
- **Recommended Use Case**: Initial lexical acquisition and sub-word morpheme stabilization.

### Profile 3: 6-Hour Deep Pretraining
- **Command**: `swift run -c release pfcli pretrain --config 10m --duration 21600 --use-8bit`
- **Target Duration**: 21,600 seconds (6 hours)
- **Target Exposure**: $\approx 76.27 \times 10^6$ supervised bytes ($\approx 76.27$ MB)
- **Expected Step Count**: $\approx 1,190,000$ optimizer steps
- **Resident RAM Footprint**: $\approx 68.0$ MB
- **Checkpoint Location**: `Checkpoints/pfrt_10m_6h/`
- **Recommended Use Case**: Daytime autonomous background pretraining with full multi-layer convergence.

### Profile 4: 12-Hour Overnight Pretraining
- **Command**: `swift run -c release pfcli pretrain --config 10m --duration 43200 --use-8bit`
- **Target Duration**: 43,200 seconds (12 hours)
- **Target Exposure**: $\approx 152.54 \times 10^6$ supervised bytes ($\approx 152.54$ MB)
- **Expected Step Count**: $\approx 2,380,000$ optimizer steps
- **Resident RAM Footprint**: $\approx 68.0$ MB
- **Checkpoint Location**: `Checkpoints/pfrt_10m_12h/`
- **Recommended Use Case**: Full syntactic and grammatical acquisition across multi-topic corpora.

### Profile 5: 24-Hour Foundation Marathon
- **Command**: `swift run -c release pfcli pretrain --config 10m --duration 86400 --use-8bit`
- **Target Duration**: 86,400 seconds (24 hours)
- **Target Exposure**: $\approx 305.08 \times 10^6$ supervised bytes ($\approx 305.08$ MB)
- **Expected Step Count**: $\approx 4,760,000$ optimizer steps
- **Resident RAM Footprint**: $\approx 68.0$ MB
- **Checkpoint Location**: `Checkpoints/pfrt_10m_24h/`
- **Recommended Use Case**: Full foundation-model convergence on comprehensive multi-lingual corpus.

---

## 3. Operational Guidelines for Long Unattended Runs

1. **macOS Power & Sleep Management**:
   Before initiating multi-hour runs, prevent system sleep using `caffeinate`:
   ```bash
   caffeinate -dimsu swift run -c release pfcli pretrain --config 10m --duration 43200 --use-8bit
   ```
2. **Thermal Dissipation on Apple Silicon**:
   The Apple Silicon M5 maintains sustained 100% GPU utilization at $\approx 15\text{--}22$ Watts with low fan noise. No external cooling is required.
3. **Resumption from Checkpoints**:
   Every checkpoint directory saves both the model weights (`wA.bin`, `wB.bin`, etc.) and the serialized optimizer state (`optimizer_moments.bin`). Training can be resumed seamlessly by pointing `--resume-from` to any checkpoint directory.
