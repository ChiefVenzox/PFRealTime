# Long-Running Unattended Pretraining Operations Guide

## Executive Summary

Phase 16 establishes the foundation for long-running, multi-hour neural pretraining on Apple Silicon M5. Because extended training runs must operate unattended without risk of thermal throttling, operating system sleep interruptions, or state loss, this guide provides turn-key command-line configurations (1-hour, 6-hour, 12-hour, and 24-hour targets), macOS system optimization settings, and deterministic recovery protocols.

---

## 1. Pre-Configured Training Profiles

All long-running pretraining workflows leverage the unified CLI command `swift run pfcli pretrain` with the 8-bit quantized optimizer enabled (`--use-8bit`):

### 1.1 1-Hour Sprint (Rapid Model Validation)
- **Target Model**: `PFRT-10M` (10,299,656 parameters)
- **Command**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 3600 --use-8bit --output Checkpoints/pfrt_10m_1h
  ```
- **Projected Exposure**: ~28.08 MB supervised bytes
- **Peak RAM**: ~68 MB
- **Checkpoint Cadence**: Every 300 seconds

### 1.2 6-Hour Mid-Run (Deep Grammar Acquisition)
- **Target Model**: `PFRT-10M`
- **Command**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 21600 --use-8bit --output Checkpoints/pfrt_10m_6h
  ```
- **Projected Exposure**: ~168.48 MB supervised bytes (~160 epochs over a 1MB corpus or 1 epoch over a 160MB corpus)
- **Peak RAM**: ~68 MB
- **Checkpoint Cadence**: Every 900 seconds

### 1.3 12-Hour Overnight Run (Comprehensive Language Foundation)
- **Target Model**: `PFRT-10M` (or `PFRT-50M` at ~103 MB exposure)
- **Command**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 43200 --use-8bit --output Checkpoints/pfrt_10m_12h
  ```
- **Projected Exposure**: ~336.96 MB supervised bytes
- **Peak RAM**: ~68 MB
- **Checkpoint Cadence**: Every 1,800 seconds

### 1.4 24-Hour Marathon (Foundation Scale Convergence)
- **Target Model**: `PFRT-10M`
- **Command**:
  ```bash
  swift run pfcli pretrain --config 10m --duration 86400 --use-8bit --output Checkpoints/pfrt_10m_24h
  ```
- **Projected Exposure**: ~673.92 MB supervised bytes
- **Peak RAM**: ~68 MB
- **Checkpoint Cadence**: Every 3,600 seconds

---

## 2. macOS System Optimization and Sleep Prevention

To ensure that macOS does not suspend execution or downclock the Metal GPU during unattended operation:

### 2.1 Sleep Invalidation (`caffeinate`)
Always wrap long-running training commands with macOS `caffeinate` to prevent system and display sleep:
```bash
caffeinate -dims swift run pfcli pretrain --config 10m --duration 43200 --use-8bit
```
- `-d`: Prevents the display from sleeping.
- `-i`: Prevents system idle sleep.
- `-m`: Prevents disk idle sleep.
- `-s`: Prevents system sleep when AC powered.

### 2.2 Process Isolation via `screen` or `tmux`
Run the training job inside a detached terminal multiplexer session:
```bash
tmux new -s pfrt_training
caffeinate -dims swift run pfcli pretrain --config 10m --duration 86400 --use-8bit
# Press [Ctrl+B], then [D] to detach
```

---

## 3. Real-Time Telemetry and Health Monitoring

While training runs in the background, monitor system vitals from a second terminal window:

1. **Virtual Memory & Swap Activity**:
   ```bash
   vm_stat 5
   ```
   *Expected*: `pageouts` should remain strictly `0`.

2. **Metal GPU Compute Load**:
   ```bash
   sudo powermetrics --samplers gpu_power,thermal -i 5000
   ```
   *Expected*: GPU power between 12W and 20W; thermal state should report `Nominal`.

3. **Live Training Loss Logs**:
   ```bash
   tail -f Evidence/phase16/experiments_evidence.jsonl
   ```

---

## 4. Graceful Interruption and Zero-Divergence Resumption

If training must be interrupted (e.g. system maintenance or transit):
1. **Send SIGINT (`Ctrl+C`)**: `PFPretrainingEngine` catches termination signals, finishes the current sequence batch, flushes the final `PretrainingCheckpoint` with exact AdamW moment vectors, and writes out the JSON manifest.
2. **Resumption**:
   ```bash
   swift run pfcli pretrain --config 10m --resume Checkpoints/pfrt_10m_12h --use-8bit
   ```
   As verified in Phase 16 unit tests, this guarantees bitwise loss continuity without divergence spikes.
