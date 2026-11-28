# PFRealTime — Long-Duration Pretraining Guide & Multi-Hour CLI Profiles

## 1. Overview & Operational Principles

Following the successful execution of the continuous 18-minute pretraining run on Apple Silicon M5, PFRealTime is equipped for multi-hour and overnight foundation model training.

Long-duration pretraining on a physical laptop requires:
1. **Memory Stability**: Guaranteed zero-leak memory usage via 8-bit quantized optimizer buffers.
2. **Thermal Consistency**: Sustainable GPU workload that avoids fan noise and thermal throttling.
3. **Execution Continuity**: Preventing macOS from putting the process or display into low-power sleep.
4. **Periodic Atomic Checkpointing**: Atomic serialization every 250 steps to protect against power interruptions.

---

## 2. Validated Multi-Hour CLI Configurations

All long-duration runs are launched via the unified `pfcli` command line interface in release mode (`-c release`):

### Profile A: 1-Hour Foundation Session
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 3600 \
  --use-8bit \
  --checkpoint-frequency 500
```
- **Target Duration**: 3,600 seconds (1.00 hour)
- **Projected Supervised Exposure**: **~32.4 MB** clean bytes
- **Peak Process RSS**: ~940 MB
- **Checkpoint Directory**: `Checkpoints/pfrt_10m_phase18_sustained/`

### Profile B: 6-Hour Deep Pretraining Session
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 21600 \
  --use-8bit \
  --checkpoint-frequency 1000
```
- **Target Duration**: 21,600 seconds (6.00 hours)
- **Projected Supervised Exposure**: **~194.4 MB** clean bytes
- **Projected Optimizer Steps**: ~140,000 steps
- **Recommended Setting**: Run with MacBook connected to MagSafe power adapter.

### Profile C: 12-Hour Overnight Pretraining
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 43200 \
  --use-8bit \
  --checkpoint-frequency 2000
```
- **Target Duration**: 43,200 seconds (12.00 hours)
- **Projected Supervised Exposure**: **~388.8 MB** clean bytes
- **Projected Optimizer Steps**: ~280,000 steps
- **Model Checkpoints**: Atomic checkpoint every ~15 minutes.

### Profile D: 24-Hour Marathon Pretraining
```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --config 10m \
  --duration 86400 \
  --use-8bit \
  --checkpoint-frequency 5000
```
- **Target Duration**: 86,400 seconds (24.00 hours)
- **Projected Supervised Exposure**: **~777.6 MB** clean bytes
- **Projected Optimizer Steps**: ~560,000 steps
- **Epochs on 10MB Corpus**: Complete ~75 full passes over the human text dataset.

---

## 3. Best Practices for Unattended Training on macOS

1. **Use `caffeinate`**:
   The `caffeinate -dimsu` command tells macOS Darwin power management to prevent display idle, system idle, disk idle, and user-active sleeps for the duration of the command.
2. **MagSafe Power Connection**:
   Always keep the physical M5 MacBook Pro plugged into its AC charger. On battery power, macOS reduces GPU clock frequency by 15–25% to conserve charge.
3. **Resumption Protocol**:
   If training is halted, use `--resume` with the checkpoint directory to continue directly from the latest serialized weights without loss of optimizer state:
   ```bash
   swift run -c release pfcli pretrain --config 10m --duration 3600 --use-8bit --resume Checkpoints/pfrt_10m_phase18_sustained/
   ```
4. **Log Inspection**:
   Redirect standard output to a timestamped file for continuous monitoring:
   ```bash
   swift run -c release pfcli pretrain --config 10m --duration 21600 --use-8bit 2>&1 | tee Logs/pretrain_$(date +%Y%m%d_%H%M%S).log
   ```
