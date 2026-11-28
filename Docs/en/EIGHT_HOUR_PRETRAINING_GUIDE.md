# Eight-Hour Unattended Pretraining Operational Guide
## User Execution Guide for Long-Duration Foundation Pretraining on Apple Silicon M5

### Executive Summary

PFRealTime is architected for reliable, continuous local pretraining on Apple Silicon hardware without remote server dependencies. To transition from short experimental runs into deep foundation language acquisition, this guide provides the exact configuration, empirical exposure projections, and system prerequisites for executing an unattended **8-hour pretraining session**.

---

### 1. Empirical Training Throughput & Exposure Projections

Based on exact Metal GPU measurements on the Apple Silicon M5 (`PFRT-10M-Parallel-Single-1L`, 9,470,728 parameters):
$$\text{Measured Throughput} = 1{,}268.2 \text{ supervised bytes / second}$$

Projections across extended training durations are formally established:

| Duration Horizon | Total Seconds | Supervised Target Bytes | Decimal Exposure (MB) | Binary Exposure (MiB) | Total Optimizer Steps ($T=64$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 Hour** | 3,600 s | 4,565,520 bytes | 4.57 MB | 4.35 MiB | 71,336 steps |
| **6 Hours** | 21,600 s | 27,393,120 bytes | 27.39 MB | 26.12 MiB | 428,017 steps |
| **8 Hours (Target)** | **28,800 s** | **36,524,160 bytes** | **36.52 MB** | **34.83 MiB** | **570,690 steps** |
| **12 Hours** | 43,200 s | 54,786,240 bytes | 54.79 MB | 52.25 MiB | 856,035 steps |
| **24 Hours** | 86,400 s | 109,572,480 bytes | 109.57 MB | 104.49 MiB | 1,712,070 steps |

---

### 2. Verified CLI Command Execution

To prevent macOS from dimming the screen, entering idle sleep, or enabling App Nap during long runs, the session MUST be executed using the native `caffeinate` utility wrapper:

```bash
caffeinate -dimsu swift run -c release pfcli pretrain \
  --model pfrt10m_parallel_single \
  --duration 28800 \
  --dataset Datasets/genuine_corpus_10mb.txt \
  --checkpoint-frequency 2000 \
  --checkpoint-dir Checkpoints/pfrt_8hour_session \
  --lr 5e-4 \
  --min-lr 1e-5 \
  --warmup-steps 1000
```

#### Flag Explanations:
- `caffeinate -dimsu`:
  - `-d`: Prevents display from sleeping
  - `-i`: Prevents system from idle sleeping
  - `-m`: Prevents disk from idling
  - `-s`: Prevents system from sleeping when AC powered
  - `-u`: Simulates active user session
- `--duration 28800`: Exact 8 hours in seconds ($8 \times 3600$).
- `--checkpoint-frequency 2000`: Saves a resilient checkpoint every ~2,000 steps (~100 seconds), ensuring minimal loss of progress in the event of an interruption.
- `--checkpoint-dir`: Dedicated output directory for periodic state serialization.

---

### 3. Pre-Flight System Readiness Checklist

Before initiating the 8-hour run, verify each prerequisite:

1. **Power Adapter Connected:**
   Connect the MagSafe 70W/96W/140W power supply. Do not train on battery power to avoid macOS power management throttling.
2. **Thermal & Airflow Environment:**
   Place the MacBook Pro on a hard, elevated surface (e.g. wooden desk or laptop stand). The active cooling fans will spin at low-to-moderate RPMs, maintaining the M5 SoC below 75°C under continuous Metal compute.
3. **Available Disk Space:**
   Ensure at least **5 GB of free NVMe storage** is available in the workspace. Each checkpoint contains FP32 weights, 8-bit optimizer buffers, and metadata ($\approx 38\text{ MB}$ per checkpoint).
4. **Resumption from Interrupted Checkpoints:**
   If interrupted, resume seamlessly by appending `--resume`:
   ```bash
   caffeinate -dimsu swift run -c release pfcli pretrain \
     --resume Checkpoints/pfrt_8hour_session \
     --duration 28800
   ```
