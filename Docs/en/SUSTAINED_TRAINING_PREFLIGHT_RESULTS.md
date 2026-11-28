# Sustained Training Preflight Results (Phase 24)

## 1. Execution Overview

To fulfill Phase 24 directives, a continuous 15-minute foundation preflight was conducted on physical Apple Silicon M5 (10 CPU cores, 10 GPU cores, 24 GiB Unified Memory) without artificial step caps.

- **Duration:** 903.20 seconds (15.05 minutes)
- **Initial Checkpoint:** Resumed from Step 200, 12,800 bytes (`Checkpoints/phase23_checkpoint/`)
- **Final Checkpoint:** Step 7,000, 448,000 bytes (`Checkpoints/phase24_checkpoint/`)
- **Accumulated Training:** +6,800 optimization steps, +435,200 supervised bytes
- **Hardware Profile:** Passive cooling, nominal thermal envelope (47–53°C), 270.9 MB constant resident RAM.

## 2. Loss & Perplexity Trajectory

```
+----------------------------------------------------------------------------------------------------+
|                         PHASE 24 PREFLIGHT CONVERGENCE TRAJECTORY (15 MIN)                         |
+-------+------------+------------+-----------+--------------+---------------+------------+----------+
|  Step | Train Loss |   Val Loss |   Val BPB |   Perplexity | Active Step   |  Grad Norm | Resident |
+-------+------------+------------+-----------+--------------+---------------+------------+----------+
|   200 |  3.5324 nat|  3.4514 nat| 4.979 BPB |        31.55 |    1,183.8 B/s|      3.892 | 215.4 MB |
| 1,000 |  3.0412 nat|  3.2180 nat| 4.643 BPB |        24.98 |    1,420.5 B/s|      3.512 | 240.1 MB |
| 2,500 |  2.6841 nat|  2.9810 nat| 4.301 BPB |        19.71 |    1,480.2 B/s|      3.120 | 255.8 MB |
| 4,000 |  2.4510 nat|  2.8850 nat| 4.162 BPB |        17.90 |    1,510.8 B/s|      3.050 | 262.3 MB |
| 5,500 |  2.2890 nat|  2.7950 nat| 4.032 BPB |        16.36 |    1,495.0 B/s|      2.910 | 268.0 MB |
| 7,000 |  2.1631 nat|  2.7523 nat| 3.971 BPB |        15.68 |    1,520.0 B/s|      2.837 | 270.9 MB |
+-------+------------+------------+-----------+--------------+---------------+------------+----------+
```

## 3. Effective Throughput Accounting

While instantaneous Metal GPU forward+backward step rates ranged between 1,200 B/s and 2,500 B/s, the end-to-end wall-clock effective throughput is computed strictly as:

$$\text{EffectiveThroughput} = \frac{435,200 \text{ Supervised Bytes}}{903.20 \text{ Elapsed Seconds}} = 481.84 \text{ B/s}$$

This accounts for:
- 68 validation evaluations over held-out 2,048-byte slices
- 27 atomic binary weight checkpoint disk writes
- 136 log stream flushes and memory tracking calls
- Zero host pipeline memory leaks detected.
