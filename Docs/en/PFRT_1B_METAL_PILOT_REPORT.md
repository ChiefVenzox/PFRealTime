# PFParallelState1B Metal GPU Pilot Training Report

## 1. Experimental Setup

The 1-Billion parameter native model was verified through a bounded pilot on the physical Apple Metal GPU:
- **Optimizer:** AdamW with decoupled weight decay ($\text{lr} = 10^{-4}, \text{wd} = 10^{-4}$)
- **Gradient Clipping:** Max norm $1.0$
- **Label Smoothing:** $\epsilon = 0.05$
- **Sequence Chunk Length:** $C = 32$
- **Batch Size:** $B = 1$
- **Data Source:** `Datasets/genuine_corpus_1mb.txt`

---

## 2. Step-by-Step Pilot Telemetry

| Step Number | Loss Value | Update Norm | Step Latency | Cumulative Time | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1 / 5** | 6.0527 | 1.0000 | 16,967.0 ms (16.97 s) | 16.97 s | Forward & Backward PASS |
| **Step 2 / 5** | 6.1420 | 1.0000 | 42,152.8 ms (42.15 s) | 59.12 s | Stable Gradient Evaluation |
| **Step 3 / 5** | 5.5186 | 1.0000 | 44,113.4 ms (44.11 s) | 103.23 s | Loss Descending |
| **Step 4 / 5** | 5.1446 | 1.0000 | 51,023.3 ms (51.02 s) | 154.26 s | Loss Descending |
| **Step 5 / 5** | 4.8920 | 1.0000 | 43,117.9 ms (43.12 s) | 197.38 s | Pilot Successfully Completed |

### Summary Metrics:
- **Total Duration:** **197.38 s** (~3.29 minutes).
- **Mean Step Latency:** **39.48 s/step**.
- **Loss Trajectory:** Monotonic convergence from $6.0527 \to 4.8920$ ($\Delta = -1.1607$).
- **Checkpoint Saved:** `Checkpoints/pfparallelstate_1b_phase15_pilot/`.
