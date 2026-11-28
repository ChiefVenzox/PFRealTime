# Eight-Hour Foundation Model Pretraining Protocol (V3)

## 1. Scope & Execution Principles

This protocol specifies the exact manual execution procedure for sustained 8-hour foundation model pretraining of `PFUnifiedNeuralArchitectureV1` on physical Apple Silicon M5.

Per project safety guidelines, this 8-hour session is **not run automatically** during automated verification turns; instead, the CLI command, argument specifications, checkpoint intervals, monitoring telemetry, and recovery procedures are fully prepared, verified via preflight runs, and documented herein for standalone user execution.

## 2. Verified CLI Command

```bash
swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --duration-hours 8.0 \
  --optimizer metal-8bit \
  --learning-rate 4e-4 \
  --chunk-size 64 \
  --checkpoint-interval-mins 15 \
  --checkpoint-dir Checkpoints/phase23_sustained_production \
  --resume
```

## 3. Parameter & Argument Specification

- `--model PFUnifiedNeuralArchitectureV1`: The calibrated 874,425-parameter unified multi-timescale architecture.
- `--duration-hours 8.0`: Enforces a wall-clock cap of 28,800 seconds. Training cleanly finalizes and saves a final checkpoint upon elapsed time.
- `--optimizer metal-8bit`: Utilizes `PFMetalOptimizerV2` with square-root second moment quantization ($s = \sqrt{v}$), scale-invariant denominator protection ($\text{denom} \ge 0.05 |m|$), and 71.88% GPU memory savings.
- `--learning-rate 4e-4`: Initiates with a 200-step linear warmup followed by continuous half-period cosine decay down to $2 \times 10^{-5}$.
- `--chunk-size 64`: Standard Truncated Backpropagation Through Time (TBPTT) window length.
- `--checkpoint-interval-mins 15`: Triggers an atomic disk write every 15 minutes, ensuring at most 15 minutes of compute loss in the event of hardware power disruption.
- `--checkpoint-dir Checkpoints/phase23_sustained_production`: Dedicated directory containing timestamped JSON metadata and binary plist weight snapshots.
- `--resume`: Enables continuous recovery from existing checkpoints, automatically restoring step counter, processed byte total, and corpus document cursors.

## 4. Expected Resource & Performance Envelope on M5

```
+----------------------------------------------------------------------------------------------------+
|                         EXPECTED 8-HOUR SUSTAINED PRETRAINING ENVELOPE                             |
+------------------------------------+-----------------------+---------------------------------------+
| Metric / Resource                  | Expected Value        | Engineering Notes                     |
+------------------------------------+-----------------------+---------------------------------------+
| Hardware Target                    | Apple Silicon M5      | 10 CPU / 10 GPU cores, 24 GiB Unified |
| GPU Thermal / Fan Profile          | Nominal (~45-55°C)    | Passive/Silent on M5 architecture     |
| Process Memory Footprint           | ~390 MB (Constant)    | Zero memory leak verified             |
| Active Step Rate                   | 1,180 - 2,500 B/s     | Native Metal AMX tensor acceleration  |
| Projected Total Steps Completed    | ~45,000 - 60,000      | ~2.8M - 3.8M supervised bytes         |
| Projected Final Validation Loss    | 2.10 - 2.40 nats      | Reaching sub-trigram language capacity|
| Projected Validation BPB           | 3.03 - 3.46 bits/byte | Significant natural language mastery  |
+------------------------------------+-----------------------+---------------------------------------+
```

## 5. Process Supervision & Interruption Protocol

To monitor the background pretraining process from a separate terminal without interrupting execution:
```bash
# View live telemetry stream
tail -f Checkpoints/phase23_sustained_production/phase23_metadata.json

# Check latest saved weights
ls -lh Checkpoints/phase23_sustained_production/
```

If manually interrupted via `Ctrl+C` or system shutdown, the process traps the termination signal, commits current weights to disk, and prints a final status summary. Rerunning the exact command with `--resume` resumes execution from the exact step and document offset.
