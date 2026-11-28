# Eight-Hour Production Pretraining Guide (Phase 24)

## 1. Scope & Execution Principles

This guide details the verified procedure for executing the developer-managed 8-hour production foundation pretraining session on Apple Silicon M5.

Per project guidelines, this session is **not run automatically** during automated verification turns; instead, all arguments, seeding procedures, crash-proof atomic writes, signal handlers, and live monitoring pipelines have been validated through real preflight and recovery tests.

## 2. Verified Production Command

```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --duration-hours 8.0 \
  --optimizer metal-8bit \
  --learning-rate 4e-4 \
  --chunk-size 64 \
  --checkpoint-interval-mins 15 \
  --checkpoint-dir Checkpoints/phase24_sustained_production \
  --initial-checkpoint Checkpoints/phase24_checkpoint \
  --resume
```

## 3. Real-Time Telemetry Stream Monitoring

To follow live training metrics from a separate terminal without interrupting the run:

```bash
tail -f Checkpoints/phase24_sustained_production/production_training.log
```

Because telemetry lines are continuously appended to `production_training.log`, `tail -f` maintains an unbroken stream across atomic metadata replacements.

## 4. Expected 8-Hour Performance Envelope on M5

```
+----------------------------------------------------------------------------------------------------+
|                         PROJECTED 8-HOUR SUSTAINED PRETRAINING ENVELOPE                            |
+------------------------------------+-----------------------+---------------------------------------+
| Metric / Resource                  | Expected Value        | Engineering Basis                     |
+------------------------------------+-----------------------+---------------------------------------+
| Hardware Target                    | Apple Silicon M5      | 10 CPU / 10 GPU cores, 24 GiB Unified |
| Effective Wall-Clock Throughput    | 480 - 520 B/s         | Empirical measured 15-min preflight   |
| Projected Total Supervised Bytes   | ~13.8 - 15.0 MB       | Surpassing entire current corpus      |
| Projected Optimization Steps       | ~215,000 - 235,000    | 64-byte TBPTT chunk updates           |
| Projected Final Validation Loss    | 2.10 - 2.40 nats      | Further beating Trigram baseline      |
| Projected Validation BPB           | 3.03 - 3.46 bits/byte | Substantial linguistic coherence      |
| Memory Footprint                   | ~270 MB (Constant)    | Zero memory leak across 7,000+ steps  |
+------------------------------------+-----------------------+---------------------------------------+
```

## 5. Graceful Interruption & Resumption

The process traps `SIGINT` (`Ctrl+C`) and `SIGTERM`. Upon receiving an interrupt, it commits an atomic checkpoint (`phase24_metadata.json`, `phase24_weights.bin`) and safely exits. Re-executing the exact command resumes immediately from the saved step and dataset offset.
