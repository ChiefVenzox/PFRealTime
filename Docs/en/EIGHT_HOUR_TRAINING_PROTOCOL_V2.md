# Production Eight-Hour Sustained Training Protocol V2

**Author:** PFRealTime Autonomous Research Core  
**Environment:** Apple Silicon MacBook Pro M5 (10 Cores, 24 GiB Unified Memory, macOS Darwin 25.6.0)  
**Verification Date:** November 28, 2026  
**Artifact Link:** [Docs/en/EIGHT_HOUR_TRAINING_PROTOCOL_V2.md](../../Docs/en/EIGHT_HOUR_TRAINING_PROTOCOL_V2.md)

---

## 1. Executive Summary

This protocol defines the formal instructions for executing extended, multi-hour foundation pretraining sessions on Apple Silicon M5. It guarantees deterministic resumption, memory containment, thermal stability, and cryptographic auditability over runs lasting 8 hours or longer.

---

## 2. Production Terminal Invocation

To initiate an 8-hour sustained pretraining run with system sleep assertion:

```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
    --model unified-v1 \
    --duration-hours 8.0 \
    --optimizer metal-8bit \
    --learning-rate 4e-4 \
    --chunk-size 64 \
    --checkpoint-interval-mins 15 \
    --checkpoint-dir Checkpoints/phase21_sustained_production
```

### Flag Semantics:
- `caffeinate -dimsu`: Prevents display, system, and disk idle sleep while on battery or AC power.
- `--model unified-v1`: Selects `PFUnifiedNeuralArchitectureV1`.
- `--duration-hours 8.0`: Sets strict run duration with clean step termination.
- `--optimizer metal-8bit`: Executes `PFMetalOptimizerV2` directly on GPU.
- `--checkpoint-interval-mins 15`: Atomically persists model weights and corpus stream offsets every 15 minutes.

---

## 3. Resumption & Crash Recovery

If interrupted by power loss or user termination:
```bash
caffeinate -dimsu swift run -c release pfcli train-sustained \
    --resume-from Checkpoints/phase21_sustained_production
```
The streamer restores exact `CorpusCheckpoint` (epoch, document index, and byte offset), continuing training with zero sample duplication or data loss.
